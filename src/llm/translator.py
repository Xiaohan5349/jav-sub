"""Subtitle translator supporting local Hy-MT3 native protocol and OpenAI-compatible JSON batches."""

from __future__ import annotations

import concurrent.futures
import hashlib
import itertools
import logging
import threading
from collections.abc import Collection, Sequence
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from core.errors import AppError, JobCancelledError
from core.gpu import GpuCoordinator
from core.hub import check_gguf_ready
from core.paths import WorkspacePaths
from core.settings import ConfigSnapshot, is_default_japanese_source
from core.works import WorkTerm, match_work_terms, ocr_variants, parse_work_terms
from llm.cache import FilmTranslationCache, build_film_cache_key
from llm.local_server import LlamaServerManager
from llm.vram import inspect_gguf_geometry
from llm.prompt import (
    LOCAL_BATCH_DELIMITER,
    LOCAL_SCENE_GAP_S,
    NO_KANA_PLAIN_GBNF,
    FormatRetryError,
    GlossaryEntry,
    SourceContext,
    build_batch_messages,
    build_local_delimiter_messages,
    build_local_single_messages,
    check_cue_issues,
    estimate_local_delimiter_budget,
    estimate_local_single_budget,
    is_source_echo,
    join_sakura_cue,
    map_hymt_target_lang,
    normalize_style_text,
    parse_local_delimiter_reply,
    parse_local_single_reply,
    parse_sakura_reply,
    sakura_cue_lines,
    sakura_messages,
    parse_translation_json,
    resolve_glossary_entries,
)
from subtitles.zh_style import is_chinese_target
from llm.transport import (
    ResponseTruncatedError,
    call_llamacpp_chat,
    call_openai_chat,
)

logger = logging.getLogger(__name__)


_SAKURA_PROFILE = "sakura-v2-lines-v2:"
SPICY_STYLE_PROMPT = "亲密对白直白撩人、色气且有情欲张力，多用地道成人字幕口语与自然语气词；日常剧情对话保持自然通顺。"
_STOP_PHRASES = {"やめて": "住手", "やめてよ": "住手", "やめろ": "住手", "やめてください": "请住手", "やだ": "不要"}


def _local_guards(snapshot: ConfigSnapshot) -> tuple[bool, bool]:
    if not is_default_japanese_source(snapshot.asr_source_lang) or not is_chinese_target(snapshot.target_lang):
        return False, False
    return (
        bool(snapshot.get("LOCAL_STOP_PHRASE_GUARD")),
        bool(snapshot.get("LOCAL_SPICY_FALLBACK")) and normalize_style_text(snapshot.translation_style) == SPICY_STYLE_PROMPT,
    )


def _stop_hints(texts: list[str], entries: list[GlossaryEntry]) -> list[GlossaryEntry]:
    # Prompt-only hints. Never require these exact words in the output or repair pass.
    lines = {text.strip().strip("！!。 ") for text in texts}
    hints = []
    for key, target in _STOP_PHRASES.items():
        if key not in lines or any(e.source in key for e in entries):
            continue
        # A batch glossary applies to every line, including longer phrases.
        if any(key in line and line not in _STOP_PHRASES for line in lines):
            continue
        hints.append(GlossaryEntry(key, target))
    return [*entries, *hints]


def _terms_for(cue: int, terms: Sequence[Any], ocr_cues: Collection[int]) -> list[Any]:
    return [t for t in terms if not t.ocr or cue in ocr_cues]


def _cache_model_identity(
    paths: WorkspacePaths,
    backend: str,
    snapshot: ConfigSnapshot,
    *,
    resolved_model_path: Path | None = None,
) -> str:
    if backend == "llamacpp":
        repo = str(snapshot.get("LOCAL_TRANSLATION_MODEL_REPO"))
        model_file = str(snapshot.get("LOCAL_TRANSLATION_MODEL_FILE"))
        explicit = snapshot.raw("LOCAL_TRANSLATION_GGUF_PATH").strip()
        target = resolved_model_path
        if target is None:
            ready, found = check_gguf_ready(paths, repo, (model_file,), (explicit,))
            if ready and found:
                target = found[0]
        if target is not None:
            try:
                resolved = target.resolve()
                st = resolved.stat()
                with resolved.open("rb") as fh:
                    head_sig = hashlib.sha256(fh.read(65536)).hexdigest()[:16]
                profile = _SAKURA_PROFILE if inspect_gguf_geometry(resolved).sakura else ""
                if not profile and resolved.name.lower().startswith("sakura"):
                    raise AppError("TRANSLATION_FAILED", "无法确认 Sakura 模型版本，请选择 Sakura-14B-Qwen3 v2 GGUF")
                return f"{profile}local:{resolved}:{st.st_size}:{st.st_mtime_ns}:{head_sig}"
            except OSError:
                return f"local:{target}"
        return f"local:{explicit}" if explicit else f"{repo}/{model_file}"
    base_url = snapshot.raw("OPENAI_COMPATIBILITY_BASE_URL").strip()
    parsed = urlsplit(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    endpoint = f"{parsed.scheme.lower()}://{host}{parsed.path.rstrip('/')}" if host else ""
    model_name = str(snapshot.get("LLM_MODEL_NAME"))
    return f"{endpoint}|{model_name}" if endpoint else model_name


def plan_translation_batches(
    cues: list[dict[str, Any]],
    pending_ids: list[int],
    *,
    max_items: int,
    max_source_chars: int,
    max_gap_s: float | None = None,
) -> list[list[int]]:
    if not pending_ids:
        return []
    batches: list[list[int]] = []
    curr: list[int] = []
    curr_chars = 0

    for idx in pending_ids:
        ja_len = len(str(cues[idx].get("text", "")))
        must_keep_connected = (
            max_items > 1
            and bool(curr)
            and curr[-1] == idx - 1
            and bool(cues[idx].get("continues_from_previous"))
            and len(curr) < max_items + 4
        )
        scene_break = False
        if curr and not must_keep_connected and max_gap_s is not None and max_gap_s > 0:
            prev_cue = cues[curr[-1]]
            curr_cue = cues[idx]
            if "end" in prev_cue and "start" in curr_cue:
                try:
                    gap = float(curr_cue["start"]) - float(prev_cue["end"])
                    if gap > max_gap_s:
                        scene_break = True
                except (TypeError, ValueError):
                    pass
        if curr and not must_keep_connected and (
            scene_break or len(curr) >= max_items or (curr_chars + ja_len > max_source_chars)
        ):
            batches.append(curr)
            curr = []
            curr_chars = 0
        curr.append(idx)
        curr_chars += ja_len

    if curr:
        batches.append(curr)
    return batches


class _CompositeCancelEvent:
    """Signals cancellation when either the caller's `cancel_event` or a pool-local `abort_event` fires."""

    def __init__(self, primary: threading.Event | None, abort: threading.Event) -> None:
        self._primary = primary
        self._abort = abort

    def is_set(self) -> bool:
        return self._abort.is_set() or (self._primary is not None and self._primary.is_set())

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        if self._primary is None:
            return self._abort.wait(timeout=timeout)
        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        while True:
            if self.is_set():
                return True
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                step = min(0.08, rem)
            else:
                step = 0.08
            self._abort.wait(timeout=step)


def _run_cancellable_pool(
    workers: int,
    items: list[Any],
    fn: Callable[[Any, Any], None],
    cancel_event: threading.Event | None,
) -> None:
    """Execute `fn(item, eff_cancel)` across a thread pool, immediately aborting peers on first fatal error."""
    if not items:
        return
    abort_ev = threading.Event()
    eff_cancel = _CompositeCancelEvent(cancel_event, abort_ev)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = [pool.submit(fn, item, eff_cancel) for item in items]
        for fut in concurrent.futures.as_completed(futures):
            try:
                fut.result()
            except BaseException:
                abort_ev.set()
                for other in futures:
                    other.cancel()
                raise


def _should_accept_repair(ja_src: str, prev: str, cand: str) -> bool:
    """Never overwrite an existing non-echo translation with a source echo."""
    return not (prev and not is_source_echo(ja_src, prev) and is_source_echo(ja_src, cand))


class SubtitleTranslator:
    """Translates planned subtitle cues via local `llama-server` or OpenAI-compatible `/chat/completions`."""

    def __init__(
        self,
        paths: WorkspacePaths,
        gpu: GpuCoordinator,
        local_server: LlamaServerManager | None = None,
    ) -> None:
        self.paths = paths
        self.gpu = gpu
        self.local_server = local_server or LlamaServerManager(paths, gpu)

    def translate_cues(
        self,
        cues: list[dict[str, Any]],
        snapshot: ConfigSnapshot,
        *,
        max_workers_override: int | None = None,
        work_terms: str = "",
        ocr_cues: Collection[int] = (),
        cancel_event: threading.Event | None = None,
        on_stage: Callable[[str, int, int], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> list[str]:
        total = len(cues)
        if total == 0:
            return []

        backend = snapshot.translation_backend
        source_lang = snapshot.asr_source_lang
        target_lang = snapshot.target_lang
        style_raw = snapshot.translation_style
        term_male_raw = snapshot.term_male
        term_female_raw = snapshot.term_female
        glossary_raw = snapshot.glossary
        base_entries = resolve_glossary_entries(
            glossary_raw,
            target_lang=target_lang,
            term_male=term_male_raw,
            term_female=term_female_raw,
            source_lang=source_lang,
        )

        glossary_entries = base_entries
        film_terms: list[WorkTerm] = []

        def _add_ocr_terms(explicit: Collection[str] = ()) -> str:
            """Add the variants occurring in OCR text. A name the user wrote down always wins over a derived one."""
            terms = parse_work_terms(work_terms)[0]
            variants = [t for t in ocr_variants(terms) if t.source not in explicit]
            text = "\n".join(str(cues[i].get("text", "")) for i in sorted(ocr_cues))
            hits = [t for t in match_work_terms([*terms, *variants], text) if t.ocr]
            film_terms.extend(hits)
            return "\n".join(["", "ocr-terms-v1", *(t.line for t in hits), str(sorted(ocr_cues))]) if hits else ""

        def _open_cache(mid: str) -> tuple[FilmTranslationCache, dict[int, str], list[int]]:
            nonlocal glossary_entries, film_terms
            glossary_entries = base_entries
            film_terms = []
            jav_settings = {
                "glossary": glossary_raw,
                "style": style_raw,
                "term_male": term_male_raw,
                "term_female": term_female_raw,
            }
            if mid.startswith(_SAKURA_PROFILE):
                if not is_default_japanese_source(source_lang) or not is_chinese_target(target_lang):
                    raise AppError("TRANSLATION_FAILED", "Sakura 仅支持日语翻译为中文")
                # Sakura never sees the JAV settings; its cache depends on the work terms this film contains.
                glossary_entries = []
                jav_settings = dict.fromkeys(jav_settings, "")
                film_terms = match_work_terms(
                    parse_work_terms(work_terms)[0],
                    "\n".join(ln for cue in cues for ln in sakura_cue_lines(str(cue.get("text", "")))),
                )
                mid = "\n".join([mid, *(term.line for term in film_terms)])
                mid += _add_ocr_terms()
            elif backend == "llamacpp":
                if work_terms:
                    film_terms = match_work_terms(
                        parse_work_terms(work_terms)[0], "\n".join(str(c.get("text", "")) for c in cues)
                    )
                    exact = list(film_terms)
                    ocr_key = _add_ocr_terms({e.source for e in base_entries})
                    if film_terms:
                        # Keep literal names (including "=" and "/") out of the global glossary parser.
                        entries = [GlossaryEntry(t.source, t.target, is_work=True, ocr=t.ocr) for t in film_terms]
                        sources = {t.source for t in film_terms}
                        glossary_entries = entries + [e for e in base_entries if e.source not in sources]
                        mid = "\n".join([mid, "hymt-work-v1", *(f"{t.source}->{t.target}" for t in exact)]) + ocr_key
                guard, fallback = _local_guards(snapshot)
                if guard or fallback:
                    mid = f"guards-v1-{int(guard)}{int(fallback)}:{mid}"
            fkey = build_film_cache_key(
                cues,
                backend=backend,
                model_id=mid,
                target_lang=target_lang,
                source_lang=source_lang,
                **jav_settings,
            )
            store = FilmTranslationCache(self.paths.llm_cache_dir, fkey)
            cached = store.get_all()
            pending = [
                i
                for i in range(total)
                if check_cue_issues(
                    str(cues[i].get("text", "")),
                    cached.get(i),
                    target_lang=target_lang,
                    glossary_entries=_terms_for(i, glossary_entries, ocr_cues),
                )
            ]
            return (store, cached, pending)

        model_id = _cache_model_identity(self.paths, backend, snapshot)
        cache, translations, pending_ids = _open_cache(model_id)
        if not pending_ids:
            if on_stage is not None:
                on_stage("translating", total, total)
            return [translations.get(i, "") for i in range(total)]

        if backend == "llamacpp":
            with self.gpu.lease(
                "llm",
                cancel_event=cancel_event,
                timeout_s=float(snapshot.get("LOCAL_BACKEND_WAIT_TIMEOUT_S", 600.0)),
            ):
                try:
                    endpoint = self.local_server.ensure_running(
                        snapshot,
                        cancel_event=cancel_event,
                        on_status=on_status,
                    )
                    actual_model_id = _cache_model_identity(
                        self.paths, backend, snapshot, resolved_model_path=endpoint.model_path
                    )
                    if actual_model_id != model_id:
                        cache, translations, pending_ids = _open_cache(actual_model_id)
                    if not pending_ids:
                        if on_stage is not None:
                            on_stage("translating", total, total)
                        return [translations.get(i, "") for i in range(total)]
                    if film_terms and on_status is not None:
                        on_status(f"作品词表命中 {len(film_terms)} 条，只发送当前批次用到的条目。")
                    self._execute_local_native_translation_and_repair(
                        cues=cues,
                        pending_ids=pending_ids,
                        translations=translations,
                        cache=cache,
                        snapshot=snapshot,
                        glossary_entries=glossary_entries,
                        local_base_url=endpoint.base_url,
                        sakura=actual_model_id.startswith(_SAKURA_PROFILE),
                        work_terms=film_terms,
                        ocr_cues=ocr_cues,
                        workers=max(1, endpoint.plan.parallel),
                        batch_size=int(snapshot.get("LOCAL_TRANSLATION_BATCH_SIZE", 12)),
                        max_source_chars=int(snapshot.get("LOCAL_TRANSLATION_BATCH_MAX_SOURCE_CHARS", 1200)),
                        ctx_per_slot=endpoint.plan.ctx_per_slot,
                        cancel_event=cancel_event,
                        on_stage=on_stage,
                    )
                finally:
                    self.local_server.shutdown()
        else:
            source_ctx = SourceContext(cues)
            cfg_workers = max_workers_override if max_workers_override is not None else int(snapshot.get("TRANSLATION_MAX_WORKERS", 4))
            self._execute_api_translation_and_repair(
                cues=cues,
                source_ctx=source_ctx,
                pending_ids=pending_ids,
                translations=translations,
                cache=cache,
                snapshot=snapshot,
                glossary_entries=glossary_entries,
                workers=max(1, min(64, cfg_workers)),
                batch_size=int(snapshot.get("TRANSLATION_BATCH_SIZE", 200)),
                max_source_chars=int(snapshot.get("TRANSLATION_BATCH_MAX_SOURCE_CHARS", 6000)),
                focus_radius=6,
                focus_context_chars=4000,
                cancel_event=cancel_event,
                on_stage=on_stage,
            )

        return [translations.get(i, "") for i in range(total)]

    def suggest_names(
        self,
        sources: list[str],
        snapshot: ConfigSnapshot,
        *,
        cancel_event: threading.Event | None = None,
    ) -> list[str]:
        """Draft Chinese names with the selected local Sakura model. Never downloads anything."""
        if not _cache_model_identity(self.paths, "llamacpp", snapshot).startswith(_SAKURA_PROFILE):
            raise AppError("SAKURA_UNAVAILABLE", "请先在翻译设置里选用本机的 Sakura 模型并保存。")
        with self.gpu.lease("llm", cancel_event=cancel_event, timeout_s=5.0):
            try:
                endpoint = self.local_server.ensure_running(
                    snapshot.with_overrides(LLAMACPP_AUTO_DOWNLOAD="0"), cancel_event=cancel_event
                )
                names: list[str] = []
                for at in range(0, len(sources), 12):
                    names += self._translate_sakura_lines(
                        endpoint.base_url,
                        list(enumerate(sources))[at : at + 12],
                        terms=(),
                        ctx_per_slot=endpoint.plan.ctx_per_slot,
                        cancel_event=cancel_event,
                    )
                return names
            except AppError as exc:
                if exc.code != "RUNTIME_MISSING":
                    raise
                raise AppError(
                    "SAKURA_UNAVAILABLE", "本机还没有本地翻译的运行库，这里不会自动下载。先完成一次 ACG 翻译任务，再来补译名。"
                ) from exc
            finally:
                self.local_server.shutdown()

    def _translate_sakura_lines(
        self,
        base_url: str,
        rows: list[tuple[int, str]],
        *,
        terms: Sequence[WorkTerm],
        ctx_per_slot: int,
        cancel_event: threading.Event | None,
        forbid_kana: bool = False,
    ) -> list[str]:
        """Translate `(cue index, line)` rows one to one, halving the request when the reply does not align."""
        lines = [line for _, line in rows]
        single = len(rows) == 1
        budget = (
            estimate_local_single_budget(lines[0])
            if single
            else estimate_local_delimiter_budget([{"text": ln} for ln in lines], list(range(len(lines))))
        )
        last_err: Exception | None = None
        for temperature in (0.1, 0.2, 0.3) if single else (0.1,):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            if ctx_per_slot > 0:
                budget = min(budget, max(64 if single else 256, ctx_per_slot - 256))
            try:
                raw = call_llamacpp_chat(
                    base_url,
                    sakura_messages(lines, terms),
                    grammar=NO_KANA_PLAIN_GBNF if forbid_kana else "",
                    max_tokens=budget,
                    sakura=True,
                    temperature=temperature,
                    repeat_penalty=1.0,
                    cancel_event=cancel_event,
                    on_cancelled=self.local_server.mark_retiring_after_cancel,
                )
                return list(parse_sakura_reply(raw, list(range(len(rows)))).values())
            except (ResponseTruncatedError, FormatRetryError) as exc:
                last_err = exc
                if isinstance(exc, ResponseTruncatedError):
                    budget = int(budget * 1.5)
        if single:
            raise AppError(
                "TRANSLATION_FAILED",
                f"第 {rows[0][0] + 1} 条字幕多次重试后仍无法得到合法译文：{last_err}",
            )
        logger.info("Sakura reply did not align, splitting %d lines", len(rows))
        mid = len(rows) // 2
        return [
            out
            for half in (rows[:mid], rows[mid:])
            for out in self._translate_sakura_lines(
                base_url,
                half,
                terms=terms,
                ctx_per_slot=ctx_per_slot,
                cancel_event=cancel_event,
                forbid_kana=forbid_kana,
            )
        ]

    def _execute_api_translation_and_repair(
        self,
        *,
        cues: list[dict[str, Any]],
        source_ctx: SourceContext,
        pending_ids: list[int],
        translations: dict[int, str],
        cache: FilmTranslationCache,
        snapshot: ConfigSnapshot,
        glossary_entries: list[GlossaryEntry],
        workers: int,
        batch_size: int,
        max_source_chars: int,
        focus_radius: int,
        focus_context_chars: int,
        cancel_event: threading.Event | None,
        on_stage: Callable[[str, int, int], None] | None,
    ) -> None:
        total = len(cues)
        source_lang = snapshot.asr_source_lang
        ja_source = is_default_japanese_source(source_lang)
        target_lang = snapshot.target_lang
        style_raw = snapshot.translation_style
        term_male_raw = snapshot.term_male
        term_female_raw = snapshot.term_female
        glossary_raw = snapshot.glossary
        full_prefix = None if len(cues) > 1800 else source_ctx.serialize_all()

        batches = plan_translation_batches(
            cues,
            pending_ids,
            max_items=batch_size,
            max_source_chars=max_source_chars,
        )
        state_lock = threading.Lock()
        done_cues = total - len(pending_ids)
        if on_stage is not None:
            on_stage("translating", done_cues, total)

        def _translate_span(
            ids: list[int],
            *,
            repair_hint: str = "",
            radius: int = focus_radius,
            ctx_chars: int = focus_context_chars,
            eff_cancel: Any = None,
        ) -> dict[int, str]:
            """Iteratively translate `ids`, bisecting format/truncation failures on strict progress."""
            active_cancel = eff_cancel if eff_cancel is not None else cancel_event
            collected: dict[int, str] = {}
            stack: list[tuple[list[int], int, int]] = [(list(ids), radius, ctx_chars)]
            while stack:
                span_ids, cur_radius, cur_ctx = stack.pop()
                if active_cancel is not None and active_cancel.is_set():
                    raise JobCancelledError("任务已取消")

                last_err: Exception | None = None
                prev_truncated = False
                resolved = False
                for attempt in range(3):
                    if active_cancel is not None and active_cancel.is_set():
                        raise JobCancelledError("任务已取消")
                    is_single = len(span_ids) == 1
                    if is_single and attempt >= 2:
                        eff_radius = 0
                    elif is_single and attempt == 1 and prev_truncated:
                        eff_radius = min(cur_radius, 2)
                    else:
                        eff_radius = cur_radius
                    eff_ctx = (
                        0
                        if eff_radius == 0
                        else (min(cur_ctx, 800) if (is_single and prev_truncated) else cur_ctx)
                    )
                    messages = build_batch_messages(
                        source_ctx,
                        span_ids,
                        target_lang=target_lang,
                        glossary=glossary_raw,
                        style=style_raw,
                        term_male=term_male_raw,
                        term_female=term_female_raw,
                        source_lang=source_lang,
                        full_prefix_json=full_prefix if eff_radius > 0 else None,
                        focus_radius=eff_radius,
                        focus_context_chars=eff_ctx,
                        repair_hint=repair_hint,
                    )
                    try:
                        raw = call_openai_chat(
                            messages,
                            snapshot=snapshot,
                            cancel_event=active_cancel,
                        )
                        parsed = parse_translation_json(raw, span_ids)
                        missing = [i for i in span_ids if i not in parsed]
                        if not parsed:
                            raise FormatRetryError("本批译文全部为空")
                        collected.update(parsed)
                        if missing:
                            stack.append((missing, cur_radius, cur_ctx))
                        resolved = True
                        break
                    except (JobCancelledError, AppError):
                        raise
                    except (ResponseTruncatedError, FormatRetryError) as exc:
                        last_err = exc
                        prev_truncated = isinstance(exc, ResponseTruncatedError)
                        if not is_single and (prev_truncated or attempt >= 1):
                            break

                if resolved:
                    continue
                if len(span_ids) > 1:
                    mid = len(span_ids) // 2
                    half_r = max(1, cur_radius // 2)
                    half_ctx = max(600, cur_ctx // 2)
                    stack.append((span_ids[mid:], half_r, half_ctx))
                    stack.append((span_ids[:mid], half_r, half_ctx))
                    continue
                raise AppError(
                    "TRANSLATION_FAILED",
                    f"第 {span_ids[0] + 1} 条字幕多次重试后仍无法得到合法译文：{last_err}",
                )
            return collected

        def _run_batch(batch_ids: list[int], eff_cancel: Any) -> None:
            nonlocal done_cues
            result = _translate_span(batch_ids, eff_cancel=eff_cancel)
            cache.update_many(result)
            with state_lock:
                translations.update(result)
                done_cues += len(batch_ids)
                current_done = done_cues
            if on_stage is not None:
                on_stage("translating", min(total, current_done), total)

        _run_cancellable_pool(workers, batches, _run_batch, cancel_event)

        # --- Localized Repair Pass (Stage 1: contextual, Stage 2: strict no-kana prompt) ---
        suspect_ids = [
            i
            for i in range(total)
            if check_cue_issues(
                str(cues[i].get("text", "")),
                translations.get(i),
                target_lang=target_lang,
                glossary_entries=glossary_entries,
            )
        ]
        if not suspect_ids:
            return

        if on_stage is not None:
            on_stage("repairing", 0, len(suspect_ids))

        repair_batches = plan_translation_batches(
            cues,
            suspect_ids,
            max_items=min(12, batch_size),
            max_source_chars=1200,
        )
        repaired_done = 0
        for r_batch in repair_batches:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            hint = (
                "上一次译文存在假名残留、照抄日文原文或漏用术语表，请完整自然地译为目标语言。"
                if ja_source
                else "上一次译文存在照抄原文或漏用术语表，请完整自然地译为目标语言。"
            )
            try:
                stage1 = _translate_span(r_batch, repair_hint=hint)
                accepted: dict[int, str] = {}
                for idx, cand in stage1.items():
                    prev = translations.get(idx, "")
                    ja_src = str(cues[idx].get("text", ""))
                    if _should_accept_repair(ja_src, prev, cand):
                        accepted[idx] = cand
                if accepted:
                    translations.update(accepted)
                    cache.update_many(accepted)
            except JobCancelledError:
                raise
            except AppError as exc:
                if exc.code != "TRANSLATION_FAILED":
                    raise
                logger.warning("Repair stage 1 skipped batch %s: %s", r_batch[:3], exc)
            except Exception as exc:
                logger.warning("Repair stage 1 skipped batch %s: %s", r_batch[:3], exc)

            # Stage 2: strict no-kana prompt retry only for cues still exhibiting kana/echo.
            still_kana_or_echo = [
                idx
                for idx in r_batch
                if any(
                    k in ("kana", "echo", "empty")
                    for k in check_cue_issues(
                        str(cues[idx].get("text", "")),
                        translations.get(idx),
                        target_lang=target_lang,
                        glossary_entries=glossary_entries,
                    )
                )
            ]
            official_target, target_is_zh = map_hymt_target_lang(target_lang)
            if still_kana_or_echo and (target_is_zh or official_target == "English"):
                try:
                    stage2 = _translate_span(
                        still_kana_or_echo,
                        repair_hint=(
                            "严禁输出任何日文平假名或片假名，必须完全翻译为目标语言。"
                            if ja_source
                            else "严禁照抄原文，必须完整自然地翻译为目标语言。"
                        ),
                    )
                    accepted2: dict[int, str] = {}
                    for idx, cand in stage2.items():
                        prev = translations.get(idx, "")
                        ja_src = str(cues[idx].get("text", ""))
                        if _should_accept_repair(ja_src, prev, cand):
                            accepted2[idx] = cand
                    if accepted2:
                        translations.update(accepted2)
                        cache.update_many(accepted2)
                except JobCancelledError:
                    raise
                except AppError as exc:
                    if exc.code != "TRANSLATION_FAILED":
                        raise
                    logger.warning("Repair stage 2 warning on %s: %s", still_kana_or_echo, exc)
                except Exception as exc:
                    logger.warning("Repair stage 2 warning on %s: %s", still_kana_or_echo, exc)

            repaired_done += len(r_batch)
            if on_stage is not None:
                on_stage("repairing", repaired_done, len(suspect_ids))

        # Final verification: fail loudly only if any cue is still completely empty;
        # never blank out cues that still have best-effort text.
        empty_remaining = [
            i for i in range(total) if not str(translations.get(i) or "").strip()
        ]
        if empty_remaining:
            raise AppError(
                "EMPTY_TRANSLATIONS",
                f"仍有 {len(empty_remaining)} 条字幕译文为空（首条 ID {empty_remaining[0]}），任务已失败退出。",
            )

    def _execute_local_native_translation_and_repair(
        self,
        *,
        cues: list[dict[str, Any]],
        pending_ids: list[int],
        translations: dict[int, str],
        cache: FilmTranslationCache,
        snapshot: ConfigSnapshot,
        glossary_entries: list[GlossaryEntry],
        local_base_url: str,
        sakura: bool = False,
        work_terms: Sequence[WorkTerm] = (),
        ocr_cues: Collection[int] = (),
        workers: int,
        batch_size: int,
        max_source_chars: int,
        ctx_per_slot: int,
        cancel_event: threading.Event | None,
        on_stage: Callable[[str, int, int], None] | None,
    ) -> None:
        total = len(cues)
        source_lang = snapshot.asr_source_lang
        ja_source = is_default_japanese_source(source_lang)
        target_lang = snapshot.target_lang
        style_raw = snapshot.translation_style
        guard, fallback = (False, False) if sakura else _local_guards(snapshot)
        _official_lang, use_zh = map_hymt_target_lang(target_lang)
        allow_no_kana_grammar = ja_source and (
            is_chinese_target(target_lang)
            or target_lang.strip().lower() in ("english", "en")
        )

        batches = plan_translation_batches(
            cues,
            pending_ids,
            max_items=max(1, batch_size),
            max_source_chars=max(200, max_source_chars),
            max_gap_s=LOCAL_SCENE_GAP_S,
        )
        if any(t.ocr for t in work_terms):
            # The terms of a request apply to all its lines, so OCR text and original text go separately.
            batches = [list(ids) for batch in batches for _, ids in itertools.groupby(batch, ocr_cues.__contains__)]
        state_lock = threading.Lock()
        done_cues = total - len(pending_ids)
        if on_stage is not None:
            on_stage("translating", done_cues, total)

        def _translate_sakura(ids: list[int], *, active_cancel: Any, forbid_kana: bool = False) -> dict[int, str]:
            rows = [(i, line) for i in ids for line in sakura_cue_lines(str(cues[i].get("text", "")))]
            grouped: dict[int, list[str]] = {}
            for (i, _), out in zip(
                rows,
                self._translate_sakura_lines(
                    local_base_url,
                    rows,
                    terms=_terms_for(ids[0], work_terms, ocr_cues),
                    ctx_per_slot=ctx_per_slot,
                    cancel_event=active_cancel,
                    forbid_kana=forbid_kana,
                ),
                strict=True,
            ):
                grouped.setdefault(i, []).append(out)
            return {i: join_sakura_cue(lines) for i, lines in grouped.items()}

        def _translate_single(
            cue_idx: int,
            *,
            batch_failed: bool = False,
            forbid_kana: bool = False,
            repair_hint: str = "",
            eff_cancel: Any = None,
        ) -> str:
            active_cancel = eff_cancel if eff_cancel is not None else cancel_event
            if sakura:
                return _translate_sakura([cue_idx], active_cancel=active_cancel, forbid_kana=forbid_kana)[cue_idx]
            ja = str(cues[cue_idx].get("text", "")).strip()
            terms = _terms_for(cue_idx, glossary_entries, ocr_cues)
            base_budget = estimate_local_single_budget(ja)
            last_err: Exception | None = None
            prev_truncated = False

            for attempt in range(3):
                if active_cancel is not None and active_cancel.is_set():
                    raise JobCancelledError("任务已取消")
                include_ctx = attempt < 2
                radius = 3 if attempt == 0 else (1 if prev_truncated else 2)
                budget = base_budget
                local_temp, local_rep_pen = 0.7, 1.05
                if attempt >= 1:
                    if prev_truncated:
                        budget = int(base_budget * (1.5 if attempt == 1 else 2.0))
                    local_temp = 0.3 if attempt == 1 else 0.1
                    local_rep_pen = 1.12 if attempt == 1 else 1.20
                if ctx_per_slot > 0:
                    budget = min(budget, max(64, ctx_per_slot - 256))

                messages = build_local_single_messages(
                    cues,
                    cue_idx,
                    target_lang=target_lang,
                    glossary_entries=_stop_hints([ja], terms) if guard else terms,
                    style="" if fallback and (batch_failed or repair_hint) else style_raw,
                    repair_hint=repair_hint,
                    include_context=include_ctx,
                    radius=radius,
                )
                try:
                    raw = call_llamacpp_chat(
                        local_base_url,
                        messages,
                        grammar=NO_KANA_PLAIN_GBNF if forbid_kana else "",
                        max_tokens=budget,
                        temperature=local_temp,
                        repeat_penalty=local_rep_pen,
                        cancel_event=active_cancel,
                        on_cancelled=self.local_server.mark_retiring_after_cancel,
                    )
                    return parse_local_single_reply(raw)
                except (JobCancelledError, AppError):
                    raise
                except (ResponseTruncatedError, FormatRetryError) as exc:
                    last_err = exc
                    prev_truncated = isinstance(exc, ResponseTruncatedError)

            raise AppError(
                "TRANSLATION_FAILED",
                f"第 {cue_idx + 1} 条字幕多次重试后仍无法得到合法译文：{last_err}",
            )

        def _translate_batch(batch_ids: list[int], *, eff_cancel: Any = None) -> dict[int, str]:
            active_cancel = eff_cancel if eff_cancel is not None else cancel_event
            if active_cancel is not None and active_cancel.is_set():
                raise JobCancelledError("任务已取消")
            if sakura:
                return _translate_sakura(batch_ids, active_cancel=active_cancel)
            can_use_delim = len(batch_ids) > 1 and not any(
                LOCAL_BATCH_DELIMITER in str(cues[i].get("text", "")) for i in batch_ids
            )
            if can_use_delim:
                batch_terms = _terms_for(batch_ids[0], glossary_entries, ocr_cues)
                if guard:
                    batch_terms = _stop_hints([str(cues[i]["text"]) for i in batch_ids], batch_terms)
                messages = build_local_delimiter_messages(
                    cues,
                    batch_ids,
                    target_lang=target_lang,
                    glossary_entries=batch_terms,
                    style=style_raw,
                )
                budget = estimate_local_delimiter_budget(cues, batch_ids)
                if ctx_per_slot > 0:
                    budget = min(budget, max(256, ctx_per_slot - 256))
                try:
                    raw = call_llamacpp_chat(
                        local_base_url,
                        messages,
                        max_tokens=budget,
                        temperature=0.7,
                        repeat_penalty=1.05,
                        cancel_event=active_cancel,
                        on_cancelled=self.local_server.mark_retiring_after_cancel,
                    )
                    return parse_local_delimiter_reply(raw, batch_ids)
                except (JobCancelledError, AppError):
                    raise
                except (ResponseTruncatedError, FormatRetryError) as exc:
                    logger.info(
                        "Local delimiter batch (%d cues) falling back to single-cue: %s",
                        len(batch_ids),
                        exc,
                    )

            return {idx: _translate_single(idx, eff_cancel=active_cancel, batch_failed=can_use_delim) for idx in batch_ids}

        def _run_batch(batch_ids: list[int], eff_cancel: Any) -> None:
            nonlocal done_cues
            result = _translate_batch(batch_ids, eff_cancel=eff_cancel)
            cache.update_many(result)
            with state_lock:
                translations.update(result)
                done_cues += len(batch_ids)
                current_done = done_cues
            if on_stage is not None:
                on_stage("translating", min(total, current_done), total)

        _run_cancellable_pool(workers, batches, _run_batch, cancel_event)

        # --- Localized Repair Pass (Stage 1: contextual 1-cue, Stage 2: no-kana plain GBNF) ---
        suspect_ids = [
            i
            for i in range(total)
            if check_cue_issues(
                str(cues[i].get("text", "")),
                translations.get(i),
                target_lang=target_lang,
                glossary_entries=_terms_for(i, glossary_entries, ocr_cues),
            )
        ]
        if not suspect_ids:
            return

        if on_stage is not None:
            on_stage("repairing", 0, len(suspect_ids))

        repaired_done = 0
        if ja_source:
            stage1_hint = (
                "上一次译文存在假名残留、照抄日文原文或漏用术语表，请完整自然地译为目标语言。"
                if use_zh
                else "The previous translation retained kana, echoed Japanese, or missed glossary terms; translate completely and naturally."
            )
            stage2_hint = (
                "严禁输出任何日文平假名或片假名，必须完全翻译为目标语言。"
                if use_zh
                else "Never output any Japanese hiragana or katakana; translate completely into the target language."
            )
        else:
            stage1_hint = (
                "上一次译文存在照抄原文或漏用术语表，请完整自然地译为目标语言。"
                if use_zh
                else "The previous translation echoed the source text or missed glossary terms; translate completely and naturally."
            )
            stage2_hint = (
                "严禁照抄原文，必须完整自然地翻译为目标语言。"
                if use_zh
                else "Never echo the source text; translate completely into the target language."
            )

        repaired_cache_updates: dict[int, str] = {}

        def _repair_one(idx: int, eff_cancel: Any) -> None:
            nonlocal repaired_done
            if eff_cancel.is_set():
                raise JobCancelledError("任务已取消")
            ja_src = str(cues[idx].get("text", ""))
            try:
                cand = _translate_single(idx, forbid_kana=False, repair_hint=stage1_hint, eff_cancel=eff_cancel)
                with state_lock:
                    prev = translations.get(idx, "")
                    if _should_accept_repair(ja_src, prev, cand):
                        translations[idx] = cand
                        repaired_cache_updates[idx] = cand
            except JobCancelledError:
                raise
            except AppError as exc:
                if exc.code != "TRANSLATION_FAILED":
                    raise
                logger.warning("Local repair stage 1 skipped cue %d: %s", idx, exc)
            except Exception as exc:
                logger.warning("Local repair stage 1 skipped cue %d: %s", idx, exc)

            with state_lock:
                cur_tr = translations.get(idx)
            still_bad = any(
                k in ("kana", "echo", "empty")
                for k in check_cue_issues(
                    ja_src,
                    cur_tr,
                    target_lang=target_lang,
                    glossary_entries=_terms_for(idx, glossary_entries, ocr_cues),
                )
            )
            if still_bad and allow_no_kana_grammar:
                try:
                    cand2 = _translate_single(idx, forbid_kana=True, repair_hint=stage2_hint, eff_cancel=eff_cancel)
                    with state_lock:
                        prev2 = translations.get(idx, "")
                        if _should_accept_repair(ja_src, prev2, cand2):
                            translations[idx] = cand2
                            repaired_cache_updates[idx] = cand2
                except JobCancelledError:
                    raise
                except AppError as exc:
                    if exc.code != "TRANSLATION_FAILED":
                        raise
                    logger.warning("Local repair stage 2 warning on cue %d: %s", idx, exc)
                except Exception as exc:
                    logger.warning("Local repair stage 2 warning on cue %d: %s", idx, exc)

            with state_lock:
                repaired_done += 1
                cur_done = repaired_done
            if on_stage is not None:
                on_stage("repairing", cur_done, len(suspect_ids))

        try:
            _run_cancellable_pool(workers, suspect_ids, _repair_one, cancel_event)
        finally:
            if repaired_cache_updates:
                cache.update_many(repaired_cache_updates)

        empty_remaining = [
            i for i in range(total) if not str(translations.get(i) or "").strip()
        ]
        if empty_remaining:
            raise AppError(
                "EMPTY_TRANSLATIONS",
                f"仍有 {len(empty_remaining)} 条字幕译文为空（首条 ID {empty_remaining[0]}），任务已失败退出。",
            )
