"""Freeze the settings that decide a subtitle's result at the moment its job is queued."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from core.errors import AppError
from core.hub import check_gguf_ready
from core.paths import WorkspacePaths
from core.settings import ConfigSnapshot, normalize_base_url
from core.works import WorkGlossaryStore
from llm.vram import inspect_gguf_geometry
from subtitles.zh_style import is_chinese_target

# Nothing outside these lists reaches the job record: no API key, proxy or raw API URL.
_ALWAYS = (
    "ASR_SOURCE_LANG", "ASR_DEGRADED_TOLERANCE", "ASR_MODEL_REPO", "ASR_MODEL_FILE", "ASR_MMPROJ_FILE",
    "ASR_GGUF_PATH", "ASR_MMPROJ_PATH", "ASR_PROMPT", "ASR_HOTWORDS", "ASR_MAX_NEW_TOKENS",
    "ASR_CHUNK_MAX_S", "ASR_CHUNK_MIN_S", "ASR_CHUNK_MIN_PAUSE_S", "ASR_DECODE_TOKENS_PER_SECOND",
    "ASR_REPETITION_PENALTY", "ASR_RECENT_REPEAT_WINDOW", "ASR_RECENT_REPEAT_MIN_COUNT",
    "ASR_RECENT_REPEAT_PENALTY", "SUBTITLE_FILTER_VOCALISATIONS", "SUBTITLE_STRIP_PUNCTUATION",
)
_LOCAL_MODEL = ("LOCAL_TRANSLATION_GGUF_PATH", "LOCAL_TRANSLATION_MODEL_REPO", "LOCAL_TRANSLATION_MODEL_FILE")
_WORDING = (
    "TRANSLATION_STYLE",
    "TRANSLATION_TERM_MALE",
    "TRANSLATION_TERM_FEMALE",
    "TRANSLATION_CUSTOM_GLOSSARY",
)
_GUARDS = ("LOCAL_STOP_PHRASE_GUARD", "LOCAL_SPICY_FALLBACK")


def resolve_local_model(paths: WorkspacePaths, snapshot: ConfigSnapshot) -> Path | None:
    """Return the local GGUF this snapshot would load, or None when it is not on disk."""
    _, found = check_gguf_ready(
        paths,
        str(snapshot.get("LOCAL_TRANSLATION_MODEL_REPO")),
        (str(snapshot.get("LOCAL_TRANSLATION_MODEL_FILE")),),
        (snapshot.raw("LOCAL_TRANSLATION_GGUF_PATH").strip(),),
    )
    return found[0] if found else None


def pinned_model_files(
    paths: WorkspacePaths, snapshot: ConfigSnapshot, job_options: Iterable[dict[str, Any]]
) -> set[Path]:
    """Local models that unfinished jobs were queued with, even if another one is selected by now."""
    pinned: set[Path] = set()
    for options in job_options:
        if "LOCAL_TRANSLATION_GGUF_PATH" in options["settings"]:
            model = resolve_local_model(paths, snapshot.with_overrides(**options["settings"]))
            if model is not None:
                pinned |= {model, model.resolve()}
    return pinned


def freeze_job_options(paths: WorkspacePaths, snapshot: ConfigSnapshot, *, mode: str) -> dict[str, Any]:
    options: dict[str, Any] = {"profile": "", "model": "", "api_endpoint": "", "work": None}
    keys: tuple[str, ...] = _ALWAYS
    if mode == "ja_only":
        pass
    elif snapshot.translation_backend == "openai":
        options.update(
            profile="api",
            model=snapshot.raw("LLM_MODEL_NAME").strip(),
            api_endpoint=_api_endpoint(snapshot),
        )
        keys += ("LLM_MODEL_NAME", *_WORDING)
    else:
        explicit = snapshot.raw("LOCAL_TRANSLATION_GGUF_PATH").strip()
        found = resolve_local_model(paths, snapshot)
        sakura = found is not None and inspect_gguf_geometry(found).sakura
        options["profile"] = "anime" if sakura else ("local" if explicit else "jav")
        options["model"] = Path(explicit or str(snapshot.get("LOCAL_TRANSLATION_MODEL_FILE"))).name
        keys += _LOCAL_MODEL if sakura else (*_LOCAL_MODEL, *_WORDING, *_GUARDS)
        # With an unplugged drive, keep the previous Sakura fallback unless this is a named Hy-MT3.
        offline = explicit and found is None
        use_sakura_work = sakura or (offline and not Path(explicit).name.lower().startswith("hy-mt3"))
        work_key = "SAKURA_WORK_ID" if use_sakura_work else "HYMT_WORK_ID"
        # A work holds Chinese names. The choice itself stays in the settings for the next Chinese job.
        if is_chinese_target(snapshot.target_lang):
            options["work"] = _selected_work(paths, snapshot.raw(work_key).strip())
    options["settings"] = {key: snapshot.raw(key) for key in keys}
    return options


def retry_options(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    previous: dict[str, Any],
    *,
    original_mode: str,
    mode: str,
    refresh: bool,
) -> dict[str, Any]:
    """Keep the original ASR choices on a mode switch, without carrying an unused API profile."""
    if previous and not refresh:
        settings = dict(previous.get("settings", {}))
        settings.setdefault("ASR_DEGRADED_TOLERANCE", "auto")
        if (mode == "ja_only") == (original_mode == "ja_only"):
            return {**previous, "settings": settings}
        snapshot = snapshot.with_overrides(**{k: settings[k] for k in _ALWAYS if k in settings})
    options = freeze_job_options(paths, snapshot, mode=mode)
    for key in ("document_fields", "pdf_ocr"):
        if key in previous:
            options[key] = previous[key]
    return options


def document_options(path: Path, json_fields: str, csv_columns: str, pdf_ocr: str) -> dict[str, str]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return {"pdf_ocr": pdf_ocr}
    if ext in {".json", ".csv"}:
        return {"document_fields": (json_fields if ext == ".json" else csv_columns).strip()}
    return {}


def check_api_endpoint(options: dict[str, Any], snapshot: ConfigSnapshot) -> None:
    """Stop rather than send today's API key to the service this job was queued for, or the reverse."""
    if options.get("profile") != "api":
        return
    queued, current = str(options.get("api_endpoint") or ""), _api_endpoint(snapshot)
    if queued != current:
        raise AppError(
            "API_ENDPOINT_CHANGED",
            f"任务入队时用的接口是 {queued or '未设置'}，现在的设置是 {current or '未设置'}。"
            "密钥不随任务保存，为避免发错服务已停止。请改回原接口后重试，或选「按当前设置重试」。",
        )


def _api_endpoint(snapshot: ConfigSnapshot) -> str:
    # Scheme, host and path only: a URL may carry credentials or a key in its query.
    try:
        parts = urlsplit(normalize_base_url(snapshot.raw("OPENAI_COMPATIBILITY_BASE_URL")))
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return ""
    return f"{parts.scheme}://{parts.hostname}{port}{parts.path}"


def _selected_work(paths: WorkspacePaths, work_id: str) -> dict[str, Any] | None:
    if not work_id:
        return None
    work = WorkGlossaryStore(paths).get(work_id)
    return {key: work[key] for key in ("id", "name", "terms", "count")}
