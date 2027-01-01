"""FastAPI application factory and REST/SSE routes for SubSakura desktop console."""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from core.errors import AppError, JobCancelledError, OutputConflictError, redact_url_credentials
from core.mux import VALID_MUX_MODES
from core.hub import build_sync_http_client, start_llama_runtime_prefetch
from core.media import SUBTITLE_EXTENSIONS
from core.paths import WorkspaceInstanceLock, WorkspacePaths, default_paths, read_app_version
from core.settings import (
    SPEC_BY_KEY,
    UI_WRITABLE_KEYS,
    VALID_PROXY_PROTOCOLS,
    VALID_SUBTITLE_MODES,
    SettingsManager,
    build_proxy_url,
    mask_secret,
    normalize_base_url,
    validate_hf_endpoint,
    validate_proxy_host,
    validate_proxy_port,
)
from core.works import MAX_TERM_CHARS, export_work, merge_work_terms, parse_work_terms
from llm.prompt import preview_jav_candidates
from llm.transport import fetch_available_models
from llm.vram import inspect_gguf_geometry
from subtitles.srt import parse_srt_bytes
from subtitles.term_candidates import extract_term_candidates
from web.desktop import find_picture, list_pictures, remind, shut_down_computer, suspend_computer
from web.runtime import WebRuntime
from web.security import (
    MAX_BATCH_VIDEO_PATHS,
    PICTURE_DIALOG_ID,
    LocalOriginSecurityMiddleware,
    open_video_with_subtitle,
    pick_native_directory,
    pick_native_folder_with_status,
    pick_native_videos,
    resolve_dropped_video_paths_with_status,
    reveal_in_folder,
)


class SubmitJobsBody(BaseModel):
    video_paths: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_VIDEO_PATHS)
    output_format: Literal["source", "srt"] = "source"
    output_subfolder: bool = False
    json_fields: str = Field(default="", max_length=1024)
    csv_columns: str = Field(default="", max_length=1024)
    pdf_ocr: Literal["auto", "vertical", "horizontal", "off"] = "auto"
    mode: str = "zh"
    output_dir: str = ""
    max_workers: int = Field(default=4, ge=1, le=64)
    on_exists: str | None = None


class PreflightJobsBody(BaseModel):
    preview_lang: str | None = None
    video_paths: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_VIDEO_PATHS)
    output_format: Literal["source", "srt"] = "source"
    output_subfolder: bool = False
    mode: str = "zh"
    output_dir: str = ""


class ReexportJobBody(BaseModel):
    mode: str = "zh"
    output_dir: str = ""


class MuxJobBody(BaseModel):
    mode: str = ""
    output_dir: str = ""


class MuxCancelBody(BaseModel):
    job_id: str = ""
    mux_id: str = ""


class RetranslateJobBody(BaseModel):
    mode: str = ""


class RetryJobBody(BaseModel):
    mode: str = ""
    use_current_settings: bool = False


class BulkRetryBody(RetryJobBody):
    runs: dict[str, str] | None = None


class WorkBody(BaseModel):
    name: str = Field(..., max_length=200)
    terms: str = Field(default="", max_length=400_000)


class WorkUpdateBody(WorkBody):
    revision: int


class MergeTermsBody(BaseModel):
    current: str = Field(default="", max_length=400_000)
    incoming: str = Field(default="", max_length=400_000)
    replace: list[str] = Field(default_factory=list, max_length=2000)


class TermCandidatesBody(BaseModel):
    """One source: a finished job, or the content of a subtitle file picked in the page. Never a path."""

    job_id: str = ""
    srt_base64: str = Field(default="", max_length=12_000_000)
    glossary: str = Field(default="", max_length=400_000)


class DraftNamesBody(BaseModel):
    sources: list[str] = Field(..., min_length=1, max_length=60)


class JavCandidatesBody(BaseModel):
    glossary: str = Field(default="", max_length=400_000)


class SettingsUpdateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    TRANSLATION_BACKEND: str | None = None
    LOCAL_TRANSLATION_GGUF_PATH: str | None = None
    SAKURA_WORK_ID: str | None = None
    HYMT_WORK_ID: str | None = None
    LOCAL_STOP_PHRASE_GUARD: bool | None = None
    LOCAL_SPICY_FALLBACK: bool | None = None
    API_KEY: str | None = None
    OPENAI_COMPATIBILITY_BASE_URL: str | None = None
    LLM_MODEL_NAME: str | None = None
    TRANSLATION_MAX_WORKERS: int | None = Field(default=None, ge=1, le=64)
    TARGET_LANG: str | None = None
    TRANSLATION_STYLE: str | None = None
    TRANSLATION_TERM_MALE: str | None = None
    TRANSLATION_TERM_FEMALE: str | None = None
    TRANSLATION_CUSTOM_GLOSSARY: str | None = None
    SUBTITLE_FILTER_VOCALISATIONS: bool | None = None
    SUBTITLE_STRIP_PUNCTUATION: bool | None = None
    PROXY_ENABLED: bool | None = None
    PROXY_PROTOCOL: str | None = None
    PROXY_HOST: str | None = None
    PROXY_PORT: str | int | None = None
    CN_MIRROR_ENABLED: bool | None = None
    HF_ENDPOINT: str | None = None


class ProxyTestBody(BaseModel):
    protocol: str = "http"
    host: str = ""
    port: str | int = ""


class JobActionBody(BaseModel):
    job_id: str


class AllDoneBody(BaseModel):
    action: Literal["remind", "sleep", "shutdown"]


class DroppedPathsBody(BaseModel):
    paths: list[str] = Field(default_factory=list)


class AutoUpdateBody(BaseModel):
    enabled: bool


class StorageCleanBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    categories: list[str] = Field(default_factory=list)
    model_item_ids: list[str] = Field(default_factory=list)


class PageFiles(StaticFiles):
    """The window keeps its cache between starts. It has to ask every time, or an update would show old files."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _state_headers(epoch: int, revision: int) -> dict[str, str]:
    return {
        "X-Jobs-Epoch": str(epoch),
        "X-Jobs-Revision": str(revision),
        "Cache-Control": "no-store",
    }


def create_app(
    *,
    paths: WorkspacePaths | None = None,
    settings: SettingsManager | None = None,
    instance_lock: WorkspaceInstanceLock | None = None,
    on_restart_for_update: Callable[[], None] | None = None,
    start_background_probes: bool = True,
    start_worker: bool = True,
) -> FastAPI:
    ws = paths or default_paths()
    runtime = WebRuntime(
        paths=ws,
        settings=settings,
        instance_lock=instance_lock,
        on_restart_for_update=on_restart_for_update,
        start_worker=start_worker,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_background_probes:
            runtime.start_background_tasks()
        yield
        runtime.shutdown()

    app = FastAPI(title="SubSakura", version=read_app_version(ws.root), lifespan=lifespan)
    app.state.runtime = runtime
    app.add_middleware(LocalOriginSecurityMiddleware)

    def rt() -> WebRuntime:
        return app.state.runtime

    @app.exception_handler(OutputConflictError)
    async def _handle_conflict(_req: Request, exc: OutputConflictError) -> JSONResponse:
        return JSONResponse(
            {
                "detail": exc.user_message,
                "code": exc.code,
                "output_path": exc.output_path,
                "job_id": exc.existing_job_id,
            },
            status_code=409,
        )

    @app.exception_handler(AppError)
    async def _handle_app_error(_req: Request, exc: AppError) -> JSONResponse:
        status_map = {
            "UPDATE_IN_PROGRESS": 409,
            "UPDATE_CONFLICT": 409,
            "UPDATE_DISABLED": 409,
            "NO_UPDATE_AVAILABLE": 409,
            "MISSING_RELEASE_ASSETS": 409,
            "MODEL_UPDATE_IN_PROGRESS": 409,
            "MODEL_UPDATE_BLOCKED": 409,
            "MODEL_CUSTOM_CONFIG": 409,
            "STORAGE_CLEANUP_IN_PROGRESS": 409,
            "STORAGE_CLEANUP_BLOCKED": 409,
            "GIT_WORKTREE": 409,
            "API_KEY_MISSING": 400,
            "MODEL_NAME_MISSING": 400,
            "MODELS_FETCH_FAILED": 502,
            "MODELS_INVALID_RESPONSE": 502,
            "INVALID_MODE": 400,
            "INVALID_SRT": 400,
            "INVALID_DOCUMENT": 400,
            "NO_TRANSLATION_IN_ARCHIVE": 400,
            "EMPTY_ARCHIVE": 400,
            "JOB_NOT_DONE": 409,
            "VERSION_UNAVAILABLE": 409,
            "CORRUPT_GENERATION": 409,
            "TARGET_EXISTS": 409,
            "SRT_NOT_FOUND": 404,
            "MUX_BUSY": 409,
            "MUX_JOB_MISMATCH": 409,
            "MUX_UNSUPPORTED_SOURCE": 400,
            "SOURCE_VIDEO_MISSING": 404,
            "INSUFFICIENT_DISK_SPACE": 400,
            "INVALID_OUTPUT_PATH": 400,
            "OUTPUT_CONFLICT": 409,
            "WORK_INVALID": 400,
            "WORK_NOT_FOUND": 404,
            "WORK_NAME_EXISTS": 409,
            "WORK_STALE": 409,
            "WORKS_BUSY": 409,
            "SAKURA_UNAVAILABLE": 400,
            "LOCAL_MODEL_BUSY": 409,
            "CUDA_FATAL": 409,
        }
        return JSONResponse(
            {"detail": exc.user_message, "code": exc.code},
            status_code=status_map.get(exc.code, 500),
        )

    # --- Config & Settings Routes --------------------------------------------

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        r = rt()
        snap = r.settings.current()
        return {
            "version": read_app_version(r.paths.root),
            "epoch": r.store.epoch,
            "revision": r.store.current_revision(),
            "file_error": r.settings.file_error,
            "issues": [
                {"key": i.key, "raw": i.raw_value, "message": i.message}
                for i in snap.issues
            ],
            "recent_logs": r.event_bus.recent_logs(),
        }

    def local_models(root: Path) -> list[str]:
        return sorted(
            f"models/local/{p.name}" for p in (root / "models/local").glob("*.gguf")
            if p.name.lower().startswith(("sakura", "hy-mt3")) and p.is_file() and p.stat().st_size
        )

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        r = rt()
        snap = r.settings.current()
        host = snap.raw("PROXY_HOST").strip()
        port = snap.raw("PROXY_PORT").strip()
        api_key = snap.raw("API_KEY").strip()
        models = local_models(r.paths.root)
        works, works_error = [], ""
        try:
            works = [{k: w[k] for k in ("id", "name", "count")} for w in r.works.list_all()]
        except AppError as exc:
            works_error = exc.user_message
        return {
            "works": works,
            "works_error": works_error,
            "work_id": snap.raw("SAKURA_WORK_ID"),
            "hymt_work_id": snap.raw("HYMT_WORK_ID"),
            "translation_backend": snap.translation_backend,
            "local_models": models,
            "sakura_models": [m for m in models if inspect_gguf_geometry(r.paths.root / m).sakura],
            "default_model_file": snap.get("LOCAL_TRANSLATION_MODEL_FILE"),
            "local_gguf": snap.raw("LOCAL_TRANSLATION_GGUF_PATH"),
            "stop_phrase_guard": snap.get("LOCAL_STOP_PHRASE_GUARD"),
            "spicy_fallback": snap.get("LOCAL_SPICY_FALLBACK"),
            "has_api_key": bool(api_key),
            "api_key_preview": mask_secret(api_key),
            "base_url": snap.raw("OPENAI_COMPATIBILITY_BASE_URL") or "https://openrouter.ai/api/v1",
            "model": snap.raw("LLM_MODEL_NAME"),
            "max_workers": int(snap.get("TRANSLATION_MAX_WORKERS", 4)),
            "target_lang": snap.target_lang,
            "translation_style": snap.translation_style,
            "term_male": snap.term_male,
            "term_female": snap.term_female,
            "custom_glossary": snap.glossary,
            "filter_vocalisations": snap.filter_vocalisations,
            "strip_punctuation": snap.strip_punctuation,
            "proxy_enabled": bool(host and port),
            "proxy_protocol": snap.get("PROXY_PROTOCOL", "http"),
            "proxy_host": host,
            "proxy_port": port,
            "cn_mirror_enabled": snap.cn_mirror_enabled,
            "hf_endpoint": snap.raw("HF_ENDPOINT"),
        }

    @app.post("/api/settings")
    async def post_settings(body: SettingsUpdateBody) -> dict[str, Any]:
        r = rt()
        prev_snap = r.settings.current()
        updates: dict[str, Any] = {}

        if body.LOCAL_TRANSLATION_GGUF_PATH is not None:
            path = body.LOCAL_TRANSLATION_GGUF_PATH.strip()
            if path != prev_snap.raw("LOCAL_TRANSLATION_GGUF_PATH"):
                if path and path not in local_models(r.paths.root):
                    raise HTTPException(400, "请选择 models/local 目录中的 Sakura 或 Hy-MT3 模型")
                updates["LOCAL_TRANSLATION_GGUF_PATH"] = path
        for key in ("SAKURA_WORK_ID", "HYMT_WORK_ID"):
            value = getattr(body, key)
            if value is not None:
                work_id = value.strip()
                if work_id and work_id != prev_snap.raw(key):
                    r.works.get(work_id)
                updates[key] = work_id
        if body.TRANSLATION_BACKEND is not None:
            if body.TRANSLATION_BACKEND not in SPEC_BY_KEY["TRANSLATION_BACKEND"].choices:
                raise HTTPException(400, f"不支持的翻译后端：{body.TRANSLATION_BACKEND}")
            updates["TRANSLATION_BACKEND"] = body.TRANSLATION_BACKEND
        for key in ("API_KEY", "LLM_MODEL_NAME", "TARGET_LANG"):
            val = getattr(body, key)
            if val is not None and val.strip():
                updates[key] = val.strip()
        if body.OPENAI_COMPATIBILITY_BASE_URL is not None and body.OPENAI_COMPATIBILITY_BASE_URL.strip():
            try:
                updates["OPENAI_COMPATIBILITY_BASE_URL"] = normalize_base_url(body.OPENAI_COMPATIBILITY_BASE_URL)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        if body.TRANSLATION_MAX_WORKERS is not None:
            updates["TRANSLATION_MAX_WORKERS"] = str(body.TRANSLATION_MAX_WORKERS)
        for key, label, single_line in (
            ("TRANSLATION_STYLE", "翻译风格提示词", False),
            ("TRANSLATION_TERM_MALE", "男性默认部位译词", True),
            ("TRANSLATION_TERM_FEMALE", "女性默认部位译词", True),
            ("TRANSLATION_CUSTOM_GLOSSARY", "自定义术语表", False),
            ("HF_ENDPOINT", "HF 镜像地址", True),
        ):
            raw_val = getattr(body, key)
            if raw_val is not None:
                cleaned = (
                    " ".join(raw_val.split())
                    if single_line
                    else raw_val.replace("\r\n", "\n").replace("\r", "\n").strip()
                )
                max_len = SPEC_BY_KEY[key].maximum
                if max_len is not None and len(cleaned) > int(max_len):
                    raise HTTPException(400, f"{label}不能超过 {int(max_len)} 字")
                if key == "HF_ENDPOINT":
                    try:
                        cleaned = validate_hf_endpoint(cleaned)
                    except ValueError as exc:
                        raise HTTPException(400, str(exc)) from exc
                updates[key] = cleaned
        if body.SUBTITLE_FILTER_VOCALISATIONS is not None:
            updates["SUBTITLE_FILTER_VOCALISATIONS"] = "1" if body.SUBTITLE_FILTER_VOCALISATIONS else "0"
        for key in ("LOCAL_STOP_PHRASE_GUARD", "LOCAL_SPICY_FALLBACK"):
            value = getattr(body, key)
            if value is not None:
                updates[key] = "1" if value else "0"
        if body.SUBTITLE_STRIP_PUNCTUATION is not None:
            updates["SUBTITLE_STRIP_PUNCTUATION"] = "1" if body.SUBTITLE_STRIP_PUNCTUATION else "0"
        if body.CN_MIRROR_ENABLED is not None:
            updates["CN_MIRROR_ENABLED"] = "1" if body.CN_MIRROR_ENABLED else "0"

        if body.PROXY_ENABLED is False:
            updates["PROXY_HOST"] = ""
            updates["PROXY_PORT"] = ""
        elif (
            body.PROXY_ENABLED is True
            or body.PROXY_PROTOCOL is not None
            or body.PROXY_HOST is not None
            or body.PROXY_PORT is not None
        ):
            proto = (body.PROXY_PROTOCOL or prev_snap.get("PROXY_PROTOCOL", "http")).strip().lower()
            if proto not in VALID_PROXY_PROTOCOLS:
                raise HTTPException(400, f"不支持的代理协议：{proto}")
            try:
                host = validate_proxy_host(
                    body.PROXY_HOST if body.PROXY_HOST is not None else prev_snap.raw("PROXY_HOST")
                )
                port = validate_proxy_port(
                    body.PROXY_PORT if body.PROXY_PORT is not None else prev_snap.raw("PROXY_PORT")
                )
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            if body.PROXY_ENABLED is True and (not host or not port):
                raise HTTPException(400, "启用代理时请完整填写代理地址与端口")
            updates["PROXY_PROTOCOL"] = proto
            updates["PROXY_HOST"] = host
            updates["PROXY_PORT"] = port

        disallowed = set(updates.keys()) - UI_WRITABLE_KEYS
        if disallowed:
            raise HTTPException(400, f"不允许通过网页修改配置项：{sorted(disallowed)}")
        if not updates:
            return await get_settings()

        try:
            new_snap = await asyncio.to_thread(r.save_settings_guarded, updates)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        if prev_snap.translation_backend == "llamacpp" and new_snap.translation_backend != "llamacpp":
            gpu_snap = r.gpu.status_snapshot()
            if not (gpu_snap["busy"] and gpu_snap["owner"] == "llm"):
                await asyncio.to_thread(r.runner.llama_server.shutdown)
        elif new_snap.translation_backend == "llamacpp":
            start_llama_runtime_prefetch(r.paths, new_snap, r.event_bus)

        await asyncio.to_thread(
            r.model_updater.refresh_local_status,
            allow_compute_hash=True,
            max_sync_hash_bytes=64 * 1024 * 1024,
            emit=True,
        )
        return await get_settings()

    # --- Glossary Routes -----------------------------------------------------

    @app.post("/api/works")
    async def create_work(body: WorkBody) -> dict[str, Any]:
        return rt().works.create(body.name, body.terms)

    @app.post("/api/works/merge")
    async def merge_terms(body: MergeTermsBody) -> dict[str, Any]:
        return merge_work_terms(body.current, body.incoming, body.replace)

    @app.get("/api/works/{work_id}")
    async def get_work(work_id: str) -> dict[str, Any]:
        return rt().works.get(work_id)

    @app.put("/api/works/{work_id}")
    async def update_work(work_id: str, body: WorkUpdateBody) -> dict[str, Any]:
        return rt().works.update(work_id, name=body.name, terms=body.terms, revision=body.revision)

    @app.delete("/api/works/{work_id}")
    async def delete_work(work_id: str, revision: int = Query(...)) -> dict[str, Any]:
        r = rt()
        r.works.delete(work_id, revision=revision)
        snap = r.settings.current()
        clear = {key: "" for key in ("SAKURA_WORK_ID", "HYMT_WORK_ID") if snap.raw(key) == work_id}
        if clear:
            r.settings.save(clear)
        return {"ok": True}

    @app.post("/api/works/{work_id}/export")
    async def export_work_file(work_id: str) -> dict[str, Any]:
        work = rt().works.get(work_id)
        folder = await asyncio.to_thread(pick_native_directory, "选择词表保存位置")
        return {"path": str(await asyncio.to_thread(export_work, work, Path(folder))) if folder else ""}

    @app.post("/api/term-candidates")
    async def term_candidates(body: TermCandidatesBody) -> dict[str, Any]:
        if body.job_id:
            payload, _, _, _ = await asyncio.to_thread(rt().get_job_subtitles, body.job_id)
            if payload is None:
                raise HTTPException(404, "找不到该任务")
            cues = [{"text": c["ja"], "translation": c["translation"]} for c in payload["cues"]]
        else:
            try:
                raw = base64.b64decode(body.srt_base64, validate=True)
            except ValueError as exc:
                raise HTTPException(400, "字幕文件内容不完整，请重新选择。") from exc
            cues = await asyncio.to_thread(parse_srt_bytes, raw, "所选文件")
        known = {term.source: term.wording for term in parse_work_terms(body.glossary)[0]}
        rows = await asyncio.to_thread(extract_term_candidates, cues)
        return {
            "rows": [{**row, "current": known.get(row["source"], "")} for row in rows],
            "cue_count": len(cues),
        }

    @app.post("/api/term-candidates/draft-names")
    async def draft_term_names(body: DraftNamesBody) -> dict[str, Any]:
        sources = [" ".join(s.split())[:MAX_TERM_CHARS] for s in body.sources]
        try:
            return {"names": await asyncio.to_thread(rt().draft_term_names, sources)}
        except JobCancelledError as exc:
            raise HTTPException(409, "已停止生成译名") from exc

    @app.post("/api/jav-candidates")
    async def jav_candidates(body: JavCandidatesBody) -> dict[str, Any]:
        return {"rows": preview_jav_candidates(body.glossary)}

    @app.post("/api/proxy/test")
    async def test_proxy(body: ProxyTestBody) -> dict[str, Any]:
        r = rt()
        proto = body.protocol.strip().lower()
        if proto not in VALID_PROXY_PROTOCOLS:
            raise HTTPException(400, f"不支持的代理协议：{proto}")
        try:
            host = validate_proxy_host(body.host)
            port = validate_proxy_port(body.port)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not host or not port:
            raise HTTPException(400, "请先完整填写代理地址与端口")

        probe_snap = r.settings.current().with_overrides(
            PROXY_PROTOCOL=proto,
            PROXY_HOST=host,
            PROXY_PORT=port,
        )
        probe_url = probe_snap.hf_endpoint + "/api/whoami-v2"
        proxy_url = build_proxy_url(proto, host, port)

        def _probe() -> tuple[bool, str]:
            import time

            t0 = time.perf_counter()
            try:
                with build_sync_http_client(probe_snap, timeout_s=12.0, proxy_override=proxy_url) as client:
                    resp = client.get(probe_url)
                    # 200 or 401 on /api/whoami-v2 both prove TLS + HTTP reachability to HuggingFace.
                    if resp.status_code in (200, 401):
                        ms = int((time.perf_counter() - t0) * 1000)
                        return (True, f"连接成功 ({ms} ms)")
                    return (False, f"远端返回 HTTP {resp.status_code}")
            except Exception as exc:
                return (False, redact_url_credentials(str(exc))[:180])

        ok, detail = await asyncio.to_thread(_probe)
        if ok:
            try:
                await asyncio.to_thread(
                    r.save_settings_guarded,
                    {"PROXY_PROTOCOL": proto, "PROXY_HOST": host, "PROXY_PORT": port},
                )
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        return {"ok": ok, "proxy": proxy_url, "message": detail}

    @app.get("/api/models")
    async def get_models(base_url: str = Query(default="")) -> dict[str, Any]:
        snap = rt().settings.current()
        try:
            models = await asyncio.to_thread(
                fetch_available_models,
                snap,
                base_url_override=base_url,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"models": models}

    @app.get("/api/model-requirements")
    async def get_model_requirements(probe_cuda: bool = Query(default=True)) -> dict[str, Any]:
        return await asyncio.to_thread(
            rt().model_readiness, include_cuda_probe=probe_cuda
        )

    # --- Jobs & GPU Routes ---------------------------------------------------

    @app.get("/api/jobs")
    async def list_jobs(response: Response) -> dict[str, Any]:
        r = rt()
        jobs, epoch, rev = await asyncio.to_thread(r.store.list_jobs)
        for k, v in _state_headers(epoch, rev).items():
            response.headers[k] = v
        return {"jobs": jobs, "pausing": r.is_pausing(), "epoch": epoch, "revision": rev}

    @app.post("/api/jobs/pause-all")
    async def pause_all_jobs(response: Response) -> dict[str, Any]:
        res = await asyncio.to_thread(rt().pause_all_jobs)
        for k, v in _state_headers(res["epoch"], res["revision"]).items():
            response.headers[k] = v
        return res

    @app.post("/api/jobs/resume-all")
    async def resume_all_jobs(response: Response) -> dict[str, Any]:
        res = await asyncio.to_thread(rt().resume_all_jobs)
        for k, v in _state_headers(res["epoch"], res["revision"]).items():
            response.headers[k] = v
        return res

    def _resolve_batch_inputs(raw_paths: list[str], raw_output_dir: str) -> tuple[list[Path], str]:
        r = rt()
        cleaned_paths: list[Path] = []
        for raw_p in raw_paths:
            p = Path(raw_p.strip()).expanduser()
            if not p.is_file():
                raise ValueError(f"文件不存在：{raw_p}")
            cleaned_paths.append(p.resolve())
        out_dir = raw_output_dir.strip()
        if out_dir:
            out_p = Path(out_dir).expanduser()
            if out_p.is_file():
                raise ValueError(f"输出目录不能是已有文件：{out_dir}")
            if out_p.resolve().is_relative_to(r.paths.outputs_dir.resolve()):
                raise AppError("INVALID_OUTPUT_PATH", "目标输出目录不能指向程序内部归档目录 outputs/，请选择其他目录。")
        return (cleaned_paths, out_dir)

    @app.post("/api/jobs/preflight")
    async def preflight_jobs(body: PreflightJobsBody) -> dict[str, Any]:
        if body.mode not in VALID_SUBTITLE_MODES:
            raise HTTPException(400, f"无效的字幕输出模式：{body.mode}")
        r = rt()

        def _run_preflight() -> dict[str, Any]:
            if body.output_dir.strip() and body.output_subfolder:
                raise HTTPException(400, "自定义输出目录和源目录下的译文文件夹不可同时指定。")
            cleaned_paths, out_dir = _resolve_batch_inputs(body.video_paths, body.output_dir)
            return r.preflight_jobs(
                cleaned_paths,
                preview_lang=body.preview_lang,
                output_format=body.output_format,
                output_subfolder=body.output_subfolder,
                mode=body.mode,
                output_dir=out_dir,
            )

        try:
            return await asyncio.to_thread(_run_preflight)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/jobs")
    async def create_jobs(body: SubmitJobsBody, response: Response) -> dict[str, Any]:
        if body.mode not in VALID_SUBTITLE_MODES:
            raise HTTPException(400, f"无效的字幕输出模式：{body.mode}")
        r = rt()

        def _run_submit() -> dict[str, Any]:
            if body.output_dir.strip() and body.output_subfolder:
                raise HTTPException(400, "自定义输出目录和源目录下的译文文件夹不可同时指定。")
            cleaned_paths, out_dir = _resolve_batch_inputs(body.video_paths, body.output_dir)
            return r.submit_user_paths(
                cleaned_paths,
                output_format=body.output_format,
                output_subfolder=body.output_subfolder,
                mode=body.mode,
                output_dir=out_dir,
                max_workers=body.max_workers,
                json_fields=body.json_fields, csv_columns=body.csv_columns, pdf_ocr=body.pdf_ocr,
                on_exists=body.on_exists,
            )

        try:
            res = await asyncio.to_thread(_run_submit)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        for k, v in _state_headers(int(res["epoch"]), int(res["revision"])).items():
            response.headers[k] = v
        return res

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str, response: Response) -> dict[str, Any]:
        job, is_tomb, epoch, rev = await asyncio.to_thread(rt().store.get_job, job_id)
        for k, v in _state_headers(epoch, rev).items():
            response.headers[k] = v
        if job is not None:
            return job
        if is_tomb:
            raise HTTPException(status_code=410, detail="该任务已被删除")
        raise HTTPException(status_code=404, detail="找不到该任务")

    @app.get("/api/jobs/{job_id}/comparison")
    async def get_comparison(job_id: str, other_id: str = "") -> dict[str, Any]:
        try:
            return await asyncio.to_thread(rt().compare_job, job_id, other_id)
        except KeyError as exc:
            raise HTTPException(404, "找不到该任务") from exc

    @app.get("/api/jobs/{job_id}/subtitles")
    async def get_job_subtitles(job_id: str, response: Response) -> dict[str, Any]:
        payload, is_tomb, epoch, rev = await asyncio.to_thread(rt().get_job_subtitles, job_id)
        for k, v in _state_headers(epoch, rev).items():
            response.headers[k] = v
        if payload is not None:
            return payload
        if is_tomb:
            raise HTTPException(status_code=410, detail="该任务已被删除")
        raise HTTPException(status_code=404, detail="找不到该任务")

    @app.delete("/api/jobs/{job_id}")
    async def remove_or_cancel_job(
        job_id: str, response: Response, intent: Literal["", "cancel", "delete"] = "", run_id: str = ""
    ) -> dict[str, Any]:
        try:
            res = await asyncio.to_thread(rt().cancel_or_delete_job, job_id, intent=intent, run_id=run_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        for k, v in _state_headers(res["epoch"], res["revision"]).items():
            response.headers[k] = v
        if res["action"] == "missing":
            raise HTTPException(404, "找不到该任务")
        return res

    @app.delete("/api/jobs")
    async def clear_finished_jobs(response: Response, keep_failed: bool = False) -> dict[str, Any]:
        r = rt()
        removed, rev = await asyncio.to_thread(r.clear_finished, keep_failed=keep_failed)
        for k, v in _state_headers(r.store.epoch, rev).items():
            response.headers[k] = v
        return {"removed": removed, "epoch": r.store.epoch, "revision": rev}

    @app.post("/api/jobs/{job_id}/move-next")
    async def move_job_next(job_id: str, response: Response) -> dict[str, Any]:
        r = rt()
        try:
            updated = await asyncio.to_thread(r.move_job_next, job_id)
        except KeyError as exc:
            raise HTTPException(404, "找不到该任务") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        for k, v in _state_headers(r.store.epoch, int(updated["revision"])).items():
            response.headers[k] = v
        return updated

    @app.post("/api/jobs/retry-failed")
    async def retry_failed_jobs(
        response: Response,
        body: BulkRetryBody | None = None,
    ) -> dict[str, Any]:
        req_mode = str(body.mode or "").strip() if body is not None else ""
        if req_mode and req_mode not in VALID_SUBTITLE_MODES:
            raise HTTPException(400, f"无效的字幕输出模式：{req_mode}")
        r = rt()
        res = await asyncio.to_thread(
            r.retry_failed_jobs, mode=req_mode, runs=body.runs if body else None,
            use_current_settings=bool(body and body.use_current_settings),
        )
        for k, v in _state_headers(int(res["epoch"]), int(res["revision"])).items():
            response.headers[k] = v
        return res

    @app.post("/api/jobs/{job_id}/retry")
    async def retry_job(
        job_id: str,
        response: Response,
        body: RetryJobBody | None = None,
    ) -> dict[str, Any]:
        req_mode = str(body.mode or "").strip() if body is not None else ""
        if req_mode and req_mode not in VALID_SUBTITLE_MODES:
            raise HTTPException(400, f"无效的字幕输出模式：{req_mode}")
        r = rt()
        try:
            updated = await asyncio.to_thread(
                r.retry_job, job_id, mode=req_mode, use_current_settings=bool(body and body.use_current_settings),
            )
        except KeyError as exc:
            raise HTTPException(404, "找不到该任务") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        for k, v in _state_headers(r.store.epoch, int(updated["revision"])).items():
            response.headers[k] = v
        return updated

    @app.post("/api/jobs/{job_id}/reexport")
    async def reexport_job(job_id: str, body: ReexportJobBody) -> dict[str, Any]:
        if body.mode not in VALID_SUBTITLE_MODES:
            raise HTTPException(400, f"无效的字幕输出模式：{body.mode}")
        r = rt()
        try:
            return await asyncio.to_thread(
                r.reexport_job,
                job_id,
                mode=body.mode,
                output_dir=body.output_dir,
            )
        except KeyError as exc:
            raise HTTPException(404, "找不到该任务") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/mux/status")
    async def get_mux_status() -> dict[str, Any]:
        return rt().mux_status()

    @app.post("/api/jobs/{job_id}/mux")
    async def start_mux_job(job_id: str, body: MuxJobBody) -> dict[str, Any]:
        if body.mode and body.mode not in VALID_MUX_MODES:
            raise HTTPException(400, f"无效的 MKV 封装模式：{body.mode}")
        r = rt()
        try:
            return await asyncio.to_thread(
                r.start_mux_job,
                job_id,
                mode=body.mode,
                output_dir=body.output_dir,
            )
        except KeyError as exc:
            raise HTTPException(404, "找不到该任务") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/mux/cancel")
    async def cancel_mux_job(body: MuxCancelBody | None = None) -> dict[str, Any]:
        return rt().cancel_mux_job(
            job_id=body.job_id if body is not None else "",
            mux_id=body.mux_id if body is not None else "",
        )

    @app.post("/api/jobs/{job_id}/retranslate")
    async def retranslate_job(job_id: str, body: RetranslateJobBody, response: Response) -> dict[str, Any]:
        if body.mode and body.mode not in ("zh", "bilingual"):
            raise HTTPException(400, f"重新翻译仅支持译文或双语模式：{body.mode}")
        r = rt()
        try:
            res = await asyncio.to_thread(r.retranslate_job, job_id, mode=body.mode)
        except KeyError as exc:
            raise HTTPException(404, "找不到该任务") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        for k, v in _state_headers(int(res["epoch"]), int(res["revision"])).items():
            response.headers[k] = v
        return res

    @app.get("/api/gpu-state")
    async def get_gpu_state() -> dict[str, Any]:
        return rt().gpu.status_snapshot()

    @app.post("/api/gpu-cleanup/retry")
    async def retry_gpu_cleanup() -> dict[str, Any]:
        return await asyncio.to_thread(rt().gpu.retry_cleanup)

    # --- Native File Picker & Explorer/Player Routes -------------------------

    @app.post("/api/pick-files")
    async def api_pick_files() -> dict[str, Any]:
        paths_list = await asyncio.to_thread(pick_native_videos)
        truncated = len(paths_list) > MAX_BATCH_VIDEO_PATHS
        if truncated:
            paths_list = paths_list[:MAX_BATCH_VIDEO_PATHS]
        return {"paths": paths_list, "truncated": truncated, "limit": MAX_BATCH_VIDEO_PATHS}

    @app.post("/api/pick-folder")
    async def api_pick_folder() -> dict[str, Any]:
        paths_list, truncated = await asyncio.to_thread(pick_native_folder_with_status)
        return {"paths": paths_list, "truncated": truncated, "limit": MAX_BATCH_VIDEO_PATHS}

    @app.post("/api/pick-output-dir")
    async def api_pick_output_dir() -> dict[str, Any]:
        selected = await asyncio.to_thread(pick_native_directory, "选择输出目录")
        return {"path": selected}

    # --- Background Picture, Reminder, Sleep & Shutdown Routes ---------------

    def _pictures() -> dict[str, Any]:
        folder = rt().settings.current().raw("UI_PICTURE_FOLDER")
        return {"folder": folder, "names": list_pictures(folder)}

    @app.get("/api/pictures")
    async def api_pictures() -> dict[str, Any]:
        return await asyncio.to_thread(_pictures)

    @app.post("/api/pictures/pick-folder")
    async def api_pick_picture_folder() -> dict[str, Any]:
        selected = await asyncio.to_thread(pick_native_directory, "选择放背景图片的文件夹", PICTURE_DIALOG_ID)
        if selected:
            try:
                await asyncio.to_thread(rt().save_settings_guarded, {"UI_PICTURE_FOLDER": selected})
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        return {"picked": bool(selected), **await asyncio.to_thread(_pictures)}

    @app.get("/api/pictures/file")
    async def api_picture_file(name: str) -> FileResponse:
        path = await asyncio.to_thread(find_picture, rt().settings.current().raw("UI_PICTURE_FOLDER"), name)
        if path is None:
            raise HTTPException(404, "找不到这张图片")
        return FileResponse(path, headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"})

    @app.post("/api/all-done")
    async def api_all_done(body: AllDoneBody) -> dict[str, Any]:
        if body.action == "remind":
            await asyncio.to_thread(remind)
            return {"ok": True}
        try:
            done = await asyncio.to_thread(rt().when_idle, suspend_computer if body.action == "sleep" else shut_down_computer)
        except (OSError, subprocess.SubprocessError) as exc:
            raise HTTPException(500, f"系统没有接受这个操作：{exc}") from exc
        if not done:
            raise HTTPException(409, "还有工作没有结束，或者开着另一个 SubSakura 窗口，没有让电脑睡眠或关机")
        return {"ok": True}

    @app.post("/api/resolve-dropped")
    async def api_resolve_dropped(body: DroppedPathsBody) -> dict[str, Any]:
        paths_list, truncated = await asyncio.to_thread(resolve_dropped_video_paths_with_status, body.paths)
        return {"paths": paths_list, "truncated": truncated, "limit": MAX_BATCH_VIDEO_PATHS}

    @app.post("/api/open-video")
    async def api_open_video(body: JobActionBody) -> dict[str, Any]:
        job, _, _, _ = rt().store.get_job(body.job_id)
        if job is None:
            raise HTTPException(404, "找不到对应任务")
        vpath = Path(job["video_path"])
        if str(job.get("job_kind") or "") == "srt" or vpath.suffix.lower() in SUBTITLE_EXTENSIONS:
            raise HTTPException(400, "纯字幕翻译任务没有关联的视频文件可播放")
        no_exported_srt = job.get("status") == "done" and job.get("subtitle_cue_count") == 0
        spath = None if no_exported_srt else Path(job["output_path"])
        try:
            await asyncio.to_thread(open_video_with_subtitle, vpath, spath)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"ok": True}

    @app.post("/api/open-folder")
    async def api_open_folder(body: JobActionBody) -> dict[str, Any]:
        job, _, _, _ = rt().store.get_job(body.job_id)
        if job is None:
            raise HTTPException(404, "找不到对应任务")
        no_exported_srt = job.get("status") == "done" and job.get("subtitle_cue_count") == 0
        spath = None if no_exported_srt else Path(job["output_path"])
        vpath = Path(job["video_path"])

        def _resolve_and_reveal() -> None:
            target = spath if (spath is not None and spath.exists()) else vpath
            reveal_in_folder(target)

        try:
            await asyncio.to_thread(_resolve_and_reveal)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True}

    # --- Online Self-Updater Routes ------------------------------------------

    @app.get("/api/update/status")
    async def api_update_status() -> dict[str, Any]:
        return rt().updater.status()

    # Upstream release packages would overwrite this fork; upstream changes are merged through Git instead.
    @app.post("/api/update/check")
    @app.post("/api/update/start")
    async def api_update_disabled() -> dict[str, Any]:
        raise AppError("UPDATE_DISABLED", "已停用在线升级，请通过 Git 同步上游版本。")

    @app.post("/api/update/cancel")
    async def api_update_cancel() -> dict[str, Any]:
        return rt().updater.cancel_download()

    @app.post("/api/update/auto-check")
    async def api_update_auto_check(body: AutoUpdateBody) -> dict[str, Any]:
        r = rt()
        try:
            await asyncio.to_thread(
                r.save_settings_guarded,
                {"JAV_SUB_DISABLE_UPDATE_CHECK": "0" if body.enabled else "1"},
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return r.updater.status()

    @app.post("/api/update/acknowledge-notes")
    async def api_update_acknowledge_notes() -> dict[str, Any]:
        return await asyncio.to_thread(rt().updater.acknowledge_whats_new)

    # --- Opt-in ASR Model Update Routes --------------------------------------

    @app.get("/api/model-update/status")
    async def api_model_update_status() -> dict[str, Any]:
        return await asyncio.to_thread(
            rt().model_updater.status,
            refresh=True,
            allow_compute_hash=True,
        )

    @app.post("/api/model-update/check")
    async def api_model_update_check() -> dict[str, Any]:
        return await asyncio.to_thread(rt().model_updater.check_hf_latest)

    @app.post("/api/model-update/start")
    async def api_model_update_start() -> dict[str, Any]:
        return rt().start_model_update()

    @app.post("/api/model-update/cancel")
    async def api_model_update_cancel() -> dict[str, Any]:
        return rt().model_updater.cancel_update()

    @app.post("/api/model-update/dismiss")
    async def api_model_update_dismiss() -> dict[str, Any]:
        return rt().model_updater.dismiss_current_update()

    # --- Storage Summary & Cleanup Routes ------------------------------------

    @app.get("/api/storage/summary")
    async def api_storage_summary() -> dict[str, Any]:
        return await asyncio.to_thread(rt().storage_summary)

    @app.post("/api/storage/clean")
    async def api_storage_clean(body: StorageCleanBody) -> dict[str, Any]:
        try:
            return rt().start_storage_cleanup(body.categories, body.model_item_ids)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/storage/open-models")
    async def api_storage_open_models() -> dict[str, Any]:
        models_dir = rt().paths.models_dir
        models_dir.mkdir(parents=True, exist_ok=True)
        try:
            await asyncio.to_thread(reveal_in_folder, models_dir)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True}

    # --- SSE Event Stream ----------------------------------------------------

    @app.get("/api/events")
    async def api_events(request: Request) -> StreamingResponse:
        r = rt()
        loop = asyncio.get_running_loop()
        queue, unsubscribe = r.event_bus.subscribe_async(loop)

        async def _stream():
            try:
                jobs, epoch, rev = await asyncio.to_thread(r.store.list_jobs)
                model_update_state = await asyncio.to_thread(r.model_updater.status, refresh=True)
                init_payload = {
                    "kind": "init",
                    "epoch": epoch,
                    "revision": rev,
                    "jobs": jobs,
                    "pausing": r.is_pausing(),
                    "gpu": r.gpu.status_snapshot(),
                    "update": r.updater.status(),
                    "model_update": model_update_state,
                    "storage": r.storage_status(),
                    "mux": r.mux_status(),
                }
                yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"

                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                unsubscribe()

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # --- Static Assets & SPA -------------------------------------------------

    assets_dir = ws.root / "src" / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", PageFiles(directory=str(assets_dir)), name="assets")

    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/", PageFiles(directory=str(static_dir), html=True), name="static")

    return app
