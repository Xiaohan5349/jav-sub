"""Proxy-aware HTTP clients, HuggingFace GGUF resolution, and managed llama.cpp runtime."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import httpx

from core.errors import AppError, FatalCudaError, JobCancelledError, format_exit_code
from core.events import AppEvent, EventBus
from core.gpu import (
    DEFAULT_MIN_PHYSICAL_VRAM_MB,
    GpuDeviceInfo,
    allow_all_vulkan_discrete_devices,
    probe_gpus,
    resolve_gpu_backend_preference,
    select_ggml_discrete_devices,
    supports_cuda13,
    vulkan_device_rank,
)
from core.paths import (
    WorkspacePaths,
    has_reparse_point_between,
    is_reparse_point,
    no_window_kwargs as _no_window_kwargs,
    read_app_version,
    replace_atomically,
    write_json_atomic,
)
from core.settings import ConfigSnapshot

logger = logging.getLogger(__name__)

USER_AGENT = f"jav-sub/{read_app_version()}"
PINNED_LLAMACPP_VERSION = "v1.1.1"
PINNED_LLAMACPP_ABI_TAG = "b12977"
REQUIRED_BASE_GGML_DLLS = ("ggml.dll", "ggml-base.dll", "llama.dll")
REQUIRED_CUDA_BACKEND_DLL = "ggml-cuda.dll"
REQUIRED_VULKAN_DLL = "ggml-vulkan.dll"
REQUIRED_GGML_DLLS = ("ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "llama.dll")
REQUIRED_CUDA_DLL = "cublas64_13.dll"
GGML_PROBE_JSON_PREFIX = "JAV_SUB_GGML_DEVICES_JSON:"
_LIST_DEVICE_RE = re.compile(
    r"^\s*((?:CUDA|Vulkan)\d+)\s*:\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB\s+free\)",
    re.IGNORECASE,
)
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
MODELSCOPE_BASE_URL = "https://modelscope.cn"
_MODELSCOPE_MIRROR_REPOS: dict[str, str] = {
    "tencent/hy-mt3-7b-gguf": "Tencent-Hunyuan/Hy-MT3-7B-GGUF",
}


@dataclass(frozen=True)
class PinnedRuntimeSpec:
    version: str
    tag: str
    archive_name: str
    archive_url: str
    archive_sha256: str
    cudart_name: str
    cudart_url: str
    cudart_sha256: str
    backend: str = "cuda"
    display_name: str = "CUDA"
    required_backend_dll: str = REQUIRED_CUDA_BACKEND_DLL
    size_hint: str = "~630 MB"
    server_args: tuple[str, ...] = ()


PINNED_CUDA13_RUNTIME = PinnedRuntimeSpec(
    version=PINNED_LLAMACPP_VERSION,
    tag=PINNED_LLAMACPP_ABI_TAG,
    archive_name="llama-b12977-bin-win-cuda-13.5-x64.zip",
    archive_url=(
        "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
        "llama-b12977-bin-win-cuda-13.5-x64.zip"
    ),
    archive_sha256="9498ee96fc0f1864422d0d9cc82edb0d5e604e3dc1b4dc80560d356a5d623a6e",
    cudart_name="cudart-llama-bin-win-cuda-13.5-x64.zip",
    cudart_url=(
        "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
        "cudart-llama-bin-win-cuda-13.5-x64.zip"
    ),
    cudart_sha256="c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    backend="cuda",
    display_name="CUDA",
    required_backend_dll=REQUIRED_CUDA_BACKEND_DLL,
    size_hint="~630 MB",
    server_args=(),
)

PINNED_VULKAN_RUNTIME = PinnedRuntimeSpec(
    version=PINNED_LLAMACPP_VERSION,
    tag=PINNED_LLAMACPP_ABI_TAG,
    archive_name="llama-b12977-bin-win-vulkan-x64.zip",
    archive_url=(
        "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
        "llama-b12977-bin-win-vulkan-x64.zip"
    ),
    archive_sha256="7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f",
    cudart_name="",
    cudart_url="",
    cudart_sha256="",
    backend="vulkan",
    display_name="Vulkan",
    required_backend_dll=REQUIRED_VULKAN_DLL,
    size_hint="~37 MB",
    server_args=("-fa", "on", "-sm", "none"),
)


def runtime_spec_for_backend(backend: str) -> PinnedRuntimeSpec:
    return PINNED_VULKAN_RUNTIME if str(backend or "").strip().lower() == "vulkan" else PINNED_CUDA13_RUNTIME


_RUNTIME_LOCK = threading.Condition(threading.Lock())
_RUNTIME_INSTALLING = False
_PREFETCH_LOCK = threading.Lock()
_PREFETCH_THREAD: threading.Thread | None = None


def is_rate_limit_response(resp: httpx.Response) -> bool:
    """Return True when an HTTP response indicates explicit rate limiting (429 or rate-limited 403)."""
    if resp.status_code == 429:
        return True
    if resp.status_code != 403:
        return False
    if str(resp.headers.get("x-ratelimit-remaining") or "").strip() == "0":
        return True
    if str(resp.headers.get("retry-after") or "").strip():
        return True
    try:
        return "rate limit" in resp.text[:1024].lower()
    except Exception:
        return False


def format_network_error(exc: Exception, *, action: str) -> tuple[str, str]:
    """Map low-level httpx/update errors to `(friendly_message, raw_detail)`."""
    raw = f"{type(exc).__name__}: {exc}".strip()
    if isinstance(exc, AppError):
        cause = exc.__cause__
        if isinstance(cause, httpx.HTTPError):
            return format_network_error(cause, action=action)
        return (f"{action}失败：{exc.user_message}", raw)
    if isinstance(exc, FatalCudaError):
        return (f"{action}失败：{exc}", raw)
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if is_rate_limit_response(exc.response):
            return (f"{action}失败：请求过于频繁，请稍后重试或切换网络代理", raw)
        if code == 403:
            return (f"{action}失败：远端拒绝访问（HTTP 403），请检查网络或代理设置", raw)
        if code == 404:
            return (f"{action}失败：未找到远端发布信息（HTTP 404）", raw)
        if code >= 500:
            return (f"{action}失败：远端服务暂时不可用（HTTP {code}），请稍后重试", raw)
        return (f"{action}失败：远端返回异常状态（HTTP {code}），请稍后重试", raw)
    if isinstance(exc, httpx.ProxyError):
        return (f"{action}失败：无法连接代理服务器，请检查网络代理设置", raw)
    if isinstance(exc, httpx.TimeoutException):
        return (f"{action}失败：连接超时，请检查网络或代理设置后重试", raw)
    if isinstance(exc, (httpx.ConnectError, httpx.NetworkError)):
        return (f"{action}失败：网络连接失败，请检查网络或代理设置后重试", raw)
    if isinstance(exc, ValueError):
        return (f"{action}失败：{exc}", raw)
    return (f"{action}失败：请稍后重试，可展开详细信息排查", raw)


def build_sync_http_client(
    snapshot: ConfigSnapshot,
    *,
    timeout_s: float = 60.0,
    follow_redirects: bool = True,
    proxy_override: str | None = None,
) -> httpx.Client:
    proxy = (proxy_override if proxy_override is not None else snapshot.proxy_url) or None
    return httpx.Client(
        proxy=proxy,
        timeout=httpx.Timeout(timeout_s, connect=min(20.0, timeout_s)),
        follow_redirects=follow_redirects,
        headers={"User-Agent": USER_AGENT},
        trust_env=False,
    )


def build_async_http_client(
    snapshot: ConfigSnapshot,
    *,
    timeout_s: float = 180.0,
    extra_headers: dict[str, str] | None = None,
    use_proxy: bool = True,
) -> httpx.AsyncClient:
    proxy = (snapshot.proxy_url or None) if use_proxy else None
    headers = dict(extra_headers or {})
    return httpx.AsyncClient(
        proxy=proxy,
        timeout=httpx.Timeout(timeout_s, connect=min(30.0, timeout_s)),
        follow_redirects=True,
        headers=headers,
        trust_env=False,
    )


def repo_dir_slug(repo_id: str) -> str:
    return repo_id.strip().strip("/").replace("/", "-")


def _find_local_gguf(
    paths: WorkspacePaths,
    repo_id: str,
    filename: str,
    explicit_path: str = "",
) -> Path | None:
    if explicit_path.strip():
        candidate = Path(explicit_path.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = (paths.root / candidate).resolve()
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
        raise AppError("MODEL_FILE_MISSING", f"指定的本地模型文件不存在或为空：{candidate}")

    direct = paths.models_dir / repo_dir_slug(repo_id) / filename
    if direct.is_file() and direct.stat().st_size > 0:
        return direct.resolve()

    # Check HuggingFace Hub snapshot cache without triggering network calls.
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(
            repo_id=repo_id,
            filename=filename,
            cache_dir=str(paths.models_dir / "hub"),
        )
        if isinstance(cached, str):
            cpath = Path(cached)
            if cpath.is_file() and cpath.stat().st_size > 0:
                return cpath.resolve()
    except Exception:
        pass
    return None


# Exact official HuggingFace model repositories shipped by jav-sub across releases.
# Single source of truth shared between Hub cleanup and flat-dir cleanup.
OFFICIAL_RETIRED_HF_REPOS: frozenset[str] = frozenset(
    {
        "jaykwok/qwen3-asr-1.7b-ja-anime-galgame-hf",
        "jaykwok/qwen3-asr-0.6b-ja-anime-galgame-hf",
        "tencent/hy-mt1.5-7b-gguf",
        "tencent/hy-mt1.5-1.8b-gguf",
        "tencent/hy-mt2-7b-gguf",
    }
)
OFFICIAL_ACTIVE_HF_REPOS: frozenset[str] = frozenset(
    {
        "jaykwok/moss-transcribe-diarize-ja-nsfw-gguf",
        "tencent/hy-mt3-7b-gguf",
    }
)
OFFICIAL_MANAGED_HF_REPOS: frozenset[str] = OFFICIAL_RETIRED_HF_REPOS | OFFICIAL_ACTIVE_HF_REPOS


def is_known_managed_hf_repo(repo_id: str) -> bool:
    cleaned = str(repo_id or "").strip().strip("/").lower()
    return cleaned in OFFICIAL_MANAGED_HF_REPOS


def find_local_gguf_safe(
    paths: WorkspacePaths,
    repo_id: str,
    filename: str,
    explicit_path: str = "",
) -> tuple[Path | None, bool]:
    """Read-only lookup for a configured local GGUF; returns `(path, ok)` where `ok=False` on broken explicit path."""
    try:
        found = _find_local_gguf(paths, repo_id, filename, explicit_path)
        return (found, True)
    except AppError:
        return (None, False)
    except OSError:
        return (None, False)


def _format_hf_repo_label(repo_id: str, commit_hash: str) -> str:
    low = repo_id.lower()
    short_rev = commit_hash[:7] if commit_hash else ""
    if "qwen3-asr" in low:
        base = f"Qwen3-ASR 旧版模型 ({repo_id.split('/')[-1]})"
    elif "moss-transcribe-diarize" in low:
        base = "MOSS 语音模型历史缓存 (Hub)"
    elif "hy-mt1.5" in low or "hy-mt2" in low:
        base = f"Hy-MT 旧版翻译模型 ({repo_id.split('/')[-1]})"
    elif "hy-mt3" in low:
        base = "Hy-MT3 历史版本缓存 (Hub)"
    else:
        base = f"旧版模型缓存 ({repo_id})"
    return f"{base} [{short_rev}]" if short_rev else base


@dataclass(frozen=True)
class HubObsoleteRevision:
    item_id: str
    repo_id: str
    commit_hash: str
    repo_path: Path
    label: str
    size_bytes: int
    file_count: int
    filename: str = ""
    file_path: Path | None = None
    blob_path: Path | None = None


def _normalize_protected_set(paths_set: set[Path]) -> set[str]:
    out: set[str] = set()
    for p in paths_set:
        try:
            out.add(str(p).lower())
            out.add(str(p.resolve()).lower())
        except OSError:
            out.add(str(p).lower())
    return out


def _scan_dir_lstat_bytes_files(root: Path) -> tuple[int, int]:
    if not root.exists() or is_reparse_point(root):
        return (0, 0)
    total_b = 0
    total_c = 0
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    ep = Path(entry.path)
                    if is_reparse_point(ep):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(ep)
                        elif entry.is_file(follow_symlinks=False):
                            total_b += int(entry.stat(follow_symlinks=False).st_size)
                            total_c += 1
                    except OSError:
                        continue
        except OSError:
            continue
    return (total_b, total_c)


_STANDARD_HF_REPO_TOP_ENTRIES = frozenset({"blobs", "refs", "snapshots", ".no_exist"})
_HF_ALLOWED_SNAPSHOT_EXTS = frozenset(
    {
        ".gguf",
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".onnx",
        ".msgpack",
        ".h5",
        ".pb",
        ".json",
        ".jsonl",
        ".txt",
        ".md",
        ".model",
        ".tiktoken",
        ".spm",
        ".vocab",
        ".yaml",
        ".yml",
        ".jinja",
        ".py",
        ".gitattributes",
        ".gitignore",
        ".lock",
        ".metadata",
        ".incomplete",
    }
)
_HF_ALLOWED_SNAPSHOT_NAMES = frozenset({"license", "notice", "readme", ".gitattributes", ".gitignore"})
_SHARDED_GGUF_RE = re.compile(r"^(.+)-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)


def _is_allowed_hf_snapshot_file(path: Path) -> bool:
    name_l = path.name.lower()
    if name_l in _HF_ALLOWED_SNAPSHOT_NAMES:
        return True
    return path.suffix.lower() in _HF_ALLOWED_SNAPSHOT_EXTS


def _hf_snapshot_has_only_model_files(snapshot_dir: Path) -> bool:
    """Verify every file inside a snapshot directory is a standard HF model/metadata file (no user `.srt`, media, etc.)."""
    if not snapshot_dir.is_dir() or is_reparse_point(snapshot_dir):
        return False
    stack = [snapshot_dir]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    ep = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        if is_reparse_point(ep):
                            return False
                        stack.append(ep)
                    elif entry.is_file(follow_symlinks=False) or ep.is_symlink():
                        if not _is_allowed_hf_snapshot_file(ep):
                            return False
                    else:
                        return False
        except OSError:
            return False
    return True


_BLOB_ALLOWED_EXTS = frozenset({"", ".incomplete", ".lock", ".metadata"})


def _hf_aux_dir_is_clean(aux_dir: Path, *, kind: str) -> bool:
    """Reject stranger files (e.g. `.srt` or non-empty user files) placed under `blobs/`, `refs/`, or `.no_exist/`."""
    stack = [aux_dir]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    ep = Path(entry.path)
                    if is_reparse_point(ep):
                        return False
                    if entry.is_dir(follow_symlinks=False):
                        if kind == "blobs":
                            return False
                        stack.append(ep)
                    elif entry.is_file(follow_symlinks=False):
                        if kind == "blobs" and ep.suffix.lower() not in _BLOB_ALLOWED_EXTS:
                            return False
                        if kind == "refs" and ep.suffix != "":
                            return False
                        if kind == ".no_exist":
                            try:
                                if entry.stat(follow_symlinks=False).st_size > 0:
                                    return False
                            except OSError:
                                return False
                            if not _is_allowed_hf_snapshot_file(ep):
                                return False
                    else:
                        return False
        except OSError:
            return False
    return True


def _hf_repo_has_only_standard_entries(repo_root: Path) -> bool:
    """Ensure no unknown user files/folders sit inside an HF cache repo root before deleting the whole repo."""
    if not repo_root.is_dir() or is_reparse_point(repo_root):
        return False
    try:
        with os.scandir(repo_root) as it:
            for entry in it:
                if entry.name not in _STANDARD_HF_REPO_TOP_ENTRIES:
                    return False
                ep = Path(entry.path)
                if is_reparse_point(ep):
                    return False
                if entry.name in ("blobs", "refs", ".no_exist"):
                    if not entry.is_dir(follow_symlinks=False) or not _hf_aux_dir_is_clean(ep, kind=entry.name):
                        return False
    except OSError:
        return False
    return True


def _strategy_paths_are_safe(
    strategy: object,
    *,
    hub_root: Path,
    repo_root: Path,
    protected_norm: set[str],
) -> bool:
    repos_to_delete = list(getattr(strategy, "repos", ()))
    for rpath in repos_to_delete:
        rp = Path(rpath)
        if not _hf_repo_has_only_standard_entries(rp):
            return False
        snaps_dir = rp / "snapshots"
        if snaps_dir.is_dir():
            try:
                for entry in os.scandir(snaps_dir):
                    ep = Path(entry.path)
                    if not entry.is_dir(follow_symlinks=False) or not _hf_snapshot_has_only_model_files(ep):
                        return False
            except OSError:
                return False
    for spath in getattr(strategy, "snapshots", ()):
        sp = Path(spath)
        if sp.is_dir() and not _hf_snapshot_has_only_model_files(sp):
            return False
    candidates: list[Path] = []
    for attr in ("repos", "snapshots", "blobs", "refs"):
        candidates.extend(list(getattr(strategy, attr, ())))
    if not candidates:
        return False
    for target in candidates:
        tpath = Path(target)
        # Never follow/delete a directory junction escaping outside repo_root/hub_root.
        if tpath.is_dir() and is_reparse_point(tpath):
            return False
        try:
            resolved = tpath.resolve() if not tpath.is_symlink() else tpath.parent.resolve() / tpath.name
            if not resolved.is_relative_to(hub_root) or not resolved.is_relative_to(repo_root):
                return False
        except OSError:
            return False
        low = str(tpath).lower()
        low_res = str(resolved).lower()
        if low in protected_norm or low_res in protected_norm:
            return False
        # Guard against deleting a repo/snapshot dir that contains a protected file.
        if tpath.is_dir():
            prefix = low_res.rstrip("\\/") + os.sep
            if any(p.startswith(prefix) for p in protected_norm):
                return False
    return True


def scan_hub_obsolete_revisions(
    hub_dir: Path,
    *,
    workspace_root: Path,
    protected_files: set[Path],
    protected_repo_ids: set[str],
) -> tuple[list[HubObsoleteRevision], bool]:
    """Identify unconfigured HF Hub revisions and unused GGUF files inside `models/hub/` based on active config."""
    if not hub_dir.is_dir() or has_reparse_point_between(hub_dir, workspace_root=workspace_root):
        return ([], True)
    hub_root = hub_dir.resolve()
    protected_norm = _normalize_protected_set(protected_files)
    protected_repos_low = {str(r).strip().lower() for r in protected_repo_ids if str(r).strip()}

    try:
        from huggingface_hub import scan_cache_dir
        from huggingface_hub.errors import CacheNotFound

        try:
            info = scan_cache_dir(cache_dir=str(hub_root))
        except CacheNotFound:
            return ([], True)
    except Exception as exc:
        logger.warning("扫描 HuggingFace 模型缓存失败，已跳过 Hub 旧模型识别：%s", exc)
        return ([], False)

    items: list[HubObsoleteRevision] = []
    for repo in sorted(info.repos, key=lambda r: r.repo_id.lower()):
        if repo.repo_type != "model":
            continue
        repo_path = Path(repo.repo_path)
        if is_reparse_point(repo_path):
            continue
        try:
            repo_root = repo_path.resolve()
            if not repo_root.is_relative_to(hub_root):
                continue
        except OSError:
            continue
        if not _hf_repo_has_only_standard_entries(repo_root):
            continue

        revisions = sorted(repo.revisions, key=lambda r: r.commit_hash)
        rev_has_protected: dict[str, bool] = {}
        blob_ref_counts: dict[str, int] = {}
        for rev in revisions:
            hit = False
            snap_low = str(Path(rev.snapshot_path)).lower()
            if snap_low in protected_norm:
                hit = True
            for f in rev.files:
                blob_low = str(Path(f.blob_path)).lower()
                blob_ref_counts[blob_low] = blob_ref_counts.get(blob_low, 0) + 1
                if not hit:
                    for fp in (Path(f.file_path), Path(f.blob_path)):
                        if str(fp).lower() in protected_norm:
                            hit = True
                            break
                        try:
                            if str(fp.resolve()).lower() in protected_norm:
                                hit = True
                                break
                        except OSError:
                            pass
            rev_has_protected[rev.commit_hash] = hit

        is_protected_repo = repo.repo_id.lower() in protected_repos_low
        any_file_protected = any(rev_has_protected.values())

        for rev in revisions:
            if rev_has_protected.get(rev.commit_hash):
                # Inside an active revision, list other unconfigured `.gguf` weights (e.g. old quant) for opt-in cleanup,
                # while keeping sibling shards of any protected sharded GGUF (`*-00001-of-00002.gguf`) intact.
                snap_root = Path(rev.snapshot_path)
                protected_shard_groups: set[tuple[str, str]] = set()
                for f in rev.files:
                    m_shard = _SHARDED_GGUF_RE.match(str(f.file_name))
                    if m_shard is None:
                        continue
                    fp_c = Path(f.file_path)
                    bp_c = Path(f.blob_path)
                    hit_prot = False
                    for cand in (fp_c, bp_c):
                        if str(cand).lower() in protected_norm:
                            hit_prot = True
                            break
                        try:
                            if str(cand.resolve()).lower() in protected_norm:
                                hit_prot = True
                                break
                        except OSError:
                            hit_prot = True
                            break
                    if hit_prot:
                        protected_shard_groups.add((fp_c.parent.as_posix().lower(), m_shard.group(1).lower()))

                for f in sorted(rev.files, key=lambda item: item.file_name.lower()):
                    if not str(f.file_name).lower().endswith(".gguf"):
                        continue
                    fp = Path(f.file_path)
                    bp = Path(f.blob_path)
                    if is_reparse_point(fp) and fp.is_dir():
                        continue
                    m_shard = _SHARDED_GGUF_RE.match(str(f.file_name))
                    if (
                        m_shard is not None
                        and (fp.parent.as_posix().lower(), m_shard.group(1).lower()) in protected_shard_groups
                    ):
                        continue
                    is_prot = False
                    for cand in (fp, bp):
                        if str(cand).lower() in protected_norm:
                            is_prot = True
                            break
                        try:
                            if str(cand.resolve()).lower() in protected_norm:
                                is_prot = True
                                break
                        except OSError:
                            is_prot = True
                            break
                    if is_prot:
                        continue
                    try:
                        fp_res = fp.resolve() if not fp.is_symlink() else fp.parent.resolve() / fp.name
                        bp_res = bp.resolve()
                        if not fp_res.is_relative_to(repo_root) or not bp_res.is_relative_to(repo_root):
                            continue
                        rel_name = fp.relative_to(snap_root).as_posix()
                    except (OSError, ValueError):
                        continue
                    if not rel_name or ".." in rel_name or "\\" in rel_name:
                        continue
                    blob_low = str(bp).lower()
                    if blob_ref_counts.get(blob_low, 0) > 1:
                        continue
                    try:
                        sz = int(os.lstat(bp if bp.exists() else fp).st_size)
                    except OSError:
                        sz = int(getattr(f, "size_on_disk", 0) or 0)
                    if sz <= 0:
                        continue
                    items.append(
                        HubObsoleteRevision(
                            item_id=f"hub-file:{repo.repo_id}:{rev.commit_hash}:{rel_name}",
                            repo_id=repo.repo_id,
                            commit_hash=rev.commit_hash,
                            repo_path=repo_root,
                            label=f"未使用的权重文件 ({repo.repo_id} / {rel_name})",
                            size_bytes=sz,
                            file_count=1,
                            filename=rel_name,
                            file_path=fp,
                            blob_path=bp,
                        )
                    )
                continue
            # Fail-closed for configured active repos when no specific file was resolved to a revision.
            if is_protected_repo and not any_file_protected:
                continue
            try:
                strategy = info.delete_revisions(rev.commit_hash)
            except Exception:
                continue
            if not _strategy_paths_are_safe(
                strategy,
                hub_root=hub_root,
                repo_root=repo_root,
                protected_norm=protected_norm,
            ):
                continue
            freed = int(getattr(strategy, "expected_freed_size", 0) or 0)
            fcount = len(rev.files)
            if freed <= 0 and fcount <= 0:
                continue
            items.append(
                HubObsoleteRevision(
                    item_id=f"hub:{repo.repo_id}:{rev.commit_hash}",
                    repo_id=repo.repo_id,
                    commit_hash=rev.commit_hash,
                    repo_path=repo_root,
                    label=_format_hf_repo_label(repo.repo_id, rev.commit_hash),
                    size_bytes=freed,
                    file_count=fcount,
                )
            )
    return (items, True)


def delete_hub_obsolete_files(
    hub_dir: Path,
    *,
    workspace_root: Path,
    target_item_ids: list[str],
    protected_files: set[Path],
    protected_repo_ids: set[str],
) -> tuple[int, int, int]:
    """Re-verify and remove unused individual GGUF files inside active HF Hub revisions."""
    if not target_item_ids or not hub_dir.is_dir() or has_reparse_point_between(hub_dir, workspace_root=workspace_root):
        return (0, 0, len(target_item_ids))
    valid_items, ok = scan_hub_obsolete_revisions(
        hub_dir,
        workspace_root=workspace_root,
        protected_files=protected_files,
        protected_repo_ids=protected_repo_ids,
    )
    if not ok:
        return (0, 0, len(target_item_ids))
    valid_by_id = {it.item_id: it for it in valid_items if it.filename}
    freed_total = 0
    deleted_files = 0
    skipped = 0

    for item_id in target_item_ids:
        hit = valid_by_id.get(item_id)
        if hit is None or hit.file_path is None:
            skipped += 1
            continue
        fp = hit.file_path
        bp = hit.blob_path
        before_b, before_c = _scan_dir_lstat_bytes_files(hit.repo_path)
        removed_any = False
        try:
            if fp.exists() or fp.is_symlink():
                fp.unlink()
                removed_any = True
            if bp is not None and bp != fp and bp.exists():
                bp.unlink()
                removed_any = True
        except OSError as exc:
            logger.warning("删除未使用的 HF 权重文件失败 (%s): %s", item_id, exc)
            skipped += 1
            continue
        after_b, after_c = _scan_dir_lstat_bytes_files(hit.repo_path)
        if removed_any:
            freed_total += max(0, before_b - after_b)
            deleted_files += max(1, before_c - after_c)
        else:
            skipped += 1

    return (freed_total, deleted_files, skipped)


def delete_hub_obsolete_revisions(
    hub_dir: Path,
    *,
    workspace_root: Path,
    targets: list[tuple[str, str]],
    protected_files: set[Path],
    protected_repo_ids: set[str],
) -> tuple[int, int, int]:
    """Re-verify and delete selected obsolete HF Hub revisions, measuring actual bytes/files removed."""
    if not targets or not hub_dir.is_dir() or has_reparse_point_between(hub_dir, workspace_root=workspace_root):
        return (0, 0, len(targets))
    hub_root = hub_dir.resolve()
    protected_norm = _normalize_protected_set(protected_files)
    valid_items, ok = scan_hub_obsolete_revisions(
        hub_dir,
        workspace_root=workspace_root,
        protected_files=protected_files,
        protected_repo_ids=protected_repo_ids,
    )
    if not ok:
        return (0, 0, len(targets))
    valid_by_key = {(item.repo_id.lower(), item.commit_hash): item for item in valid_items if not item.filename}

    try:
        from huggingface_hub import scan_cache_dir
    except Exception:
        return (0, 0, len(targets))

    freed_total = 0
    deleted_files = 0
    skipped = 0

    selected_by_repo: dict[str, list[HubObsoleteRevision]] = {}
    for repo_id, commit_hash in targets:
        hit = valid_by_key.get((repo_id.lower(), commit_hash))
        if hit is None:
            skipped += 1
            continue
        selected_by_repo.setdefault(hit.repo_id, []).append(hit)

    for _repo_id, rev_items in selected_by_repo.items():
        try:
            info = scan_cache_dir(cache_dir=str(hub_root))
            hashes = [item.commit_hash for item in rev_items]
            strategy = info.delete_revisions(*hashes)
            repo_root = rev_items[0].repo_path
            if not _strategy_paths_are_safe(
                strategy,
                hub_root=hub_root,
                repo_root=repo_root,
                protected_norm=protected_norm,
            ):
                skipped += len(rev_items)
                continue
            before_b, before_c = _scan_dir_lstat_bytes_files(repo_root)
            strategy.execute()
            after_b, after_c = _scan_dir_lstat_bytes_files(repo_root)
            actual_b = max(0, before_b - after_b)
            actual_c = max(0, before_c - after_c)
            if actual_b == 0 and actual_c == 0 and int(getattr(strategy, "expected_freed_size", 0) or 0) > 0:
                skipped += len(rev_items)
            else:
                freed_total += actual_b
                deleted_files += actual_c
        except Exception as exc:
            logger.warning("删除 HF Hub 旧模型缓存失败 (%s): %s", _repo_id, exc)
            skipped += len(rev_items)

    return (freed_total, deleted_files, skipped)


def check_gguf_ready(
    paths: WorkspacePaths,
    repo_id: str,
    filenames: tuple[str, ...],
    explicit_paths: tuple[str, ...] = (),
) -> tuple[bool, list[Path]]:
    found: list[Path] = []
    for idx, fname in enumerate(filenames):
        exp = explicit_paths[idx] if idx < len(explicit_paths) else ""
        try:
            loc = _find_local_gguf(paths, repo_id, fname, exp)
        except AppError:
            return (False, [])
        if loc is None:
            return (False, [])
        found.append(loc)
    return (True, found)


def _format_bytes_iec(num_bytes: int) -> str:
    b = max(0, int(num_bytes))
    if b >= 1024**3:
        return f"{b / (1024**3):.2f} GiB"
    if b >= 1024**2:
        mib = b / (1024**2)
        return f"{mib:.0f} MiB" if mib >= 10.0 else f"{mib:.1f} MiB"
    return f"{max(1, b // 1024)} KiB" if b > 0 else "0 KiB"


def _format_rate_iec(bytes_per_sec: float) -> str:
    bps = max(0.0, float(bytes_per_sec))
    if bps >= 1024**3:
        return f"{bps / (1024**3):.2f} GiB/s"
    if bps >= 1024**2:
        return f"{bps / (1024**2):.1f} MiB/s"
    return f"{bps / 1024:.0f} KiB/s"


class DownloadProgressLogger:
    """Throttled progress logger supporting HTTP streams, Xet dual-progress, retries, and resume."""

    def __init__(
        self,
        label: str,
        on_status: Callable[[str], None] | None,
        *,
        total_bytes: int = 0,
        percent_step: float = 5.0,
        max_interval_s: float = 30.0,
        min_interval_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.label = label
        self._on_status = on_status
        self.total_bytes = max(0, int(total_bytes or 0))
        self.percent_step = max(0.5, float(percent_step))
        self.max_interval_s = max(1.0, float(max_interval_s))
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._clock = clock
        self._started = False
        self._initial_bytes = 0
        self._has_explicit_transfer = False
        self._start_t = 0.0
        self._last_emit_t = 0.0
        self._last_emitted_pct = 0.0
        self._last_emitted_done = 0
        self._last_emitted_transfer = 0
        self._high_done = 0
        self._high_transfer = 0
        self._last_speed_t = 0.0
        self._last_speed_transfer = 0
        self._verifying_emitted = False

    @property
    def started(self) -> bool:
        return self._started

    def _emit(self, msg: str) -> None:
        if self._on_status is not None and msg:
            self._on_status(msg)

    def emit_start(self, total_bytes: int | None = None, *, initial_bytes: int = 0) -> None:
        if total_bytes is not None and int(total_bytes) > 0:
            self.total_bytes = max(self.total_bytes, int(total_bytes))
        if self._started:
            return
        self._started = True
        now = self._clock()
        init = max(0, int(initial_bytes or 0))
        self._initial_bytes = init
        self._start_t = now
        self._last_emit_t = now
        self._last_speed_t = now
        self._high_done = init
        self._high_transfer = init
        self._last_emitted_done = init
        self._last_emitted_transfer = init
        self._last_speed_transfer = init
        if self.total_bytes > 0:
            self._last_emitted_pct = min(100.0, init * 100.0 / self.total_bytes)
            if init > 0:
                self._emit(
                    f"正在续传{self.label}（{_format_bytes_iec(init)} / {_format_bytes_iec(self.total_bytes)}）..."
                )
            else:
                self._emit(f"正在下载{self.label}（{_format_bytes_iec(self.total_bytes)}）...")
        elif init > 0:
            self._emit(f"正在续传{self.label}（已下载 {_format_bytes_iec(init)}）...")
        else:
            self._emit(f"正在下载{self.label}...")

    def on_attempt_start(self, total_bytes: int, initial_bytes: int = 0) -> None:
        if not self._started:
            self.emit_start(total_bytes, initial_bytes=initial_bytes)
            return
        if total_bytes > 0:
            self.total_bytes = max(self.total_bytes, int(total_bytes))
        init = max(0, int(initial_bytes or 0))
        now = self._clock()
        self._high_done = init
        self._high_transfer = init
        self._last_emitted_done = init
        self._last_emitted_transfer = init
        self._last_speed_transfer = init
        self._last_speed_t = now
        self._last_emit_t = now
        if self.total_bytes > 0:
            self._last_emitted_pct = min(100.0, init * 100.0 / self.total_bytes)

    def update(
        self,
        *,
        done_bytes: int,
        total_bytes: int | None = None,
        transfer_bytes: int | None = None,
    ) -> None:
        if self._on_status is None:
            return
        if total_bytes is not None and int(total_bytes) > 0:
            self.total_bytes = max(self.total_bytes, int(total_bytes))
        if not self._started:
            self.emit_start(self.total_bytes)

        now = self._clock()
        done = max(0, int(done_bytes))
        if transfer_bytes is not None:
            xfer = max(0, int(transfer_bytes))
            if not self._has_explicit_transfer:
                self._has_explicit_transfer = True
                self._high_transfer = max(self._initial_bytes, xfer)
                self._last_emitted_transfer = self._initial_bytes
                self._last_speed_transfer = self._initial_bytes
        else:
            xfer = self._high_transfer if self._has_explicit_transfer else done

        if done < self._high_done or xfer < self._high_transfer:
            self._high_done = done
            self._high_transfer = xfer
            self._last_speed_t = now
            self._last_speed_transfer = xfer
            return

        self._high_done = done
        self._high_transfer = xfer

        if done <= self._last_emitted_done and xfer <= self._last_emitted_transfer:
            return

        dt_emit = now - self._last_emit_t
        if dt_emit < self.min_interval_s:
            return

        if self.total_bytes > 0:
            pct = min(100.0, done * 100.0 / self.total_bytes)
            if pct >= 100.0:
                return
            should_emit = (pct - self._last_emitted_pct >= self.percent_step) or (
                dt_emit >= self.max_interval_s
            )
        else:
            pct = 0.0
            should_emit = (dt_emit >= self.max_interval_s) or (
                done - self._last_emitted_done >= 50 * 1024 * 1024
            )
        if not should_emit:
            return

        dt_speed = now - self._last_speed_t
        delta_xfer = max(0, xfer - self._last_speed_transfer)
        rate = (delta_xfer / dt_speed) if (dt_speed > 0.0 and delta_xfer > 0) else 0.0
        speed_suffix = f"  {_format_rate_iec(rate)}" if rate > 0.0 else ""

        if self.total_bytes > 0:
            display_pct = min(99, int(pct))
            if done == 0 and xfer > 0:
                msg = (
                    f"{self.label}  已接收 {_format_bytes_iec(xfer)} / "
                    f"{_format_bytes_iec(self.total_bytes)}{speed_suffix}"
                )
            else:
                msg = (
                    f"{self.label}  {display_pct}%  {_format_bytes_iec(done)} / "
                    f"{_format_bytes_iec(self.total_bytes)}{speed_suffix}"
                )
            self._last_emitted_pct = pct
        else:
            msg = f"{self.label}  已下载 {_format_bytes_iec(done)}{speed_suffix}"

        self._last_emit_t = now
        self._last_emitted_done = done
        self._last_emitted_transfer = xfer
        if xfer > self._last_speed_transfer:
            self._last_speed_t = now
            self._last_speed_transfer = xfer
        self._emit(msg)

    def emit_retry(self, attempt: int | None = None, total_attempts: int | None = None) -> None:
        now = self._clock()
        self._high_done = 0
        self._high_transfer = 0
        self._last_emitted_done = 0
        self._last_emitted_transfer = 0
        self._last_emitted_pct = 0.0
        self._last_speed_t = now
        self._last_speed_transfer = 0
        self._last_emit_t = now
        if attempt is not None and total_attempts is not None:
            self._emit(f"{self.label}下载中断，正在重试（第 {attempt}/{total_attempts} 次）...")
        else:
            self._emit(f"{self.label}下载中断，正在重试...")

    def emit_verifying(self) -> None:
        if self._verifying_emitted:
            return
        self._verifying_emitted = True
        self._emit(f"正在校验{self.label}...")

    def emit_done(self, *, verified: bool = False) -> None:
        if verified:
            self._emit(f"{self.label}下载完成，校验通过")
        else:
            self._emit(f"{self.label}下载完成")


def _make_hf_progress_tqdm_class(progress_logger: DownloadProgressLogger) -> type:
    """Build a lightweight HF Hub `tqdm_class` compatible with both HTTP and Xet dual-progress."""

    class _HfDownloadProgressBar:
        def __init__(
            self,
            *args: Any,
            total: int | None = None,
            initial: int = 0,
            **kwargs: Any,
        ) -> None:
            self.total = int(total or 0)
            self.n = max(0, int(initial or 0))
            self._transfer_n = self.n
            self._rewind_reported = False
            progress_logger.emit_start(self.total, initial_bytes=self.n)

        def update(self, n: int | float = 1) -> None:
            delta = int(n or 0)
            if delta < 0:
                self.n = max(0, self.n + delta)
                if not self._rewind_reported:
                    self._rewind_reported = True
                    progress_logger.emit_retry()
                return
            self._rewind_reported = False
            self.n += delta
            progress_logger.update(
                done_bytes=self.n,
                total_bytes=self.total,
                transfer_bytes=self._transfer_n,
            )

        def update_transfer(self, n: int | float = 1) -> None:
            delta = int(n or 0)
            if delta < 0:
                self._transfer_n = max(0, self._transfer_n + delta)
                if not self._rewind_reported:
                    self._rewind_reported = True
                    progress_logger.emit_retry()
                return
            self._rewind_reported = False
            self._transfer_n += delta
            progress_logger.update(
                done_bytes=self.n,
                total_bytes=self.total,
                transfer_bytes=self._transfer_n,
            )

        def set_postfix_str(self, s: str = "", refresh: bool = True) -> None:
            return None

        def set_transfer_postfix_str(self, s: str = "", refresh: bool = True) -> None:
            return None

        def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
            return None

        def refresh(self) -> None:
            return None

        def close(self) -> None:
            return None

        def __enter__(self) -> "_HfDownloadProgressBar":
            return self

        def __exit__(self, *_args: Any) -> None:
            self.close()

    return _HfDownloadProgressBar


def _resolve_modelscope_file_meta(
    snapshot: ConfigSnapshot,
    ms_repo: str,
    filename: str,
) -> tuple[str, str, int]:
    """Fetch pinned revision, SHA-256, and byte size for one file from ModelScope public API."""
    api_url = f"{MODELSCOPE_BASE_URL}/api/v1/models/{ms_repo}/repo/files?Revision=master"
    with build_sync_http_client(snapshot, timeout_s=20.0) as client:
        resp = client.get(api_url)
        resp.raise_for_status()
        payload = resp.json()
    data = payload.get("Data") if isinstance(payload, dict) else None
    files = data.get("Files") if isinstance(data, dict) else None
    if not isinstance(files, list):
        raise ValueError("魔搭社区未返回有效文件列表")
    for entry in files:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("Name") or "") == filename or str(entry.get("Path") or "") == filename:
            rev = str(entry.get("Revision") or "").strip()
            sha = str(entry.get("Sha256") or "").strip().lower()
            try:
                size = int(entry.get("Size") or 0)
            except (TypeError, ValueError):
                size = 0
            if not _HEX40_RE.fullmatch(rev) or not _HEX64_RE.fullmatch(sha) or size <= 0:
                raise ValueError(
                    f"魔搭文件 {filename} 元数据不完整（revision={rev!r}, size={size}, has_sha256={bool(sha)}）"
                )
            return (rev, sha, size)
    raise FileNotFoundError(f"魔搭仓库 {ms_repo} 未包含文件 {filename}")


def _download_gguf_from_modelscope(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    repo_id: str,
    ms_repo: str,
    filename: str,
    *,
    label: str,
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
) -> Path:
    revision, expected_sha, expected_bytes = _resolve_modelscope_file_meta(snapshot, ms_repo, filename)
    url = (
        f"{MODELSCOPE_BASE_URL}/models/{ms_repo}/resolve/"
        f"{quote(revision, safe='')}/{quote(filename, safe='/')}"
    )
    dest = paths.models_dir / repo_dir_slug(repo_id) / filename
    ms_label = f"{label}（魔搭镜像）"
    prog = DownloadProgressLogger(ms_label, on_status)

    stream_download_verified(
        url,
        dest,
        client_factory=lambda: build_sync_http_client(snapshot, timeout_s=180.0, follow_redirects=True),
        expected_sha256=expected_sha,
        expected_bytes=expected_bytes,
        attempts=3,
        cancel_event=cancel_event,
        cancel_message="模型下载已取消",
        on_start=prog.on_attempt_start,
        on_progress=lambda done, total: prog.update(done_bytes=done, total_bytes=total),
        on_verifying=prog.emit_verifying,
        on_retry=prog.emit_retry,
        on_mismatch=lambda exp, act: AppError(
            "MODEL_HASH_MISMATCH",
            f"模型文件 {filename} SHA-256 校验失败（期望 {exp[:12]}，实际 {act[:12]}）。",
        ),
        on_incomplete=lambda got, exp: AppError(
            "MODEL_DOWNLOAD_INCOMPLETE",
            f"模型文件 {filename} 下载大小异常（{got} / {exp} 字节）。",
        ),
        retry_non_app_only=True,
    )
    prog.emit_done(verified=bool(expected_sha))
    return dest.resolve()


def resolve_gguf_files(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    repo_id: str,
    filenames: tuple[str, ...],
    explicit_paths: tuple[str, ...] = (),
    *,
    file_labels: tuple[str, ...] = (),
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
) -> list[Path]:
    ready, existing = check_gguf_ready(paths, repo_id, filenames, explicit_paths)
    if ready:
        return existing

    from huggingface_hub import hf_hub_download

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    hub_cache = paths.models_dir / "hub"
    hub_cache.mkdir(parents=True, exist_ok=True)
    ms_repo = _MODELSCOPE_MIRROR_REPOS.get(repo_id.strip().lower(), "")

    resolved: list[Path] = []
    for idx, fname in enumerate(filenames):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已取消")
        exp = explicit_paths[idx] if idx < len(explicit_paths) else ""
        loc = _find_local_gguf(paths, repo_id, fname, exp)
        if loc is not None:
            resolved.append(loc)
            continue
        label = (
            file_labels[idx]
            if idx < len(file_labels) and file_labels[idx].strip()
            else f"模型文件 {fname}"
        )
        if snapshot.cn_mirror_enabled and ms_repo and not exp.strip():
            try:
                ms_path = _download_gguf_from_modelscope(
                    paths,
                    snapshot,
                    repo_id,
                    ms_repo,
                    fname,
                    label=label,
                    cancel_event=cancel_event,
                    on_status=on_status,
                )
                resolved.append(ms_path)
                continue
            except JobCancelledError:
                raise
            except Exception as exc:
                logger.warning("ModelScope download failed for %s/%s, falling back to HF: %s", ms_repo, fname, exc)
                if on_status is not None:
                    on_status(f"{label}魔搭镜像下载失败，自动回退 Hugging Face...")
        prog = DownloadProgressLogger(label, on_status)
        tqdm_cls = _make_hf_progress_tqdm_class(prog) if on_status is not None else None
        dl_kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "filename": fname,
            "cache_dir": str(hub_cache),
            "endpoint": snapshot.hf_endpoint,
        }
        if snapshot.cn_mirror_enabled and not snapshot.raw("HF_ENDPOINT", "").strip():
            # Never forward user HF auth tokens to the built-in public third-party mirror.
            dl_kwargs["token"] = False
        if tqdm_cls is not None:
            dl_kwargs["tqdm_class"] = tqdm_cls
        downloaded = hf_hub_download(**dl_kwargs)
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已取消")
        dpath = Path(downloaded).resolve()
        if not dpath.is_file() or dpath.stat().st_size <= 0:
            raise AppError("MODEL_DOWNLOAD_INCOMPLETE", f"模型文件下载不完整：{fname}")
        if prog.started:
            prog.emit_done(verified=False)
        resolved.append(dpath)
    return resolved


def _server_exe_in_dir(directory: Path) -> Path | None:
    names = ("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server",)
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def select_runtime_spec(
    snapshot: ConfigSnapshot,
    paths: WorkspacePaths | None = None,
    *,
    probe_hardware: bool = True,
) -> tuple[PinnedRuntimeSpec, list[GpuDeviceInfo]]:
    """Select the pinned CUDA or Vulkan runtime spec based on preference and detected GPUs."""
    pref = resolve_gpu_backend_preference(snapshot)
    gpus = probe_gpus(snapshot) if probe_hardware else []
    if pref == "vulkan" or (gpus and gpus[0].backend == "vulkan"):
        return (PINNED_VULKAN_RUNTIME, gpus)
    if pref == "cuda" or (gpus and gpus[0].backend == "cuda"):
        return (PINNED_CUDA13_RUNTIME, gpus)
    if (
        paths is not None
        and (paths.runtime_llama_dir / REQUIRED_VULKAN_DLL).is_file()
        and not (paths.runtime_llama_dir / REQUIRED_CUDA_BACKEND_DLL).is_file()
    ):
        return (PINNED_VULKAN_RUNTIME, gpus)
    return (PINNED_CUDA13_RUNTIME, gpus)


def _runtime_missing_reason(
    runtime_dir: Path,
    *,
    backend: str = "cuda",
    require_ggml_dlls: bool = True,
) -> str | None:
    if not runtime_dir.is_dir():
        return "missing_dir"
    if _server_exe_in_dir(runtime_dir) is None:
        return "missing_server"
    meta_file = runtime_dir / "install-meta.json"
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                return "corrupt_meta"
            if meta.get("tag") not in ("", PINNED_LLAMACPP_ABI_TAG):
                return "version_mismatch"
            meta_backend = str(meta.get("backend") or "").strip().lower()
            if meta_backend and meta_backend != backend:
                return "backend_mismatch"
        except (OSError, ValueError):
            return "corrupt_meta"
    if os.name == "nt":
        wanted_backend_dll = REQUIRED_VULKAN_DLL if backend == "vulkan" else REQUIRED_CUDA_BACKEND_DLL
        other_backend_dll = REQUIRED_CUDA_BACKEND_DLL if backend == "vulkan" else REQUIRED_VULKAN_DLL
        if not (runtime_dir / wanted_backend_dll).is_file():
            if (runtime_dir / other_backend_dll).is_file():
                return "backend_mismatch"
            return "missing_ggml_dlls"
        if require_ggml_dlls and not all((runtime_dir / dll).is_file() for dll in REQUIRED_BASE_GGML_DLLS):
            return "missing_ggml_dlls"
        if backend == "cuda" and not (runtime_dir / REQUIRED_CUDA_DLL).is_file():
            return "missing_cudart"
    return None


def check_llama_runtime_ready(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    *,
    backend: str | None = None,
) -> tuple[bool, str | None]:
    explicit = snapshot.raw("LLAMACPP_SERVER_PATH", "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_dir():
            exe = _server_exe_in_dir(p)
            return (exe is not None, None if exe else "missing_explicit_server")
        return (p.is_file(), None if p.is_file() else "missing_explicit_server")
    eff_backend = backend
    if not eff_backend:
        spec, _ = select_runtime_spec(snapshot, paths)
        eff_backend = spec.backend
    reason = _runtime_missing_reason(
        paths.runtime_llama_dir,
        backend=eff_backend,
        require_ggml_dlls=True,
    )
    return (reason is None, reason)


def parse_llama_device_lines(
    lines: list[str],
    *,
    backend: str = "cuda",
    allow_non_amd_vulkan: bool = False,
) -> tuple[list[str], str]:
    """Parse `llama-server --list-devices` lines for CUDA or Vulkan and pick the primary device."""
    if backend == "vulkan":
        parsed: list[tuple[int, int, str, str]] = []
        for raw in lines:
            stripped = raw.strip()
            m = _LIST_DEVICE_RE.match(stripped)
            if not m:
                continue
            dev_name, desc, total_s, _free_s = m.group(1), m.group(2), m.group(3), m.group(4)
            if not dev_name.lower().startswith("vulkan"):
                continue
            total_mib = int(total_s)
            desc_l = desc.lower()
            is_amd = "amd" in desc_l or "radeon" in desc_l
            is_intel = "intel" in desc_l or "arc" in desc_l
            vendor_rank = 2 if is_amd else (1 if is_intel else 0)
            parsed.append((vendor_rank, total_mib, dev_name, stripped))
        if not parsed:
            return ([], "")
        if not allow_non_amd_vulkan:
            parsed = [item for item in parsed if item[0] >= 1]
        if not parsed:
            return ([], "")
        parsed.sort(key=lambda item: vulkan_device_rank(item[1], item[0]), reverse=True)
        return ([item[3] for item in parsed], parsed[0][2])

    cuda_lines: list[str] = []
    primary = ""
    for raw in lines:
        stripped = raw.strip()
        low = stripped.lower()
        m = _LIST_DEVICE_RE.match(stripped)
        if m and m.group(1).lower().startswith("cuda"):
            cuda_lines.append(stripped)
            if not primary:
                primary = m.group(1)
        elif "cuda" in low and ("mib" in low or "nvidia" in low):
            cuda_lines.append(stripped)
    return (cuda_lines, primary)


def probe_ggml_discrete_gpus(
    runtime_dir: Path,
    *,
    backend: str = "cuda",
    allow_non_amd_vulkan: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Enumerate discrete `ggml` GPU devices in a short-lived subprocess without locking parent DLLs."""
    backend_label = runtime_spec_for_backend(backend).display_name
    src_dir = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        res = subprocess.run(
            [sys.executable, "-m", "asr.worker", "--probe-devices", str(Path(runtime_dir).resolve())],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            env=env,
            **_no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise FatalCudaError(f"无法启动本地 {backend_label} 推理运行库设备自检：{exc}") from exc

    payload: dict[str, Any] | None = None
    for line in res.stdout.splitlines():
        if line.startswith(GGML_PROBE_JSON_PREFIX):
            raw_json = line[len(GGML_PROBE_JSON_PREFIX) :].strip()
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict):
                    payload = parsed
            except ValueError:
                payload = None

    if res.returncode != 0:
        err_detail = str(payload.get("error") or "").strip() if payload else ""
        if err_detail:
            raise FatalCudaError(f"本地 {backend_label} 推理运行库自检失败：{err_detail}")
        raise FatalCudaError(
            f"本地 {backend_label} 推理运行库自检异常退出（退出码 {format_exit_code(res.returncode)}）。"
        )
    if payload is None or payload.get("ok") is not True or not isinstance(payload.get("devices"), list):
        raise FatalCudaError(f"本地 {backend_label} 推理运行库自检返回格式异常。")

    return select_ggml_discrete_devices(
        payload["devices"],
        backend=backend,
        allow_non_amd_vulkan=allow_non_amd_vulkan,
    )


def probe_llama_gpu_devices(
    server_exe: Path,
    *,
    backend: str = "cuda",
    allow_non_amd_vulkan: bool = False,
) -> tuple[list[str], str]:
    env = dict(os.environ)
    rt_dir = str(server_exe.parent.resolve())
    env["PATH"] = rt_dir + os.pathsep + env.get("PATH", "")
    backend_label = runtime_spec_for_backend(backend).display_name
    try:
        res = subprocess.run(
            [str(server_exe), "--list-devices"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            env=env,
            **_no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise FatalCudaError(f"无法启动本地 {backend_label} 推理运行库自检：{exc}") from exc
    if res.returncode != 0:
        raise FatalCudaError(
            f"本地 {backend_label} 推理运行库自检异常退出（退出码 {format_exit_code(res.returncode)}）。"
        )
    combined = f"{res.stdout}\n{res.stderr}"
    return parse_llama_device_lines(
        combined.splitlines(),
        backend=backend,
        allow_non_amd_vulkan=allow_non_amd_vulkan,
    )


def probe_llama_cuda_devices(server_exe: Path) -> list[str]:
    devices, _primary = probe_llama_gpu_devices(server_exe, backend="cuda")
    return devices


def _sha256_file_cancellable(
    path: Path,
    cancel_event: threading.Event | None = None,
    cancel_message: str = "任务已取消",
) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(512 * 1024):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError(cancel_message)
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def _parse_content_range_header(header_val: str) -> tuple[int, int, int] | None:
    m = _CONTENT_RANGE_RE.match((header_val or "").strip())
    if not m:
        return None
    start = int(m.group(1))
    end = int(m.group(2))
    total = int(m.group(3)) if m.group(3).isdigit() else 0
    return (start, end, total)


def stream_download_verified(
    url: str,
    dest_path: Path,
    *,
    client: httpx.Client | None = None,
    client_factory: Callable[[], httpx.Client] | None = None,
    expected_sha256: str = "",
    expected_bytes: int = 0,
    attempts: int = 1,
    cancel_event: threading.Event | None = None,
    cancel_message: str = "任务已取消",
    on_start: Callable[[int, int], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_verifying: Callable[[], None] | None = None,
    on_mismatch: Callable[[str, str], Exception] | None = None,
    on_incomplete: Callable[[int, int], Exception] | None = None,
    on_failed: Callable[[Exception], Exception] | None = None,
    on_retry: Callable[[int, int], None] | None = None,
    retry_non_app_only: bool = False,
) -> Path:
    """Download `url` atomically via a sibling `.part` file with HTTP Range resume and SHA-256 checks."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f".{dest.name}.part")
    exp_sha = expected_sha256.strip().lower()
    last_err: Exception | None = None

    def _cleanup_empty_part() -> None:
        try:
            if part.is_file() and part.stat().st_size == 0:
                part.unlink(missing_ok=True)
        except OSError:
            pass

    max_attempts = max(1, attempts)
    attempt = 0
    retried_after_corrupt_resume = False

    while attempt < max_attempts:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError(cancel_message)
        try:
            existing = int(part.stat().st_size) if part.is_file() else 0
        except OSError:
            existing = 0
        if expected_bytes > 0 and existing > expected_bytes:
            part.unlink(missing_ok=True)
            existing = 0

        # If a full-length `.part` already exists from an earlier interrupted verify/rename, validate directly.
        if expected_bytes > 0 and existing == expected_bytes:
            if not exp_sha:
                replace_atomically(part, dest)
                return dest
            if on_verifying is not None:
                on_verifying()
            if _sha256_file_cancellable(part, cancel_event, cancel_message) == exp_sha:
                replace_atomically(part, dest)
                return dest
            part.unlink(missing_ok=True)
            existing = 0

        hasher = hashlib.sha256()
        downloaded = existing
        resumed = False
        try:
            owned = client is None
            if owned:
                assert client_factory is not None
                active_client = client_factory()
            else:
                active_client = client
            try:
                reset_416_used = False
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise JobCancelledError(cancel_message)
                    req_headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
                    with active_client.stream("GET", url, headers=req_headers) as resp:
                        if resp.status_code == 416 and existing > 0 and not reset_416_used:
                            reset_416_used = True
                            part.unlink(missing_ok=True)
                            existing = 0
                            downloaded = 0
                            resumed = False
                            hasher = hashlib.sha256()
                            continue
                        resp.raise_for_status()
                        if existing > 0 and resp.status_code == 206:
                            parsed_cr = _parse_content_range_header(resp.headers.get("Content-Range", ""))
                            if parsed_cr is None or parsed_cr[0] != existing:
                                part.unlink(missing_ok=True)
                                raise ValueError(
                                    f"服务端返回异常 Content-Range 响应头：{resp.headers.get('Content-Range', '')!r}"
                                )
                            cr_total = parsed_cr[2]
                            clen = int(resp.headers.get("Content-Length") or 0)
                            total = cr_total or ((existing + clen) if clen > 0 else expected_bytes)
                            file_mode = "ab"
                            downloaded = existing
                            resumed = True
                        else:
                            existing = 0
                            downloaded = 0
                            resumed = False
                            hasher = hashlib.sha256()
                            file_mode = "wb"
                            total = int(resp.headers.get("Content-Length") or 0) or expected_bytes

                        if on_start is not None:
                            on_start(total, existing)
                        before_downloaded = downloaded
                        with part.open(file_mode) as fh:
                            for chunk in resp.iter_bytes(chunk_size=64 * 1024):
                                if cancel_event is not None and cancel_event.is_set():
                                    raise JobCancelledError(cancel_message)
                                fh.write(chunk)
                                if not resumed:
                                    hasher.update(chunk)
                                downloaded += len(chunk)
                                if on_progress is not None:
                                    on_progress(downloaded, total)
                            fh.flush()
                            os.fsync(fh.fileno())
                        target_total = expected_bytes or total
                        if (
                            resp.status_code == 206
                            and target_total > 0
                            and downloaded < target_total
                            and downloaded > before_downloaded
                        ):
                            existing = downloaded
                            continue
                        break
            finally:
                if owned:
                    active_client.close()

            if expected_bytes > 0 and downloaded != expected_bytes:
                part.unlink(missing_ok=True)
                raise (
                    on_incomplete(downloaded, expected_bytes)
                    if on_incomplete is not None
                    else ValueError(f"下载大小异常（{downloaded} / {expected_bytes} 字节）")
                )
            if expected_bytes == 0 and on_incomplete is not None and downloaded <= 0:
                part.unlink(missing_ok=True)
                raise on_incomplete(downloaded, expected_bytes)

            if exp_sha:
                if resumed:
                    if on_verifying is not None:
                        on_verifying()
                    actual_sha = _sha256_file_cancellable(part, cancel_event, cancel_message)
                else:
                    actual_sha = hasher.hexdigest().lower()
                if actual_sha != exp_sha:
                    part.unlink(missing_ok=True)
                    if resumed and not retried_after_corrupt_resume:
                        # A stale/corrupt `.part` prefix caused hash mismatch; perform one clean download from 0.
                        retried_after_corrupt_resume = True
                        if on_retry is not None:
                            on_retry(min(attempt + 2, max_attempts), max_attempts)
                        continue
                    raise (
                        on_mismatch(exp_sha, actual_sha)
                        if on_mismatch is not None
                        else ValueError(f"SHA-256 校验失败（期望 {exp_sha[:12]}，实际 {actual_sha[:12]}）")
                    )

            replace_atomically(part, dest)
            return dest
        except JobCancelledError:
            _cleanup_empty_part()
            raise
        except AppError as exc:
            _cleanup_empty_part()
            if retry_non_app_only:
                raise
            last_err = exc
        except Exception as exc:
            _cleanup_empty_part()
            if max_attempts <= 1 and on_failed is None:
                raise
            last_err = exc
        attempt += 1
        if attempt < max_attempts:
            if on_retry is not None:
                on_retry(attempt + 1, max_attempts)
            time.sleep(1.5 * attempt)

    assert last_err is not None
    if on_failed is not None:
        raise on_failed(last_err) from last_err
    raise last_err


def _download_verified_zip(
    client: httpx.Client,
    url: str,
    dest_zip: Path,
    expected_sha256: str,
    *,
    label: str,
    offline_hint: str = "",
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
) -> None:
    prog = DownloadProgressLogger(label, on_status)

    def _progress(downloaded: int, total: int) -> None:
        prog.update(done_bytes=downloaded, total_bytes=total)

    hint_suffix = f"（{offline_hint}）" if offline_hint else ""
    stream_download_verified(
        url,
        dest_zip,
        client=client,
        expected_sha256=expected_sha256,
        attempts=3,
        cancel_event=cancel_event,
        on_start=prog.on_attempt_start,
        on_progress=_progress,
        on_verifying=prog.emit_verifying,
        on_retry=prog.emit_retry,
        on_mismatch=lambda exp, act: AppError(
            "RUNTIME_CHECKSUM_MISMATCH",
            f"{label} SHA-256 校验不匹配（期望 {exp[:12]}...，实际 {act[:12]}...）",
        ),
        on_failed=lambda exc: AppError(
            "RUNTIME_DOWNLOAD_FAILED",
            f"下载 {label} 失败：{exc}{hint_suffix}",
        ),
    )
    prog.emit_done(verified=True)


def _extract_zip_flat_or_safe(zip_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        parts_list = [Path(i.filename).parts for i in infos]
        strip_first = (
            bool(parts_list)
            and all(len(p) > 1 for p in parts_list)
            and len({p[0] for p in parts_list}) == 1
        )
        for info in infos:
            rel_parts = Path(info.filename).parts
            if strip_first:
                rel_parts = rel_parts[1:]
            if not rel_parts or any(p in ("..", ".") or ":" in p for p in rel_parts):
                raise AppError("ARCHIVE_UNSAFE_PATH", f"压缩包包含不安全路径：{info.filename}")
            dest = (root_resolved / Path(*rel_parts)).resolve()
            if not dest.is_relative_to(root_resolved):
                raise AppError("ARCHIVE_UNSAFE_PATH", f"压缩包路径越界：{info.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=512 * 1024)


def ensure_llama_runtime(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    *,
    require_ggml_dlls: bool = True,
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
) -> Path:
    """Return verified directory holding `llama-server` + `ggml*.dll` for active CUDA or Vulkan backend."""
    global _RUNTIME_INSTALLING

    explicit = snapshot.raw("LLAMACPP_SERVER_PATH", "").strip()
    if explicit and not require_ggml_dlls:
        exp_path = Path(explicit).expanduser()
        if exp_path.is_file():
            return exp_path.resolve().parent
        if exp_path.is_dir() and _server_exe_in_dir(exp_path) is not None:
            return exp_path.resolve()
        raise AppError("LLAMACPP_PATH_INVALID", f"指定的 LLAMACPP_SERVER_PATH 无效：{explicit}")

    runtime_dir = paths.runtime_llama_dir
    pref = resolve_gpu_backend_preference(snapshot)
    spec, detected_gpus = select_runtime_spec(snapshot, paths)
    backend_label = spec.display_name

    waited_bg = False
    with _RUNTIME_LOCK:
        while _RUNTIME_INSTALLING:
            if not waited_bg and on_status is not None:
                waited_bg = True
                on_status(f"本地 {backend_label} 推理运行库正在后台下载，等待准备完成...")
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            _RUNTIME_LOCK.wait(timeout=0.25)

        reason = _runtime_missing_reason(
            runtime_dir,
            backend=spec.backend,
            require_ggml_dlls=require_ggml_dlls,
        )
        if reason is None:
            return runtime_dir

        if not detected_gpus and pref == "auto":
            raise FatalCudaError(
                "未检测到可用的 NVIDIA (CUDA) 或 AMD / Intel (Vulkan) 独立显卡（已禁用 CPU 回退），请检查显卡与驱动。"
            )

        if not snapshot.get("LLAMACPP_AUTO_DOWNLOAD", True):
            raise AppError(
                "RUNTIME_MISSING",
                f"本地 {backend_label} 推理运行库尚未就绪（{reason}），且已禁用自动下载（LLAMACPP_AUTO_DOWNLOAD=0）。",
            )
        _RUNTIME_INSTALLING = True

    stage_root = paths.models_dir / "runtime" / f".stage-llama-{os.getpid()}-{int(time.time())}"
    download_dir = paths.models_dir / "runtime" / ".downloads"
    lock_path = paths.models_dir / "runtime" / ".runtime-install.lock"
    backup_dir: Path | None = None
    offline_runtime_hint = (
        f"可手动下载 {spec.archive_name} 与 {spec.cudart_name} 解压至 models/runtime/llama-cpp/"
        if spec.cudart_name
        else f"可手动下载 {spec.archive_name} 解压至 models/runtime/llama-cpp/"
    )
    from filelock import FileLock, Timeout as FileLockTimeout

    proc_lock: FileLock | None = None
    proc_lock_acquired = False
    waited_proc_lock = False
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        proc_lock = FileLock(str(lock_path))
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            try:
                proc_lock.acquire(timeout=0.25)
                proc_lock_acquired = True
                break
            except FileLockTimeout:
                if not waited_proc_lock and on_status is not None:
                    waited_proc_lock = True
                    on_status(f"另一进程正在准备本地 {backend_label} 推理运行库，等待完成...")

        # Re-check under the cross-process lock in case another process finished installing.
        reason = _runtime_missing_reason(
            runtime_dir,
            backend=spec.backend,
            require_ggml_dlls=require_ggml_dlls,
        )
        if reason is None:
            return runtime_dir

        stage_extract = stage_root / "extracted"
        stage_extract.mkdir(parents=True, exist_ok=True)
        download_dir.mkdir(parents=True, exist_ok=True)

        core_zip = download_dir / spec.archive_name
        cudart_zip = download_dir / spec.cudart_name if spec.cudart_name else None

        with build_sync_http_client(snapshot, timeout_s=120.0) as client:
            if spec.backend == "cuda" and reason == "missing_cudart" and runtime_dir.is_dir():
                # In-place repair: copy existing verified runtime and add companion cudart DLLs.
                for item in runtime_dir.iterdir():
                    if item.is_file():
                        shutil.copy2(item, stage_extract / item.name)
            else:
                core_cached = (
                    core_zip.is_file()
                    and _sha256_file_cancellable(core_zip, cancel_event, "任务已取消") == spec.archive_sha256.lower()
                )
                if not core_cached:
                    _download_verified_zip(
                        client,
                        spec.archive_url,
                        core_zip,
                        spec.archive_sha256,
                        label=f"{backend_label} 推理引擎",
                        offline_hint=offline_runtime_hint,
                        cancel_event=cancel_event,
                        on_status=on_status,
                    )
                _extract_zip_flat_or_safe(core_zip, stage_extract)

                # Reuse existing CUDA 13 cudart DLLs on version upgrades when available.
                if (
                    spec.backend == "cuda"
                    and runtime_dir.is_dir()
                    and (runtime_dir / REQUIRED_CUDA_DLL).is_file()
                ):
                    for dll in runtime_dir.glob("cu*.dll"):
                        target_dll = stage_extract / dll.name
                        if not target_dll.exists():
                            shutil.copy2(dll, target_dll)

            if (
                spec.backend == "cuda"
                and os.name == "nt"
                and spec.cudart_url
                and cudart_zip is not None
                and not (stage_extract / REQUIRED_CUDA_DLL).is_file()
            ):
                cudart_cached = (
                    cudart_zip.is_file()
                    and _sha256_file_cancellable(cudart_zip, cancel_event, "任务已取消") == spec.cudart_sha256.lower()
                )
                if not cudart_cached:
                    _download_verified_zip(
                        client,
                        spec.cudart_url,
                        cudart_zip,
                        spec.cudart_sha256,
                        label="CUDA 运行库 (cudart)",
                        offline_hint=offline_runtime_hint,
                        cancel_event=cancel_event,
                        on_status=on_status,
                    )
                _extract_zip_flat_or_safe(cudart_zip, stage_extract)

        # Clean downloaded archives only after all required zips succeeded & extracted.
        core_zip.unlink(missing_ok=True)
        if cudart_zip is not None:
            cudart_zip.unlink(missing_ok=True)
        try:
            if download_dir.is_dir() and not any(download_dir.iterdir()):
                download_dir.rmdir()
        except OSError:
            pass

        exe = _server_exe_in_dir(stage_extract)
        if exe is None:
            raise AppError("RUNTIME_INVALID", "解压后的运行库缺少 llama-server 可执行文件。")

        if on_status is not None:
            on_status(f"正在自检本地 {backend_label} 推理运行库...")
        discrete_devs, _primary_dev = probe_ggml_discrete_gpus(
            stage_extract,
            backend=spec.backend,
            allow_non_amd_vulkan=allow_all_vulkan_discrete_devices(snapshot),
        )
        if not discrete_devs:
            if spec.backend == "vulkan":
                raise FatalCudaError(
                    "本地 Vulkan 推理运行库未能识别到可用的 Vulkan 独立显卡，请更新显卡驱动。"
                )
            raise FatalCudaError(
                "本地 CUDA 推理运行库未能识别到 NVIDIA GPU，请更新显卡驱动（需支持 CUDA 13）。"
            )
        devices = [
            f"{d['name']}: {d['description']} ({d['total_mb']} MiB, {d['free_mb']} MiB free)"
            for d in discrete_devs
        ]

        write_json_atomic(
            stage_extract / "install-meta.json",
            {
                "version": spec.version,
                "tag": spec.tag,
                "backend": spec.backend,
                "cudart_installed": spec.backend == "cuda",
                "installed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "devices": devices,
            },
        )

        runtime_dir.parent.mkdir(parents=True, exist_ok=True)
        if runtime_dir.exists():
            backup_dir = runtime_dir.parent / f".old-llama-cpp-{int(time.time() * 1000)}"
            os.replace(runtime_dir, backup_dir)
        try:
            os.replace(stage_extract, runtime_dir)
        except BaseException:
            if backup_dir is not None and backup_dir.exists() and not runtime_dir.exists():
                os.replace(backup_dir, runtime_dir)
            raise
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        return runtime_dir
    finally:
        if proc_lock_acquired and proc_lock is not None:
            try:
                proc_lock.release()
            except OSError:
                pass
        shutil.rmtree(stage_root, ignore_errors=True)
        with _RUNTIME_LOCK:
            _RUNTIME_INSTALLING = False
            _RUNTIME_LOCK.notify_all()


def start_llama_runtime_prefetch(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    event_bus: EventBus | None = None,
) -> None:
    """Trigger non-blocking background download of the shared CUDA/Vulkan runtime if missing."""
    global _PREFETCH_THREAD
    if not snapshot.get("LLAMACPP_AUTO_DOWNLOAD", True):
        return
    # Offline fast-path: skip thread launch if a valid matching runtime is already present.
    fast_spec, _ = select_runtime_spec(snapshot, paths, probe_hardware=False)
    fast_ready, _ = check_llama_runtime_ready(paths, snapshot, backend=fast_spec.backend)
    if fast_ready:
        return

    with _PREFETCH_LOCK:
        if _PREFETCH_THREAD is not None and _PREFETCH_THREAD.is_alive():
            return

        def _worker() -> None:
            try:
                spec, detected_gpus = select_runtime_spec(snapshot, paths, probe_hardware=True)
                ready, _ = check_llama_runtime_ready(paths, snapshot, backend=spec.backend)
                if ready:
                    return
                min_vram = int(snapshot.get("GPU_MIN_PHYSICAL_VRAM_MB", DEFAULT_MIN_PHYSICAL_VRAM_MB))
                if (
                    not detected_gpus
                    or detected_gpus[0].total_mb < min_vram
                    or (
                        resolve_gpu_backend_preference(snapshot) == "cuda"
                        and detected_gpus[0].backend == "cuda"
                        and not supports_cuda13(detected_gpus[0])
                    )
                ):
                    logger.info("Background llama-cpp runtime prefetch skipped: no qualifying GPU detected")
                    return
                backend_label = spec.display_name

                def _report(msg: str) -> None:
                    if event_bus is not None:
                        event_bus.publish(AppEvent(kind="log", message=msg, level="info"))

                ensure_llama_runtime(paths, snapshot, on_status=_report)
                if event_bus is not None:
                    event_bus.publish(
                        AppEvent(kind="log", message=f"本地 {backend_label} 推理运行库已准备就绪。", level="info")
                    )
            except Exception as exc:
                logger.info("Background llama-cpp runtime prefetch deferred: %s", exc)

        _PREFETCH_THREAD = threading.Thread(
            target=_worker,
            name="llama-runtime-prefetch",
            daemon=True,
        )
        _PREFETCH_THREAD.start()
