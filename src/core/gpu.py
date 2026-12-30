"""GPU discovery (NVIDIA CUDA / AMD & Intel Vulkan), VRAM admission, and exclusive ASR/LLM arbitration."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from core.errors import AppError, FatalCudaError, JobCancelledError
from core.paths import find_windows_system_exe, no_window_kwargs as _no_window_kwargs

logger = logging.getLogger(__name__)

_NVSMI_FALLBACK_WIN = Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe")
_DXGI_ADAPTER_FLAG_SOFTWARE = 0x2
_DXGI_VENDOR_AMD = 0x1002
_DXGI_VENDOR_NVIDIA = 0x10DE
_DXGI_VENDOR_INTEL = 0x8086
_DXGI_VENDOR_MICROSOFT = 0x1414
_DXGI_VENDOR_MAP: dict[int, str] = {
    _DXGI_VENDOR_AMD: "amd",
    _DXGI_VENDOR_NVIDIA: "nvidia",
    _DXGI_VENDOR_INTEL: "intel",
}
GGML_BACKEND_DEVICE_TYPE_GPU = 1


_MIN_CUDA13_COMPUTE_CAP = (7, 5)
DEFAULT_MIN_PHYSICAL_VRAM_MB = 7168
_LEGACY_NVIDIA_NAME_RE = re.compile(
    r"\b(?:GTX\s*(?:10\d\d|9\d\d|7\d\d|6\d\d)|GT\s*10\d\d|TITAN\s*(?:X|Xp|V)|Quadro\s*(?:P|M|K)\d+|Tesla\s*(?:P|M|K|V)\d+)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GpuDeviceInfo:
    index: int
    name: str
    total_mb: int
    free_mb: int
    used_mb: int
    driver_version: str = ""
    backend: str = "cuda"
    vendor: str = "nvidia"
    runtime_name: str = ""
    memory_kind: str = "dedicated"
    compute_cap: str = ""


def parse_compute_cap(raw: str) -> tuple[int, int] | None:
    """Parse an NVIDIA compute capability string like `'6.1'` or `'8.9'` into `(major, minor)`."""
    text = str(raw or "").strip()
    if not text or "." not in text:
        return None
    parts = text.split(".", 1)
    if parts[0].isdigit() and parts[1].isdigit():
        return (int(parts[0]), int(parts[1]))
    return None


def supports_cuda13(gpu: GpuDeviceInfo) -> bool:
    """Return True when an NVIDIA GPU meets CUDA 13 minimum compute capability (`>= 7.5`, Turing+)."""
    parsed = parse_compute_cap(gpu.compute_cap)
    if parsed is not None:
        return parsed >= _MIN_CUDA13_COMPUTE_CAP
    if gpu.name and _LEGACY_NVIDIA_NAME_RE.search(gpu.name):
        return False
    return True


def find_nvidia_smi() -> str | None:
    return find_windows_system_exe(
        "nvidia-smi",
        relative_subdirs=("System32", "Sysnative"),
        extra_candidates=(_NVSMI_FALLBACK_WIN,),
    )


def _parse_optional_mib(raw: str) -> int | None:
    try:
        return max(0, int(float(raw)))
    except ValueError:
        return None


def probe_nvidia_gpus() -> list[GpuDeviceInfo]:
    visible_raw = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible_raw is not None and visible_raw.strip() in ("", "-1", "none"):
        logger.warning("CUDA_VISIBLE_DEVICES=%r disables NVIDIA GPU discovery", visible_raw)
        return []

    exe = find_nvidia_smi()
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=index,name,memory.total,memory.free,memory.used,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            **_no_window_kwargs(),
        )
        if proc.returncode != 0:
            proc = subprocess.run(
                [
                    exe,
                    "--query-gpu=index,name,memory.total,memory.free,memory.used,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                **_no_window_kwargs(),
            )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("nvidia-smi execution failed (%s): %s", exe, exc)
        return []
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:200]
        logger.warning("nvidia-smi exited with code %s: %s", proc.returncode, detail)
        return []

    all_gpus: list[GpuDeviceInfo] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            hw_idx = int(parts[0])
            name = parts[1]
            total = int(float(parts[2]))
        except ValueError:
            continue
        free_opt = _parse_optional_mib(parts[3])
        used_opt = _parse_optional_mib(parts[4])
        if free_opt is None and used_opt is None:
            continue
        free = free_opt if free_opt is not None else max(0, total - int(used_opt or 0))
        used = used_opt if used_opt is not None else max(0, total - free)
        driver = parts[5] if len(parts) > 5 else ""
        compute_cap = parts[6] if len(parts) > 6 else ""
        all_gpus.append(
            GpuDeviceInfo(
                index=hw_idx,
                name=name,
                total_mb=total,
                free_mb=free,
                used_mb=used,
                driver_version=driver,
                compute_cap=compute_cap,
            )
        )

    if not all_gpus and proc.stdout.strip():
        logger.warning("nvidia-smi returned unparseable output: %s", proc.stdout.strip()[:200])

    if visible_raw is not None and visible_raw.strip():
        allowed: list[GpuDeviceInfo] = []
        tokens = [t.strip() for t in visible_raw.split(",") if t.strip()]
        by_hw = {gpu.index: gpu for gpu in all_gpus}
        for logical_idx, tok in enumerate(tokens):
            if tok.isdigit() and int(tok) in by_hw:
                src = by_hw[int(tok)]
                allowed.append(
                    GpuDeviceInfo(
                        index=logical_idx,
                        name=src.name,
                        total_mb=src.total_mb,
                        free_mb=src.free_mb,
                        used_mb=src.used_mb,
                        driver_version=src.driver_version,
                        compute_cap=src.compute_cap,
                    )
                )
        if all_gpus and not allowed:
            logger.warning("CUDA_VISIBLE_DEVICES=%r excluded all detected NVIDIA GPUs", visible_raw)
        return allowed
    return all_gpus


def _normalize_dxgi_adapters(raw_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter software adapters, deduplicate physical LUIDs, and convert DXGI byte counts to MiB."""
    seen_luids: set[tuple[int, int]] = set()
    adapters: list[dict[str, Any]] = []
    for rec in raw_records:
        flags = int(rec.get("flags", 0) or 0)
        vendor_id = int(rec.get("vendor_id", 0) or 0)
        if (flags & _DXGI_ADAPTER_FLAG_SOFTWARE) != 0 or vendor_id == _DXGI_VENDOR_MICROSOFT:
            continue
        raw_luid = rec.get("luid")
        if isinstance(raw_luid, tuple) and len(raw_luid) == 2:
            luid = (int(raw_luid[0]), int(raw_luid[1]))
            if luid in seen_luids:
                continue
            seen_luids.add(luid)
        dedicated_bytes = max(0, int(rec.get("dedicated_bytes", 0) or 0))
        total_mb = dedicated_bytes // (1024 * 1024)
        if total_mb <= 0:
            continue
        budget_bytes = max(0, int(rec.get("budget_bytes", 0) or 0))
        current_usage_bytes = max(0, int(rec.get("current_usage_bytes", 0) or 0))
        if budget_bytes > 0:
            budget_mb = min(total_mb, budget_bytes // (1024 * 1024))
            cur_used_mb = current_usage_bytes // (1024 * 1024)
            free_mb = max(0, budget_mb - cur_used_mb)
            used_mb = max(0, total_mb - free_mb)
        else:
            free_mb = total_mb
            used_mb = 0
        vendor = _DXGI_VENDOR_MAP.get(vendor_id, f"0x{vendor_id:04x}")
        name = str(rec.get("name") or "").strip() or f"GPU ({vendor})"
        adapters.append(
            {
                "name": name,
                "vendor_id": vendor_id,
                "vendor": vendor,
                "total_mb": total_mb,
                "free_mb": free_mb,
                "used_mb": used_mb,
            }
        )
    return adapters


def _enum_dxgi_hardware_adapters() -> list[dict[str, Any]]:
    """Enumerate Windows hardware display adapters via `dxgi.dll` without loading workspace DLLs."""
    if os.name != "nt":
        return []
    try:
        from ctypes import wintypes

        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", ctypes.c_uint32),
                ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class _LUID(ctypes.Structure):
            _fields_ = [
                ("LowPart", wintypes.DWORD),
                ("HighPart", wintypes.LONG),
            ]

        class _DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", ctypes.c_uint),
                ("DeviceId", ctypes.c_uint),
                ("SubSysId", ctypes.c_uint),
                ("Revision", ctypes.c_uint),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", _LUID),
                ("Flags", ctypes.c_uint),
            ]

        class _DXGI_QUERY_VIDEO_MEMORY_INFO(ctypes.Structure):
            _fields_ = [
                ("Budget", ctypes.c_uint64),
                ("CurrentUsage", ctypes.c_uint64),
                ("AvailableForReservation", ctypes.c_uint64),
                ("CurrentReservation", ctypes.c_uint64),
            ]

        iid_factory1 = _GUID(
            0x770AAE78,
            0xF26F,
            0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        iid_adapter3 = _GUID(
            0x645967A4,
            0x1392,
            0x4310,
            (ctypes.c_ubyte * 8)(0xA7, 0x98, 0x80, 0x53, 0xCE, 0x3E, 0x93, 0xFD),
        )

        dxgi = ctypes.WinDLL("dxgi")
        dxgi.CreateDXGIFactory1.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        dxgi.CreateDXGIFactory1.restype = ctypes.c_long

        factory = ctypes.c_void_p(0)
        hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory))
        if hr != 0 or not factory.value:
            return []

        raw_records: list[dict[str, Any]] = []
        f_vtbl = ctypes.cast(
            ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )
        enum_adapters1 = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
        )(f_vtbl[12])
        factory_release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(f_vtbl[2])

        try:
            idx = 0
            while True:
                adapter = ctypes.c_void_p(0)
                if enum_adapters1(factory, idx, ctypes.byref(adapter)) != 0 or not adapter.value:
                    break
                a_vtbl = ctypes.cast(
                    ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0],
                    ctypes.POINTER(ctypes.c_void_p),
                )
                query_interface = ctypes.WINFUNCTYPE(
                    ctypes.c_long,
                    ctypes.c_void_p,
                    ctypes.POINTER(_GUID),
                    ctypes.POINTER(ctypes.c_void_p),
                )(a_vtbl[0])
                adapter_release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(a_vtbl[2])
                get_desc1 = ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC1)
                )(a_vtbl[10])
                try:
                    desc = _DXGI_ADAPTER_DESC1()
                    if get_desc1(adapter, ctypes.byref(desc)) == 0:
                        budget_bytes = 0
                        cur_usage_bytes = 0
                        adapter3 = ctypes.c_void_p(0)
                        if (
                            query_interface(adapter, ctypes.byref(iid_adapter3), ctypes.byref(adapter3)) == 0
                            and adapter3.value
                        ):
                            a3_vtbl = ctypes.cast(
                                ctypes.cast(adapter3, ctypes.POINTER(ctypes.c_void_p))[0],
                                ctypes.POINTER(ctypes.c_void_p),
                            )
                            a3_release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(a3_vtbl[2])
                            query_vmem = ctypes.WINFUNCTYPE(
                                ctypes.c_long,
                                ctypes.c_void_p,
                                ctypes.c_uint,
                                ctypes.c_int,
                                ctypes.POINTER(_DXGI_QUERY_VIDEO_MEMORY_INFO),
                            )(a3_vtbl[14])
                            try:
                                mem = _DXGI_QUERY_VIDEO_MEMORY_INFO()
                                if query_vmem(adapter3, 0, 0, ctypes.byref(mem)) == 0:
                                    budget_bytes = int(mem.Budget)
                                    cur_usage_bytes = int(mem.CurrentUsage)
                            finally:
                                a3_release(adapter3)

                        raw_records.append(
                            {
                                "name": str(desc.Description).strip(),
                                "vendor_id": int(desc.VendorId),
                                "flags": int(desc.Flags),
                                "luid": (int(desc.AdapterLuid.LowPart), int(desc.AdapterLuid.HighPart)),
                                "dedicated_bytes": int(desc.DedicatedVideoMemory),
                                "budget_bytes": budget_bytes,
                                "current_usage_bytes": cur_usage_bytes,
                            }
                        )
                finally:
                    adapter_release(adapter)
                idx += 1
        finally:
            factory_release(factory)

        return _normalize_dxgi_adapters(raw_records)
    except Exception:
        logger.debug("Windows DXGI GPU enumeration unavailable", exc_info=True)
        return []


_INTEL_DISCRETE_MIN_VRAM_MB = 1024


def vulkan_device_rank(total_mb: int, vendor_rank: int) -> tuple[int, int, int]:
    """Shared Vulkan ranking key: GiB tier first, then vendor preference (AMD > Intel > other), then exact MiB."""
    mb = max(0, int(total_mb))
    return (round(mb / 1024.0), int(vendor_rank), mb)


def _vulkan_dxgi_sort_key(item: dict[str, Any]) -> tuple[int, int, int]:
    total_mb = int(item.get("total_mb", 0) or 0)
    vendor = str(item.get("vendor") or "").lower()
    vendor_rank = 2 if vendor == "amd" else (1 if vendor == "intel" else 0)
    return vulkan_device_rank(total_mb, vendor_rank)


def probe_vulkan_gpus(*, include_non_amd: bool = False) -> list[GpuDeviceInfo]:
    """Return hardware GPUs eligible for the Vulkan backend.

    In `auto` mode (`include_non_amd=False`), discovers AMD GPUs plus Intel discrete GPUs
    (`DedicatedVideoMemory >= 1024 MiB`, excluding 128 MiB UHD/Iris integrated graphics).
    When `include_non_amd=True` (`GPU_BACKEND=vulkan`), includes all hardware DXGI adapters.
    """
    raw_items = list(_enum_dxgi_hardware_adapters())
    if include_non_amd:
        hw_items = raw_items
    else:
        hw_items = [
            item
            for item in raw_items
            if item.get("vendor") == "amd"
            or (
                item.get("vendor") == "intel"
                and int(item.get("total_mb", 0) or 0) >= _INTEL_DISCRETE_MIN_VRAM_MB
            )
        ]
    hw_items.sort(key=_vulkan_dxgi_sort_key, reverse=True)
    return [
        GpuDeviceInfo(
            index=idx,
            name=str(item["name"]),
            total_mb=int(item["total_mb"]),
            free_mb=int(item["free_mb"]),
            used_mb=int(item["used_mb"]),
            driver_version="",
            backend="vulkan",
            vendor=str(item.get("vendor") or "unknown"),
        )
        for idx, item in enumerate(hw_items)
    ]


def resolve_gpu_backend_preference(snapshot: Any | None = None) -> str:
    """Resolve configured `GPU_BACKEND` preference (`auto` | `cuda` | `vulkan`)."""
    raw: Any = "auto"
    if snapshot is not None and hasattr(snapshot, "get"):
        raw = snapshot.get("GPU_BACKEND", "auto")
    else:
        raw = os.getenv("GPU_BACKEND", "auto")
    cleaned = str(raw or "auto").strip().lower()
    return cleaned if cleaned in ("auto", "cuda", "vulkan") else "auto"


def select_ggml_discrete_devices(
    devices: list[dict[str, Any]],
    *,
    backend: str = "cuda",
    allow_non_amd_vulkan: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Single source of truth for selecting discrete `GGML_BACKEND_DEVICE_TYPE_GPU` devices."""
    matched: list[tuple[int, int, dict[str, Any]]] = []
    for raw in devices:
        if not isinstance(raw, dict):
            continue
        if int(raw.get("type", -1)) != GGML_BACKEND_DEVICE_TYPE_GPU:
            continue
        name = str(raw.get("name") or "").strip()
        desc = str(raw.get("description") or "").strip()
        upper_name = name.upper()
        total_mb = int(raw.get("total_mb", 0) or 0)
        free_mb = int(raw.get("free_mb", 0) or 0)
        if backend == "vulkan":
            if not upper_name.startswith("VULKAN"):
                continue
            desc_l = desc.lower()
            is_amd = "amd" in desc_l or "radeon" in desc_l
            is_intel = "intel" in desc_l or "arc" in desc_l
            vendor_rank = 2 if is_amd else (1 if is_intel else 0)
            if not allow_non_amd_vulkan and vendor_rank == 0:
                continue
            matched.append(
                (
                    vendor_rank,
                    total_mb,
                    {
                        "name": name,
                        "description": desc,
                        "type": GGML_BACKEND_DEVICE_TYPE_GPU,
                        "backend": "vulkan",
                        "total_mb": total_mb,
                        "free_mb": free_mb,
                    },
                )
            )
        else:
            if not upper_name.startswith("CUDA"):
                continue
            matched.append(
                (
                    1,
                    total_mb,
                    {
                        "name": name,
                        "description": desc,
                        "type": GGML_BACKEND_DEVICE_TYPE_GPU,
                        "backend": "cuda",
                        "total_mb": total_mb,
                        "free_mb": free_mb,
                    },
                )
            )
    if not matched:
        return ([], "")
    if backend == "vulkan":
        matched.sort(key=lambda item: vulkan_device_rank(item[1], item[0]), reverse=True)
    ordered = [item[2] for item in matched]
    return (ordered, str(ordered[0]["name"]))


def ggml_device_to_gpu_info(dev: dict[str, Any], *, index: int = 0) -> GpuDeviceInfo:
    """Convert an enumerated `ggml` discrete device dict into a unified `GpuDeviceInfo`."""
    name = str(dev.get("description") or dev.get("name") or "").strip()
    runtime_name = str(dev.get("name") or "").strip()
    backend = str(dev.get("backend") or ("vulkan" if runtime_name.upper().startswith("VULKAN") else "cuda")).lower()
    low = name.lower()
    if "amd" in low or "radeon" in low:
        vendor = "amd"
    elif "nvidia" in low or "geforce" in low or "rtx" in low or "gtx" in low or backend == "cuda":
        vendor = "nvidia"
    elif "intel" in low or "arc" in low:
        vendor = "intel"
    else:
        vendor = "unknown"
    total_mb = max(0, int(dev.get("total_mb", 0) or 0))
    free_mb = max(0, min(total_mb, int(dev.get("free_mb", 0) or 0))) if total_mb > 0 else max(0, int(dev.get("free_mb", 0) or 0))
    used_mb = max(0, total_mb - free_mb)
    return GpuDeviceInfo(
        index=index,
        name=name or runtime_name,
        total_mb=total_mb,
        free_mb=free_mb,
        used_mb=used_mb,
        driver_version="",
        backend=backend,
        vendor=vendor,
        runtime_name=runtime_name,
        memory_kind="dedicated",
    )


def allow_all_vulkan_discrete_devices(snapshot: Any | None = None) -> bool:
    """Return True when Vulkan runtime may select any discrete GPU (forced vulkan or legacy NVIDIA fallback)."""
    if resolve_gpu_backend_preference(snapshot) == "vulkan":
        return True
    nv = probe_nvidia_gpus()
    return bool(nv) and not any(supports_cuda13(g) for g in nv)


def _legacy_nvidia_as_vulkan(nv_gpus: list[GpuDeviceInfo]) -> list[GpuDeviceInfo]:
    """Convert pre-Turing NVIDIA GPUs (compute_cap < 7.5) into Vulkan fallback candidates."""
    ordered = sorted(nv_gpus, key=lambda g: g.total_mb, reverse=True)
    return [
        GpuDeviceInfo(
            index=idx,
            name=g.name,
            total_mb=g.total_mb,
            free_mb=g.free_mb,
            used_mb=g.used_mb,
            driver_version=g.driver_version,
            backend="vulkan",
            vendor="nvidia",
            runtime_name=g.runtime_name,
            memory_kind=g.memory_kind,
            compute_cap=g.compute_cap,
        )
        for idx, g in enumerate(ordered)
    ]


def probe_gpus(snapshot: Any | None = None) -> list[GpuDeviceInfo]:
    """Discover eligible GPUs according to `GPU_BACKEND` (`auto`: CUDA 13 NVIDIA first, else Vulkan fallback)."""
    pref = resolve_gpu_backend_preference(snapshot)
    if pref == "cuda":
        return probe_nvidia_gpus()
    if pref == "vulkan":
        return probe_vulkan_gpus(include_non_amd=True)
    nv = probe_nvidia_gpus()
    nv_cuda13 = [g for g in nv if supports_cuda13(g)]
    if nv_cuda13:
        return nv_cuda13
    if nv:
        vk_all = probe_vulkan_gpus(include_non_amd=True)
        return vk_all if vk_all else _legacy_nvidia_as_vulkan(nv)
    return probe_vulkan_gpus(include_non_amd=False)


def require_cuda_gpu(
    *,
    gpu_index: int = 0,
    min_physical_vram_mb: int = DEFAULT_MIN_PHYSICAL_VRAM_MB,
    snapshot: Any | None = None,
) -> GpuDeviceInfo:
    pref = resolve_gpu_backend_preference(snapshot)
    gpus = probe_gpus(snapshot)
    if not gpus:
        if pref == "cuda":
            raise FatalCudaError(
                "未检测到可用的 NVIDIA CUDA 显卡（已禁用 CPU 回退），请检查显卡与 NVIDIA 驱动。"
            )
        if pref == "vulkan":
            raise FatalCudaError(
                "未检测到可用的 Vulkan 独立显卡（已禁用 CPU 回退），请检查显卡与驱动。"
            )
        raise FatalCudaError(
            "未检测到可用的 NVIDIA (CUDA) 或 AMD / Intel (Vulkan) 独立显卡（已禁用 CPU 回退），请检查显卡与驱动。"
        )
    if gpu_index < 0 or gpu_index >= len(gpus):
        backend_label = "Vulkan" if gpus[0].backend == "vulkan" else "CUDA"
        raise FatalCudaError(
            f"请求的 {backend_label} 设备编号 {gpu_index} 超出可用显卡数量（共 {len(gpus)} 张）。"
        )
    dev = gpus[gpu_index]
    if pref == "cuda" and dev.backend == "cuda" and not supports_cuda13(dev):
        cap_label = dev.compute_cap or "未知"
        raise FatalCudaError(
            f"显卡 {dev.name}（计算能力 {cap_label}）不支持 CUDA 13；"
            "请将 GPU_BACKEND 设为 auto 或 vulkan 以自动使用 Vulkan 后端。"
        )
    if dev.total_mb < min_physical_vram_mb:
        raise FatalCudaError(
            f"显卡 {dev.name} 物理显存为 {dev.total_mb} MB，低于最低要求 {min_physical_vram_mb} MB。"
        )
    return dev


def terminate_process_tree(proc: subprocess.Popen[Any] | None, *, timeout_s: float = 5.0) -> bool:
    if proc is None:
        return True
    if proc.poll() is not None:
        return True
    pid = proc.pid
    if os.name == "nt" and pid > 0:
        taskkill_exe = find_windows_system_exe("taskkill") or "taskkill"
        try:
            subprocess.run(
                [taskkill_exe, "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                timeout=max(2.0, timeout_s),
                **_no_window_kwargs(),
            )
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=max(0.5, timeout_s))
    except subprocess.TimeoutExpired:
        return proc.poll() is not None
    return True


@dataclass
class StuckProcessRecord:
    resource_id: str
    kind: str
    pid: int
    proc: subprocess.Popen[Any]
    stop_fn: Callable[[], bool] | None = None


class GpuCoordinator:
    """Single mutex/condition coordinator arbitrating ASR worker vs llama-server VRAM."""

    def __init__(self, *, on_change: Callable[[dict[str, Any]], None] | None = None) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._active_kind: str | None = None  # "asr" | "llm" | None
        self._active_leases: int = 0
        self._evict_hooks: dict[str, Callable[[], bool]] = {}
        self._stuck: dict[str, StuckProcessRecord] = {}
        self._draining_llm: bool = False
        self._on_change = on_change

    def _emit_change(self) -> None:
        cb = self._on_change
        if cb is not None:
            try:
                cb(self.status_snapshot())
            except Exception:
                pass

    def register_evict_hook(self, kind: str, hook: Callable[[], bool]) -> None:
        with self._cond:
            self._evict_hooks[kind] = hook

    def set_llm_draining(self, draining: bool) -> None:
        changed = False
        with self._cond:
            next_val = bool(draining)
            if self._draining_llm != next_val:
                self._draining_llm = next_val
                changed = True
            self._cond.notify_all()
        if changed:
            self._emit_change()

    def record_stuck_process(
        self,
        kind: str,
        proc: subprocess.Popen[Any],
        *,
        stop_fn: Callable[[], bool] | None = None,
    ) -> None:
        with self._cond:
            rid = f"{kind}-{proc.pid}"
            self._stuck[rid] = StuckProcessRecord(
                resource_id=rid,
                kind=kind,
                pid=proc.pid,
                proc=proc,
                stop_fn=stop_fn,
            )
            self._cond.notify_all()
        self._emit_change()

    def status_snapshot(self) -> dict[str, Any]:
        with self._cond:
            # Sweep any previously stuck processes that have since exited on their own.
            for rid, rec in list(self._stuck.items()):
                if rec.proc.poll() is not None:
                    del self._stuck[rid]
            stuck_list = [
                {"id": rec.resource_id, "kind": rec.kind, "pid": rec.pid}
                for rec in self._stuck.values()
            ]
            has_stuck = bool(stuck_list)
            msg = ""
            if has_stuck:
                pids = ", ".join(str(item["pid"]) for item in stuck_list)
                msg = f"GPU 子进程尚未确认退出（PID: {pids}），新任务已暂停派发。"
            elif self._draining_llm:
                msg = "已取消的本地翻译实例正在后台收尾释放显存。"
            return {
                "busy": self._active_leases > 0,
                "owner": self._active_kind or "",
                "active_leases": self._active_leases,
                "stuck": has_stuck,
                "stuck_processes": stuck_list,
                "draining": self._draining_llm,
                "message": msg,
            }

    def retry_cleanup(self) -> dict[str, Any]:
        with self._cond:
            records = list(self._stuck.values())
        for rec in records:
            stopped = False
            if rec.stop_fn is not None:
                try:
                    stopped = bool(rec.stop_fn())
                except Exception:
                    stopped = False
            if not stopped:
                stopped = terminate_process_tree(rec.proc, timeout_s=4.0)
            if stopped or rec.proc.poll() is not None:
                with self._cond:
                    self._stuck.pop(rec.resource_id, None)
                    self._cond.notify_all()
        snap = self.status_snapshot()
        self._emit_change()
        return snap

    @contextlib.contextmanager
    def lease(
        self,
        kind: str,
        *,
        cancel_event: threading.Event | None = None,
        timeout_s: float = 600.0,
    ) -> Iterator[None]:
        if kind not in ("asr", "llm"):
            raise ValueError(f"Unknown GPU lease kind: {kind!r}")
        other_kind = "llm" if kind == "asr" else "asr"
        deadline = time.monotonic() + max(1.0, float(timeout_s))

        while True:
            evict_hook: Callable[[], bool] | None = None
            with self._cond:
                for rid, rec in list(self._stuck.items()):
                    if rec.proc.poll() is not None:
                        del self._stuck[rid]

                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError("任务已取消")

                if self._stuck:
                    pids = ", ".join(str(r.pid) for r in self._stuck.values())
                    raise AppError(
                        "GPU_CLEANUP_PENDING",
                        f"上一个 GPU 进程（PID: {pids}）尚未释放显存，请点击页面顶部「重试清理」或关闭残留进程后重试。",
                    )

                # Both ASR and local LLM hold exclusive GPU leases (local server shuts down after each job).
                if self._active_leases == 0:
                    if other_kind in self._evict_hooks:
                        evict_hook = self._evict_hooks[other_kind]
                    self._active_kind = kind
                    self._active_leases = 1
                    if evict_hook is None:
                        break
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise AppError(
                            "GPU_WAIT_TIMEOUT",
                            f"等待 GPU 资源超时（{timeout_s:.0f}s），请稍后重试。",
                        )
                    self._cond.wait(timeout=min(0.25, remaining))
                    continue

            if evict_hook is not None:
                ok = False
                try:
                    ok = bool(evict_hook())
                except Exception:
                    logger.warning("Failed evicting idle %s GPU owner", other_kind, exc_info=True)
                if not ok:
                    with self._cond:
                        self._active_leases -= 1
                        if self._active_leases <= 0:
                            self._active_leases = 0
                            self._active_kind = None
                        self._cond.notify_all()
                    raise AppError(
                        "GPU_CLEANUP_PENDING",
                        f"切换 GPU 阶段时未能关闭旧的 {other_kind} 进程，请点击「重试清理」后重试。",
                    )
                break

        try:
            yield
        finally:
            with self._cond:
                self._active_leases = max(0, self._active_leases - 1)
                if self._active_leases == 0:
                    self._active_kind = None
                self._cond.notify_all()
