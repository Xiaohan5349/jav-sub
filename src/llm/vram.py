"""GGUF header inspection and adaptive VRAM slot/context planner for llama-server."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

from core.errors import FatalCudaError
from core.gpu import (
    GpuDeviceInfo,
    _legacy_nvidia_as_vulkan,
    probe_amd_gpus,
    probe_nvidia_gpus,
    probe_vulkan_gpus,
    resolve_gpu_backend_preference,
    supports_cuda13,
    vulkan_device_rank,
)
from core.settings import ConfigSnapshot

_GGUF_MAGIC = b"GGUF"
_Q8_0_BYTES_PER_ELEM = 34.0 / 32.0
_BASE_OVERHEAD_MIB = 280.0
_EXTRA_SLOT_OVERHEAD_MIB = 32.0
_MIN_FREE_RESERVE_MIB = 512.0
_MIN_TOTAL_RESERVE_MIB = 2176.0
_DEFAULT_LOCAL_CTX_BATCH = 2048
_DEFAULT_LOCAL_CTX_SINGLE = 1024
_MAX_AUTO_PARALLEL = 8


@dataclass(frozen=True)
class GgufGeometry:
    weights_mib: float
    n_layer: int
    n_head_kv: int
    head_dim_k: int
    head_dim_v: int
    sakura: bool = False


DEFAULT_HYMT3_GEOMETRY = GgufGeometry(
    weights_mib=4907.2,
    n_layer=32,
    n_head_kv=8,
    head_dim_k=128,
    head_dim_v=128,
)


@dataclass(frozen=True)
class LlamaVramPlan:
    ctx_per_slot: int
    parallel: int
    total_ctx: int
    estimated_vram_mib: float
    gpu_index: int = 0
    auto_fit: bool = False


_SCALAR_SIZES: dict[int, str] = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}


def _skip_or_read(fh, vtype: int, keep: bool):
    fmt = _SCALAR_SIZES.get(vtype)
    if fmt is not None:
        raw = fh.read(struct.calcsize(fmt))
        return struct.unpack(fmt, raw)[0] if keep and len(raw) == struct.calcsize(fmt) else None
    if vtype == 8:
        slen = struct.unpack("<Q", fh.read(8))[0]
        data = fh.read(slen)
        return data.decode("utf-8", errors="replace") if keep else None
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", fh.read(12))
        elem_fmt = _SCALAR_SIZES.get(elem_type)
        if elem_fmt is not None:
            fh.seek(struct.calcsize(elem_fmt) * count, 1)
        else:
            for _ in range(count):
                _skip_or_read(fh, elem_type, False)
        return None
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def inspect_gguf_geometry(gguf_path: Path) -> GgufGeometry:
    try:
        weights_mib = gguf_path.stat().st_size / (1024.0 * 1024.0)
        with gguf_path.open("rb") as fh:
            if fh.read(4) != _GGUF_MAGIC:
                return DEFAULT_HYMT3_GEOMETRY
            version = struct.unpack("<I", fh.read(4))[0]
            if version not in (2, 3):
                return DEFAULT_HYMT3_GEOMETRY
            _n_tensors, n_kv = struct.unpack("<QQ", fh.read(16))
            wanted_suffixes = (
                ".block_count",
                ".attention.head_count_kv",
                ".attention.head_count",
                ".attention.key_length",
                ".attention.value_length",
                ".embedding_length",
            )
            identity = {}
            found: dict[str, int] = {}
            for _ in range(min(n_kv, 4096)):
                klen = struct.unpack("<Q", fh.read(8))[0]
                key = fh.read(klen).decode("utf-8", errors="replace")
                vtype = struct.unpack("<I", fh.read(4))[0]
                keep = key.endswith(wanted_suffixes) or key in ("general.name", "general.version")
                val = _skip_or_read(fh, vtype, keep)
                if keep and isinstance(val, str):
                    identity[key] = val.lower()
                if keep and isinstance(val, int):
                    for suf in wanted_suffixes:
                        if key.endswith(suf):
                            found[suf] = val
            n_layer = found.get(".block_count", 32)
            n_head = found.get(".attention.head_count", 32)
            n_head_kv = found.get(".attention.head_count_kv", 8)
            n_embd = found.get(".embedding_length", 4096)
            default_hd = max(64, n_embd // max(1, n_head))
            hd_k = found.get(".attention.key_length", default_hd)
            hd_v = found.get(".attention.value_length", default_hd)
            return GgufGeometry(
                weights_mib=weights_mib,
                n_layer=n_layer,
                n_head_kv=n_head_kv,
                head_dim_k=hd_k,
                head_dim_v=hd_v,
                sakura=identity.get("general.name") == "sakura-14b-qwen3"
                and identity.get("general.version", "").lstrip("v").startswith("2."),
            )
    except Exception:
        return DEFAULT_HYMT3_GEOMETRY


def estimate_slot_kv_mib(geom: GgufGeometry, ctx_per_slot: int) -> float:
    kv_elems = geom.n_layer * geom.n_head_kv * (geom.head_dim_k + geom.head_dim_v) * max(512, ctx_per_slot)
    return (kv_elems * _Q8_0_BYTES_PER_ELEM) / (1024.0 * 1024.0)


def estimate_vram_mib(geom: GgufGeometry, parallel: int, ctx_per_slot: int) -> float:
    par = max(1, parallel)
    kv_mib = estimate_slot_kv_mib(geom, ctx_per_slot) * par
    overhead = _BASE_OVERHEAD_MIB + max(0, par - 1) * _EXTRA_SLOT_OVERHEAD_MIB
    return round(geom.weights_mib + kv_mib + overhead, 1)


def _probe_planner_gpus(snapshot: ConfigSnapshot) -> list[GpuDeviceInfo]:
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
    amd = probe_amd_gpus()
    vk = probe_vulkan_gpus(include_non_amd=False)
    if not amd:
        return vk
    if not vk:
        return amd
    merged: dict[tuple[str, int], GpuDeviceInfo] = {(g.name, g.total_mb): g for g in vk}
    for g in amd:
        merged[(g.name, g.total_mb)] = g
    return sorted(
        merged.values(),
        key=lambda g: vulkan_device_rank(
            g.total_mb, 2 if g.vendor == "amd" else (1 if g.vendor == "intel" else 0)
        ),
        reverse=True,
    )


def plan_llama_vram(
    gguf_path: Path,
    snapshot: ConfigSnapshot,
    *,
    device: GpuDeviceInfo | None = None,
) -> LlamaVramPlan:
    geom = inspect_gguf_geometry(gguf_path)
    cfg_ctx = snapshot.get("LOCAL_TRANSLATION_CTX_SIZE", "auto")
    cfg_par = snapshot.get("LOCAL_TRANSLATION_PARALLEL", "auto")
    if geom.sakura and cfg_par == "auto":
        cfg_par = 1
    batch_size = int(snapshot.get("LOCAL_TRANSLATION_BATCH_SIZE", 12))

    if device is not None:
        gpu = device
    else:
        gpus = _probe_planner_gpus(snapshot)
        if not gpus:
            raise FatalCudaError(
                "未检测到可用的 NVIDIA (CUDA) 或 AMD / Intel (Vulkan) 独立显卡，无法启动本地翻译服务。"
            )
        gpu = gpus[0]
        if (
            resolve_gpu_backend_preference(snapshot) == "cuda"
            and gpu.backend == "cuda"
            and not supports_cuda13(gpu)
        ):
            cap_label = gpu.compute_cap or "未知"
            raise FatalCudaError(
                f"显卡 {gpu.name}（计算能力 {cap_label}）不支持 CUDA 13；"
                "请将 GPU_BACKEND 设为 auto 或 vulkan 以自动使用 Vulkan 后端。"
            )

    if isinstance(cfg_ctx, int) and isinstance(cfg_par, int):
        est = estimate_vram_mib(geom, cfg_par, cfg_ctx)
        return LlamaVramPlan(
            ctx_per_slot=cfg_ctx,
            parallel=cfg_par,
            total_ctx=cfg_ctx * cfg_par,
            estimated_vram_mib=est,
            gpu_index=int(gpu.index),
        )

    ctx_s = (
        cfg_ctx
        if isinstance(cfg_ctx, int)
        else (_DEFAULT_LOCAL_CTX_SINGLE if batch_size <= 1 else _DEFAULT_LOCAL_CTX_BATCH)
    )
    is_vulkan = gpu.backend == "vulkan"
    if is_vulkan:
        free_budget = float(gpu.free_mb)
    else:
        free_budget = float(gpu.free_mb) - max(_MIN_FREE_RESERVE_MIB, gpu.total_mb * 0.06)
    admissible_free = float(gpu.free_mb)
    total_budget = float(gpu.total_mb) - max(_MIN_TOTAL_RESERVE_MIB, gpu.total_mb * 0.12)
    effective_budget = min(free_budget, total_budget)

    if isinstance(cfg_par, int):
        par = max(1, cfg_par)
    else:
        slot_cost = estimate_slot_kv_mib(geom, ctx_s) + _EXTRA_SLOT_OVERHEAD_MIB
        avail_for_slots = effective_budget - (
            geom.weights_mib + _BASE_OVERHEAD_MIB - _EXTRA_SLOT_OVERHEAD_MIB
        )
        raw_par = int(avail_for_slots // slot_cost) if slot_cost > 0 else 1
        par = max(1, min(_MAX_AUTO_PARALLEL, raw_par))

    needed = estimate_vram_mib(geom, par, ctx_s)
    auto_fit = (
        geom.sakura and not is_vulkan and par == 1
        and snapshot.get("LOCAL_TRANSLATION_PARALLEL", "auto") == "auto"
        and int(snapshot.get("LOCAL_TRANSLATION_N_GPU_LAYERS", 999)) == 999
        and effective_budget < needed <= gpu.total_mb
        and admissible_free >= 0.8 * needed
    )
    if not auto_fit and admissible_free < needed - 128.0:
        raise FatalCudaError(
            f"显卡当前可用显存不足以运行本地模型 {gguf_path.name}（可用 {gpu.free_mb} MiB，最低需约 {needed:.0f} MiB），"
            "请关闭其他占用显存的程序，或改用 API 翻译 / 仅日文模式。"
        )

    return LlamaVramPlan(
        ctx_per_slot=ctx_s,
        parallel=par,
        total_ctx=par * ctx_s,
        estimated_vram_mib=needed,
        auto_fit=auto_fit,
        gpu_index=int(gpu.index),
    )
