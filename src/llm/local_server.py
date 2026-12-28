"""Managed local `llama-server` lifecycle coordinated with `GpuCoordinator`."""

from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from core.errors import AppError, FatalCudaError, JobCancelledError, format_exit_code
from core.gpu import (
    GpuCoordinator,
    GpuDeviceInfo,
    allow_all_vulkan_discrete_devices,
    ggml_device_to_gpu_info,
    resolve_gpu_backend_preference,
    terminate_process_tree,
)
from core.hub import (
    REQUIRED_BASE_GGML_DLLS,
    REQUIRED_CUDA_BACKEND_DLL,
    REQUIRED_VULKAN_DLL,
    ensure_llama_runtime,
    probe_ggml_discrete_gpus,
    resolve_gguf_files,
    runtime_spec_for_backend,
)
from core.paths import WorkspacePaths, no_window_kwargs as _no_window_kwargs
from core.settings import ConfigSnapshot
from llm.vram import LlamaVramPlan, plan_llama_vram

logger = logging.getLogger(__name__)


def _pick_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _is_vulkan_server(server_exe: Path) -> bool:
    """Return True if `server_exe` runs against the managed/local Vulkan backend."""
    rt_dir = server_exe.parent
    meta_file = rt_dir / "install-meta.json"
    if meta_file.is_file():
        try:
            loaded = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta_backend = str(loaded.get("backend") or "").strip().lower()
                if meta_backend == "vulkan":
                    return True
                if meta_backend == "cuda":
                    return False
        except (OSError, ValueError):
            pass
    return (rt_dir / REQUIRED_VULKAN_DLL).is_file() and not (
        rt_dir / REQUIRED_CUDA_BACKEND_DLL
    ).is_file()


def _has_ggml_shared_libs(runtime_dir: Path) -> bool:
    if os.name == "nt":
        return all((runtime_dir / dll).is_file() for dll in REQUIRED_BASE_GGML_DLLS)
    return any((runtime_dir / name).is_file() for name in ("libllama.so", "libllama.dylib"))


def _resolve_live_vulkan_gpu(server_exe: Path, snapshot: ConfigSnapshot) -> GpuDeviceInfo:
    """Resolve the active discrete Vulkan GPU via live ggml probe so server and VRAM planner share one device."""
    rt_dir = server_exe.parent
    if not _has_ggml_shared_libs(rt_dir):
        raise FatalCudaError(
            f"本地 Vulkan 推理运行库缺少必要的 ggml 共享库（{rt_dir}），无法完成独立显卡验证（已禁用 CPU 回退），请重新准备运行库。"
        )
    allow_non_amd = allow_all_vulkan_discrete_devices(snapshot)
    discrete_devs, _primary_dev = probe_ggml_discrete_gpus(
        rt_dir,
        backend="vulkan",
        allow_non_amd_vulkan=allow_non_amd,
    )
    if not discrete_devs:
        raise FatalCudaError(
            "未检测到可用的 Vulkan 独立显卡（已禁用核显与 CPU 回退），请检查显卡与驱动。"
        )
    return ggml_device_to_gpu_info(discrete_devs[0], index=0)


@dataclass(frozen=True)
class LocalServerEndpoint:
    base_url: str
    model_path: Path
    plan: LlamaVramPlan


class LlamaServerManager:
    """Starts, shares, retires, and stops the managed local CUDA/Vulkan `llama-server`."""

    def __init__(self, paths: WorkspacePaths, gpu: GpuCoordinator) -> None:
        self.paths = paths
        self.gpu = gpu
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._endpoint: LocalServerEndpoint | None = None
        self._config_key: tuple[Any, ...] | None = None
        self._retiring: bool = False
        self.gpu.register_evict_hook("llm", self.shutdown)

    def mark_retiring_after_cancel(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._retiring = True
                self.gpu.set_llm_draining(True)

    def shutdown(self) -> bool:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._endpoint = None
            self._config_key = None
            self._retiring = False
        if proc is None or proc.poll() is not None:
            self.gpu.set_llm_draining(False)
            return True

        stopped = terminate_process_tree(proc, timeout_s=6.0)
        if not stopped and proc.poll() is None:
            self.gpu.record_stuck_process("llm", proc)
            return False
        self.gpu.set_llm_draining(False)
        return True

    def ensure_running(
        self,
        snapshot: ConfigSnapshot,
        *,
        cancel_event: threading.Event | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> LocalServerEndpoint:
        """Resolve runtime & GGUF weights and return a healthy local `llama-server` endpoint."""
        runtime_dir = ensure_llama_runtime(
            self.paths,
            snapshot,
            require_ggml_dlls=False,
            cancel_event=cancel_event,
            on_status=on_status,
        )
        server_name = "llama-server.exe" if os.name == "nt" else "llama-server"
        explicit_srv = snapshot.raw("LLAMACPP_SERVER_PATH", "").strip()
        if explicit_srv and Path(explicit_srv).expanduser().is_file():
            server_exe = Path(explicit_srv).expanduser().resolve()
        else:
            server_exe = (runtime_dir / server_name).resolve()
        if not server_exe.is_file():
            raise AppError("LLAMACPP_MISSING", f"未找到 llama-server 可执行文件：{server_exe}")

        (model_path,) = resolve_gguf_files(
            self.paths,
            snapshot,
            str(snapshot.get("LOCAL_TRANSLATION_MODEL_REPO")),
            (str(snapshot.get("LOCAL_TRANSLATION_MODEL_FILE")),),
            (snapshot.raw("LOCAL_TRANSLATION_GGUF_PATH"),),
            file_labels=("本地翻译模型",),
            cancel_event=cancel_event,
            on_status=on_status,
        )

        is_vulkan = _is_vulkan_server(server_exe)
        backend_pref = resolve_gpu_backend_preference(snapshot)

        desired_key = (
            str(server_exe),
            str(model_path),
            snapshot.get("LOCAL_TRANSLATION_CTX_SIZE"),
            snapshot.get("LOCAL_TRANSLATION_PARALLEL"),
            snapshot.get("LOCAL_TRANSLATION_N_GPU_LAYERS"),
            int(snapshot.get("LOCAL_TRANSLATION_BATCH_SIZE", 12)) <= 1,
            is_vulkan,
            backend_pref,
        )

        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and not self._retiring
                and self._endpoint is not None
                and self._config_key == desired_key
            ):
                return self._endpoint

        if not self.shutdown():
            raise AppError(
                "GPU_CLEANUP_PENDING",
                "旧的本地翻译服务尚未退出，请点击顶部「重试清理」后再试。",
            )

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已取消")

        live_vk_gpu = _resolve_live_vulkan_gpu(server_exe, snapshot) if is_vulkan else None
        plan = plan_llama_vram(
            model_path,
            snapshot,
            device=live_vk_gpu if (live_vk_gpu is not None and live_vk_gpu.total_mb > 0) else None,
        )
        spec = runtime_spec_for_backend("vulkan" if is_vulkan else "cuda")
        port = _pick_ephemeral_port()
        ngl = int(snapshot.get("LOCAL_TRANSLATION_N_GPU_LAYERS", 999))

        cmd = [
            str(server_exe),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-m",
            str(model_path),
            *([] if plan.auto_fit else ["-ngl", str(ngl)]),
            "-c",
            str(plan.total_ctx),
            "-np",
            str(plan.parallel),
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--kv-unified",
            "--no-webui",
        ]
        if spec.server_args:
            cmd.extend(spec.server_args)
        if live_vk_gpu is not None and live_vk_gpu.runtime_name:
            cmd.extend(["-dev", live_vk_gpu.runtime_name])
        elif not is_vulkan and plan.gpu_index > 0:
            cmd.extend(["-dev", f"CUDA{plan.gpu_index}"])

        env = dict(os.environ)
        env["LLAMA_ARG_FIT"] = "on" if plan.auto_fit else "off"
        if plan.auto_fit and on_status:
            on_status("Sakura 可用显存有限，自动调整 GPU 层数，部分权重可能使用系统内存。")
        env["PATH"] = str(server_exe.parent) + os.pathsep + env.get("PATH", "")
        if not is_vulkan and plan.gpu_index > 0:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

        if on_status is not None:
            on_status("正在加载本地翻译模型，请稍候...")

        self.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.paths.logs_dir / "llamacpp_server.log"
        log_fh = log_path.open("a", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=log_fh,
                text=True,
                encoding="utf-8",
                env=env,
                **_no_window_kwargs(),
            )
        finally:
            log_fh.close()

        base_url = f"http://127.0.0.1:{port}"
        startup_timeout = float(snapshot.get("LOCAL_TRANSLATION_STARTUP_TIMEOUT_S", 300.0))
        deadline = time.monotonic() + startup_timeout

        try:
            with httpx.Client(timeout=2.0, trust_env=False) as client:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise JobCancelledError("任务已取消")
                    rc = proc.poll()
                    if rc is not None:
                        raise FatalCudaError(
                            f"本地翻译引擎启动失败（退出码 {format_exit_code(rc)}），请检查显存占用与 logs/llamacpp_server.log。"
                        )
                    if time.monotonic() >= deadline:
                        raise AppError(
                            "LLAMACPP_STARTUP_TIMEOUT",
                            f"本地翻译引擎加载超时（>{startup_timeout:.0f}s）。",
                        )
                    try:
                        resp = client.get(f"{base_url}/health")
                        if resp.status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.25)
        except BaseException:
            terminate_process_tree(proc, timeout_s=5.0)
            raise

        endpoint = LocalServerEndpoint(
            base_url=base_url,
            model_path=model_path,
            plan=plan,
        )
        with self._lock:
            self._proc = proc
            self._endpoint = endpoint
            self._config_key = desired_key
            self._retiring = False
            self.gpu.set_llm_draining(False)
        if on_status is not None:
            on_status(f"本地翻译服务已就绪（{plan.parallel} 并发槽位）")
        return endpoint
