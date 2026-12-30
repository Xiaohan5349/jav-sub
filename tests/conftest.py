"""Global test isolation: every test runs inside its own temporary workspace root."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


from core.settings import SETTINGS_SPECS


@pytest.fixture(autouse=True)
def _isolated_workspace_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    ws_root = tmp_path / "workspace"
    ws_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("JAV_SUB_ROOT", str(ws_root))
    for key in (
        *(spec.key for spec in SETTINGS_SPECS),
        "OPENAI_API_KEY",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "JAV_SUB_CLI_PROXY",
        "JAV_SUB_RELEASE_API_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    # Remove any ambient project keys so tests start from clean defaults unless overridden.
    for key in list(os.environ.keys()):
        if key.startswith(
            ("ASR_", "AUDIO_", "GPU_", "LLAMACPP_", "LOCAL_TRANSLATION_", "SUBTITLE_", "PROXY_", "TRANSLATION_")
        ):
            monkeypatch.delenv(key, raising=False)
    return ws_root


@pytest.fixture(autouse=True)
def _quiet_desktop(monkeypatch: pytest.MonkeyPatch) -> None:
    """The page asks for these when a queue ends: no test may beep, or put the computer to sleep or switch it off."""
    for name in ("remind", "suspend_computer", "shut_down_computer"):
        monkeypatch.setattr(f"web.app.{name}", lambda: None)
