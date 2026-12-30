"""What the page asks of the desktop: pictures for its background, a reminder, sleep and shutdown."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

PICTURE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp", ".gif"})
MAX_PICTURES = 500


def list_pictures(folder: str) -> list[str]:
    """Names of the pictures directly in the folder, newest first. Empty when it cannot be read."""
    if not folder:
        return []
    try:
        with os.scandir(folder) as entries:
            found = [
                (entry.stat().st_mtime, entry.name)
                for entry in entries
                if Path(entry.name).suffix.lower() in PICTURE_EXTENSIONS and entry.is_file()
            ]
    except OSError:
        return []
    return [name for _, name in sorted(found, reverse=True)[:MAX_PICTURES]]


def find_picture(folder: str, name: str) -> Path | None:
    """The page only names a file. Anything that is not a picture directly in the chosen folder is refused."""
    if not folder or name != os.path.basename(name) or ":" in name or Path(name).suffix.lower() not in PICTURE_EXTENSIONS:
        return None
    path = Path(folder) / name
    # A link in the folder could lead anywhere.
    return path if path.is_file() and path.resolve().parent == Path(folder).resolve() else None


def remind() -> None:
    """Flash the taskbar button of the app's window until it is looked at, with the system's notification sound."""
    if os.name != "nt":
        return
    import ctypes
    import winsound
    from ctypes import wintypes

    class FlashInfo(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("hwnd", wintypes.HWND),
            ("dwFlags", wintypes.DWORD),
            ("uCount", wintypes.UINT),
            ("dwTimeout", wintypes.DWORD),
        ]

    user32 = ctypes.WinDLL("user32")
    own = os.getpid()

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def flash(hwnd: int, _unused: int) -> bool:
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        if pid.value == own and user32.IsWindowVisible(wintypes.HWND(hwnd)):
            # FLASHW_ALL | FLASHW_TIMERNOFG
            info = FlashInfo(ctypes.sizeof(FlashInfo), hwnd, 0x3 | 0xC, 0, 0)
            user32.FlashWindowEx(ctypes.byref(info))
        return True

    user32.EnumWindows(flash, 0)
    winsound.MessageBeep(winsound.MB_ICONASTERISK)


def suspend_computer() -> None:
    if os.name != "nt":
        raise OSError("只有 Windows 桌面版可以让电脑睡眠")
    import ctypes

    # SE_SHUTDOWN_PRIVILEGE has to be switched on before asking for it.
    ctypes.WinDLL("ntdll").RtlAdjustPrivilege(19, True, False, ctypes.byref(ctypes.c_byte()))
    powrprof = ctypes.WinDLL("powrprof", use_last_error=True)
    if not powrprof.SetSuspendState(False, False, False):
        raise ctypes.WinError(ctypes.get_last_error())


def shut_down_computer() -> None:
    """Without /f: a program with unsaved work can still hold it up."""
    if os.name != "nt":
        raise OSError("只有 Windows 桌面版可以关机")
    subprocess.run(["shutdown", "/s", "/t", "0"], check=True, creationflags=subprocess.CREATE_NO_WINDOW)
