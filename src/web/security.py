"""Loopback DNS-rebinding/CSRF middleware, player launch commands, and native file dialogs."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from core.media import AUDIO_EXTENSIONS, INPUT_EXTENSIONS, SUBTITLE_EXTENSIONS, MEDIA_EXTENSIONS, VIDEO_EXTENSIONS

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def extract_hostname(raw_host_or_url: str, *, is_url: bool = False) -> str | None:
    value = (raw_host_or_url or "").strip()
    if not value:
        return None
    if value.lower() == "null":
        return "null"
    if not is_url and any(ch in value for ch in ("@", "/", "?", "#", " ", "\t")):
        return None
    try:
        parsed = urlsplit(value if is_url else f"http://{value}")
    except ValueError:
        return None
    host = (parsed.hostname or "").strip().lower()
    return host or None


def validate_local_request(
    method: str,
    path: str,
    headers: list[tuple[bytes, bytes]],
) -> str | None:
    """Return error reason string if request fails loopback Host/Origin/Sec-Fetch-Site checks."""
    host_values = [v.decode("latin-1").strip() for k, v in headers if k.lower() == b"host"]
    if len(host_values) != 1:
        return "Invalid or duplicate Host header"
    req_host = extract_hostname(host_values[0], is_url=False)
    if req_host not in {"127.0.0.1", "localhost", "::1"}:
        return f"Rejected non-loopback Host header: {host_values[0]}"

    is_api_or_mutating = path.startswith("/api/") or method.upper() not in SAFE_METHODS
    if not is_api_or_mutating:
        return None

    origin_values = [v.decode("latin-1").strip() for k, v in headers if k.lower() == b"origin"]
    for origin in origin_values:
        origin_host = extract_hostname(origin, is_url=True)
        if origin_host not in {"127.0.0.1", "localhost", "::1"}:
            return f"Rejected cross-origin request: {origin}"

    sec_site_values = [
        v.decode("latin-1").strip().lower()
        for k, v in headers
        if k.lower() == b"sec-fetch-site"
    ]
    for site in sec_site_values:
        if site not in {"same-origin", "none"}:
            return f"Rejected Sec-Fetch-Site: {site}"

    return None


class LocalOriginSecurityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Any) -> Response:
        problem = validate_local_request(
            request.method,
            request.url.path,
            list(request.scope.get("headers") or []),
        )
        if problem is not None:
            return JSONResponse({"detail": problem}, status_code=403)
        return await call_next(request)


def build_player_launch_command(
    player_exe: str | None,
    video_path: str,
    subtitle_path: str | None,
) -> list[str] | None:
    exe = (player_exe or "").strip()
    sub = (subtitle_path or "").strip()
    if not exe or not sub:
        return None
    name = Path(exe.replace("\\", "/")).name.lower()
    if name in {"potplayermini64.exe", "potplayermini.exe", "potplayer64.exe", "potplayer.exe"}:
        return [exe, video_path, f"/sub={sub}"]
    if name in {"mpv.exe", "mpv"}:
        return [exe, video_path, f"--sub-file={sub}"]
    if name in {"vlc.exe", "vlc"}:
        return [exe, video_path, f"--sub-file={sub}"]
    if name in {"mpc-hc64.exe", "mpc-hc.exe", "mpc-be64.exe", "mpc-be.exe"}:
        return [exe, video_path, "/sub", sub]
    if name in {"smplayer.exe", "smplayer"}:
        return [exe, video_path, "-sub", sub]
    return None


def _discover_windows_associated_player(ext: str) -> str | None:
    if os.name != "nt":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, ext) as k:
            prog_id, _ = winreg.QueryValueEx(k, "")
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, rf"{prog_id}\shell\open\command") as k:
            cmd_str, _ = winreg.QueryValueEx(k, "")
        cleaned = str(cmd_str).strip()
        if cleaned.startswith('"'):
            end_q = cleaned.find('"', 1)
            if end_q > 1:
                candidate = cleaned[1:end_q]
                if Path(candidate).is_file():
                    return candidate
    except Exception:
        pass
    return None


def open_video_with_subtitle(video_path: Path, subtitle_path: Path | None) -> None:
    vpath = Path(video_path).resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"源文件不存在：{vpath}")
    spath = Path(subtitle_path).resolve() if subtitle_path and Path(subtitle_path).is_file() else None

    if os.name == "nt":
        player = _discover_windows_associated_player(vpath.suffix or ".mp4")
        cmd = build_player_launch_command(player, str(vpath), str(spath) if spath else None)
        if cmd is not None:
            subprocess.Popen(cmd, close_fds=True)
            return
        os.startfile(str(vpath))  # type: ignore[attr-defined]
        return
    subprocess.Popen(["xdg-open", str(vpath)], close_fds=True)


def _normalize_windows_shell_path(target_path: Path | str) -> str:
    """Normalize a Windows path for Shell APIs, stripping `\\\\?\\` / `\\\\?\\UNC\\` prefixes."""
    raw = str(target_path or "").strip().replace("/", "\\")
    if raw.upper().startswith("\\\\?\\UNC\\"):
        raw = "\\\\" + raw[8:]
    elif raw.startswith("\\\\?\\"):
        raw = raw[4:]
    if raw.startswith("\\\\"):
        return os.path.normpath(raw)
    return os.path.normpath(os.path.abspath(os.path.expanduser(raw)))


def _win_select_in_explorer(file_path: str) -> bool:
    """Highlight `file_path` in Explorer via Win32 `SHOpenFolderAndSelectItems`."""
    try:
        import ctypes

        ole32 = ctypes.windll.ole32
        shell32 = ctypes.windll.shell32
        ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        ole32.CoInitializeEx.restype = ctypes.c_long
        ole32.CoUninitialize.argtypes = []
        ole32.CoUninitialize.restype = None
        shell32.ILCreateFromPathW.argtypes = [ctypes.c_wchar_p]
        shell32.ILCreateFromPathW.restype = ctypes.c_void_p
        shell32.ILFree.argtypes = [ctypes.c_void_p]
        shell32.ILFree.restype = None
        shell32.SHOpenFolderAndSelectItems.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        shell32.SHOpenFolderAndSelectItems.restype = ctypes.c_long

        coinit_apartment = 0x2
        hr_init = int(ole32.CoInitializeEx(None, coinit_apartment))
        need_uninit = hr_init in (0, 1)  # S_OK / S_FALSE
        pidl = None
        try:
            pidl = shell32.ILCreateFromPathW(file_path)
            if not pidl:
                return False
            hr = int(shell32.SHOpenFolderAndSelectItems(pidl, 0, None, 0))
            return hr == 0
        finally:
            if pidl:
                shell32.ILFree(pidl)
            if need_uninit:
                ole32.CoUninitialize()
    except Exception:
        return False


def _open_windows_dir(dir_path: Path) -> None:
    if not dir_path.is_dir():
        raise FileNotFoundError(f"目录不存在或无法访问：{dir_path}")
    try:
        os.startfile(str(dir_path))  # type: ignore[attr-defined]
    except OSError as exc:
        raise OSError(f"无法打开目标目录，请检查网络共享或目录权限：{dir_path}") from exc


def reveal_in_folder(target_path: Path) -> None:
    if os.name == "nt":
        clean_str = _normalize_windows_shell_path(target_path)
        clean = Path(clean_str)
        if clean.is_file():
            if _win_select_in_explorer(clean_str):
                return
            _open_windows_dir(clean.parent)
            return
        if clean.is_dir():
            _open_windows_dir(clean)
            return
        _open_windows_dir(clean.parent)
        return
    resolved = Path(target_path).expanduser().resolve()
    folder = resolved if resolved.is_dir() else resolved.parent
    if not folder.is_dir():
        raise FileNotFoundError(f"目录不存在：{resolved}")
    subprocess.Popen(["xdg-open", str(folder)], close_fds=True)


MAX_BATCH_VIDEO_PATHS = 2000
MAX_FOLDER_SCAN_DEPTH = 8


def scan_video_folder_with_status(
    folder: Path,
    *,
    max_depth: int = MAX_FOLDER_SCAN_DEPTH,
    limit: int = MAX_BATCH_VIDEO_PATHS,
) -> tuple[list[str], bool]:
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"文件夹不存在：{root}")
    eff_limit = max(1, int(limit))
    found: list[Path] = []
    documents: list[Path] = []
    truncated = False

    def _walk(curr: Path, depth: int) -> None:
        nonlocal truncated
        if depth > max_depth or truncated:
            return
        try:
            entries = sorted(curr.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        video_stems = {
            e.stem.lower()
            for e in entries
            if not e.name.startswith(".") and e.is_file() and e.suffix.lower() in VIDEO_EXTENSIONS
        }
        for entry in entries:
            if truncated:
                return
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                if entry.name.upper() in {"BACKUP", "CLIPINF", "PLAYLIST", "META", "AUXDATA", "译文"}:
                    continue
                _walk(entry, depth + 1)
            elif entry.is_file() and entry.suffix.lower() in MEDIA_EXTENSIONS:
                if entry.suffix.lower() in AUDIO_EXTENSIONS and entry.stem.lower() in video_stems:
                    continue
                if len(found) >= eff_limit:
                    truncated = True
                    return
                found.append(entry.resolve())
            elif entry.is_file() and entry.suffix.lower() in SUBTITLE_EXTENSIONS - {".json", ".csv"}:
                if len(documents) <= eff_limit:
                    documents.append(entry.resolve())

    _walk(root, 0)
    return ([str(p) for p in (found or documents[:eff_limit])], truncated or (not found and len(documents) > eff_limit))


# Explorer remembers the last folder per id, so choosing where to save does not move where files are picked from.
SOURCE_DIALOG_ID = "5d7458fe-3288-4e91-b439-704160046ea4"
TARGET_DIALOG_ID = "a9449332-c502-443c-99dd-6fe703d50dab"
PICTURE_DIALOG_ID = "b1f0c0de-6d0b-4e0e-9a57-3c1d7be2f845"


def _win_open_dialog(title: str, dialog_id: str, file_types: list[tuple[str, str]] | None = None) -> list[str]:
    """Explorer's own dialog via Win32 `IFileOpenDialog`: several files, or one folder without `file_types`.

    It belongs to the window that was just clicked and opens in front of it. Cancelling returns [].
    """
    import ctypes
    from ctypes import POINTER, byref, c_void_p, c_wchar_p, wintypes
    from uuid import UUID

    class FilterSpec(ctypes.Structure):
        _fields_ = [("name", c_wchar_p), ("spec", c_wchar_p)]

    def guid(text: str) -> Any:
        return ctypes.create_string_buffer(UUID(text).bytes_le, 16)

    def method(slot: int, *argtypes: Any) -> Any:
        """COM method by its position in the interface, see ShObjIdl_core.h. Raises OSError on failure."""
        return ctypes.WINFUNCTYPE(ctypes.HRESULT, *argtypes)(slot, "method")

    release = ctypes.WINFUNCTYPE(wintypes.ULONG)(2, "Release")
    ole32 = ctypes.OleDLL("ole32")
    ole32.CoTaskMemFree.argtypes, ole32.CoTaskMemFree.restype = [c_void_p], None
    ole32.CoUninitialize.restype = None
    user32 = ctypes.WinDLL("user32")
    user32.GetForegroundWindow.restype = wintypes.HWND

    paths: list[str] = []
    ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED
    try:
        dialog = c_void_p()
        ole32.CoCreateInstance(
            guid("DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7"),  # CLSID_FileOpenDialog
            None,
            0x1,  # CLSCTX_INPROC_SERVER
            guid("D57C7288-D4AD-4768-BE02-9D969532D960"),  # IID_IFileOpenDialog
            byref(dialog),
        )
        try:
            method(24, c_void_p)(dialog, guid(dialog_id))  # SetClientGuid
            method(17, c_wchar_p)(dialog, title)  # SetTitle
            options = wintypes.DWORD()
            method(10, POINTER(wintypes.DWORD))(dialog, byref(options))  # GetOptions
            options.value |= 0x40  # FOS_FORCEFILESYSTEM
            if file_types:
                options.value |= 0x200  # FOS_ALLOWMULTISELECT
                specs = (FilterSpec * len(file_types))(*file_types)
                method(4, wintypes.UINT, POINTER(FilterSpec))(dialog, len(specs), specs)  # SetFileTypes
            else:
                options.value |= 0x20  # FOS_PICKFOLDERS
            method(9, wintypes.DWORD)(dialog, options)  # SetOptions
            # The owner is the app's window, or a browser that shows the page and would otherwise cover the dialog.
            method(3, wintypes.HWND)(dialog, user32.GetForegroundWindow())  # Show
            items, count = c_void_p(), wintypes.DWORD()
            method(27, POINTER(c_void_p))(dialog, byref(items))  # GetResults
            method(7, POINTER(wintypes.DWORD))(items, byref(count))  # IShellItemArray::GetCount
            for index in range(count.value):
                item, path = c_void_p(), c_wchar_p()
                method(8, wintypes.DWORD, POINTER(c_void_p))(items, index, byref(item))  # GetItemAt
                # IShellItem::GetDisplayName with SIGDN_FILESYSPATH
                method(5, wintypes.DWORD, POINTER(c_wchar_p))(item, 0x80058000, byref(path))
                paths.append(str(path.value))
                ole32.CoTaskMemFree(path)
                release(item)
            release(items)
        finally:
            release(dialog)
    except OSError as exc:
        if exc.winerror != -2147023673:  # HRESULT_FROM_WIN32(ERROR_CANCELLED)
            raise
    finally:
        ole32.CoUninitialize()
    return paths


def pick_native_videos() -> list[str]:
    if os.name != "nt":
        return []
    kinds = [
        ("音视频、字幕与文档", INPUT_EXTENSIONS),
        ("视频文件", VIDEO_EXTENSIONS),
        ("音频文件", AUDIO_EXTENSIONS),
        ("日文字幕与文本", SUBTITLE_EXTENSIONS),
    ]
    file_types = [(name, ";".join(f"*{e}" for e in sorted(exts))) for name, exts in kinds]
    picked = _win_open_dialog("选择视频、音频、日文字幕或文档", SOURCE_DIALOG_ID, [*file_types, ("所有文件", "*.*")])
    # Let the API report overflow instead of silently trimming the native selection.
    return resolve_dropped_video_paths_with_status(picked, limit=MAX_BATCH_VIDEO_PATHS + 1)[0]


def pick_native_directory(title: str = "选择文件夹", dialog_id: str = TARGET_DIALOG_ID) -> str:
    if os.name != "nt":
        return ""
    picked = _win_open_dialog(title, dialog_id)
    return str(Path(picked[0]).resolve()) if picked else ""


def pick_native_folder_with_status(
    *,
    max_depth: int = MAX_FOLDER_SCAN_DEPTH,
    limit: int = MAX_BATCH_VIDEO_PATHS,
) -> tuple[list[str], bool]:
    selected = pick_native_directory("选择文件夹（优先音视频，其次字幕、TXT、EPUB 和 PDF）", SOURCE_DIALOG_ID)
    if not selected:
        return ([], False)
    return scan_video_folder_with_status(Path(selected), max_depth=max_depth, limit=limit)


def resolve_dropped_video_paths(raw_paths: list[str]) -> list[str]:
    return resolve_dropped_video_paths_with_status(raw_paths)[0]


def resolve_dropped_video_paths_with_status(
    raw_paths: list[str],
    *,
    max_depth: int = MAX_FOLDER_SCAN_DEPTH,
    limit: int = MAX_BATCH_VIDEO_PATHS,
) -> tuple[list[str], bool]:
    """Expand supported files and folders into unique paths and report truncation."""
    eff_limit = max(1, int(limit))
    found: list[str] = []
    seen: set[str] = set()
    truncated = False
    for raw in raw_paths:
        text = str(raw or "").strip()
        if not text:
            continue
        try:
            p = Path(text).expanduser().resolve()
        except OSError:
            continue
        if p.is_dir():
            candidates, folder_truncated = scan_video_folder_with_status(
                p,
                max_depth=max_depth,
                limit=eff_limit,
            )
            if folder_truncated:
                truncated = True
        elif p.is_file() and p.suffix.lower() in INPUT_EXTENSIONS:
            candidates = [str(p)]
        else:
            continue
        for item in candidates:
            key = item.lower()
            if key in seen:
                continue
            if len(found) >= eff_limit:
                truncated = True
                break
            seen.add(key)
            found.append(item)
        if truncated and len(found) >= eff_limit:
            break
    return (found, truncated)
