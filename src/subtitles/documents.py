"""Import text documents without passing structural markup to the translation model."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

from core.errors import AppError
from subtitles.ja_style import strip_subtitle_punctuation
from subtitles.srt import decode_text

_ASS_TAG = re.compile(r"\{[^{}]*\}|\\[Nnh]")
_VTT_TAG = re.compile(r"<[^>\n]+>|\n")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\ufffe\uffff]")
_VTT_TIME = r"(?:\d{2,}:)?[0-5]\d:[0-5]\d\.\d{3}"
_ASS_TIME = r"\d+:[0-5]\d:[0-5]\d\.\d{1,3}"


def _seconds(value: str) -> float:
    parts = value.split(":")
    return (int(parts[0]) * 3600 if len(parts) == 3 else 0) + int(parts[-2]) * 60 + float(parts[-1])


def _ass(lines: list[str]):
    events = False
    fields = []
    for i, line in enumerate(lines):
        if line.strip().startswith("["):
            events = line.strip().lower() == "[events]"
            fields = ["layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text"]
        if not events:
            continue
        key, _, data = line.partition(":")
        if key.strip().lower() == "format":
            fields = [s.strip().lower() for s in data.split(",")]
        elif key.strip().lower() == "dialogue":
            values = data.split(",", len(fields) - 1)
            row = dict(zip(fields, values))
            if (
                fields[-1] != "text"
                or len(values) != len(fields)
                or not all(re.fullmatch(_ASS_TIME, row.get(k, "").strip()) for k in ("start", "end"))
            ):
                raise AppError("INVALID_SRT", f"第 {i + 1} 行 ASS/SSA 对白字段或时间格式错误。")
            text = values[-1]
            if any(re.search(r"\\p[1-9]", tag) for tag in _ASS_TAG.findall(text)):
                continue  # Vector drawings are not dialogue.
            yield (
                i,
                i + 1,
                line[: len(line) - len(text)],
                text,
                _seconds(row["start"]),
                _seconds(row["end"]),
                row.get("name", "").strip(),
            )


def _vtt(lines: list[str]):
    if not re.fullmatch(r"WEBVTT(?:[ \t].*)?", lines[0]):
        raise AppError("INVALID_SRT", "缺少 WebVTT 文件头。")
    i = 0
    while i < len(lines):
        start = i
        while i < len(lines) and lines[i].strip():
            i += 1
        stop = i
        i += 1
        if start == stop:
            continue
        if start == 0:
            if any("-->" in line for line in lines[:stop]):
                raise AppError("INVALID_SRT", "WebVTT 文件头后需要空行。")
            continue
        if re.match(r"^(?:NOTE(?:[ \t]|$)|(?:STYLE|REGION)$)", lines[start]):
            continue
        if "-->" not in lines[start]:
            start += 1  # Optional cue identifier.
        match = (
            re.fullmatch(rf"\s*({_VTT_TIME})\s+-->\s+({_VTT_TIME})(?:\s+.*)?", lines[start]) if start < stop else None
        )
        if not match or any("-->" in s for s in lines[start + 1 : stop]):
            raise AppError("INVALID_SRT", f"第 {start + 1} 行附近 WebVTT 时间轴或分隔符错误。")
        yield start + 1, stop, "", "\n".join(lines[start + 1 : stop]), _seconds(match[1]), _seconds(match[2]), ""


def _chunks(text: str):
    # A novel may have an entire chapter on a single physical line.
    start = 0
    while len(text) - start > 360:
        end = max(text.rfind(c, start, start + 360) for c in "。！？!?、， ") + 1
        if end < start + 120:
            end = start + 360
        if text[start:end].strip():
            yield text[start:end]
        start = end
    if text[start:].strip():
        yield text[start:]


def load_document(
    path: Path, *, fields="", ocr="auto", models_dir=Path("models"), cancel=None, progress=None, log=None,
    ocr_cache=None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ext = path.suffix.lower()
    if ext in {".json", ".csv", ".epub", ".pdf"}:
        data = path.read_bytes()
        if ext == ".epub":
            from subtitles.epub import read_book

            parts, layout = read_book(data)
        elif ext == ".pdf":
            from subtitles.pdf import read_pdf

            parts, layout = read_pdf(data, ocr, models_dir, cancel, progress, log, ocr_cache)
        else:
            from subtitles.structured import read_table

            parts, layout = read_table(ext, decode_text(data, path.name), fields)
        cues, spans = [], []
        for i, raw in enumerate(parts):
            start = len(cues)
            if not any(c.isalpha() for c in raw):
                spans.append([start, start, raw, ""])  # Numbers and symbols stay as they are.
                continue
            for chunk in _chunks(raw.strip()):
                cues.append(dict(id=len(cues), start=i, end=i + 1, speaker="", text=chunk.strip(),
                                 continues_from_previous=False, continues_into_next=False))
            spans.append([start, len(cues), raw[:len(raw) - len(raw.lstrip())], raw[len(raw.rstrip()):]])
        if not cues:
            raise AppError("INVALID_DOCUMENT", f"没有找到可翻译的正文：{path.name}")
        return cues, {**layout, "ext": ext, "spans": spans}
    content = decode_text(path.read_bytes(), path.name)
    if "\x00" in content:
        raise AppError("INVALID_SRT", "请使用纯文本文件。")
    newline = "\r\n" if "\r\n" in content else "\r" if "\r" in content else "\n"
    lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cues = []
    slots = []
    if ext == ".txt":
        blocks = ((i, i + 1, "", line, i, i + 1, "") for i, line in enumerate(lines))
    elif ext == ".vtt":
        blocks = _vtt(lines)
    else:
        blocks = _ass(lines)
    for first, stop, prefix, raw, start, end, speaker in blocks:
        if end < start:
            raise AppError("INVALID_SRT", f"第 {first + 1} 行结束时间早于开始时间。")
        if ext == ".txt":
            text = raw
        elif ext == ".vtt":
            text = html.unescape(_VTT_TAG.sub(lambda m: "\n" if m[0] == "\n" else "", raw))
        else:
            text = _ASS_TAG.sub(lambda m: "" if m[0].startswith("{") else " " if m[0] == r"\h" else "\n", raw)
        if not text.strip():
            continue
        offset = len(cues)
        chunks = _chunks(text.strip()) if ext == ".txt" else [text.strip()]
        for chunk in chunks:
            cues.append(
                dict(
                    id=len(cues),
                    start=start,
                    end=end,
                    speaker=speaker,
                    text=chunk.strip(),
                    continues_from_previous=False,
                    continues_into_next=False,
                )
            )
        slots.append([first, stop, len(prefix), offset, len(cues)])
    if not cues:
        raise AppError("INVALID_SRT", f"没有找到可翻译的文本：{path.name}")
    # Keep the source layout inside the verified archive for offline re-export and retranslation.
    return cues, {"ext": ext, "newline": newline, "lines": lines, "slots": slots}


def _styled(raw: str, translated: str, ext: str, strip: bool) -> str:
    """Anchor leading/trailing tags exactly and internal tags proportionally to visible text."""
    tags = _VTT_TAG if ext == ".vtt" else _ASS_TAG
    parts = tags.split(raw)
    markers = tags.findall(raw)
    if not translated:
        if not strip:
            return raw
        parts = [strip_subtitle_punctuation(part) for part in parts]
    else:
        if strip:
            translated = strip_subtitle_punctuation(translated)
        widths = [len(p) for p in parts]
        total = sum(widths) or 1
        consumed = left = 0
        for i, width in enumerate(widths):
            consumed += width
            right = round(len(translated) * consumed / total)
            segment = translated[left:right]
            parts[i] = (
                html.escape(segment, quote=False)
                if ext == ".vtt"
                else segment.replace("{", "｛").replace("}", "｝").replace("\\", "＼")
            )
            left = right
    result = "".join(p + marker for p, marker in zip(parts, [*markers, ""]))
    if ext == ".vtt":
        # Empty lines terminate WebVTT cues, including after proportional reflow.
        return "\n".join(line for line in result.split("\n") if line.strip())
    return result


def render_document(layout: dict[str, Any], translations: list[str], mode: str, strip: bool) -> str | bytes:
    if "spans" in layout:
        # Control characters are invalid in XHTML and have no glyph in a PDF.
        translations = [_CONTROL.sub("", " ".join(t.splitlines())) for t in translations]
        if mode != "ja_only" and any(not t.strip() for t in translations):
            raise AppError("INVALID_DOCUMENT", "存在空译文，已停止导出以免丢失正文。")
        values = [
            before + "".join(translations[lo:hi]).strip() + after for lo, hi, before, after in layout["spans"]
        ]
        if layout["ext"] == ".epub":
            from subtitles.epub import write_book

            return write_book(layout, values, mode)
        if layout["ext"] == ".pdf":
            from subtitles.pdf import write_pdf

            return write_pdf(layout, values, mode)
        from subtitles.structured import write_table

        return write_table(layout, values, mode)
    lines, ext = layout["lines"], layout["ext"]
    out = []
    cursor = 0
    for first, stop, prefix_len, lo, hi in layout["slots"]:
        out.extend(lines[cursor:first])
        cursor = stop
        prefix = lines[first][:prefix_len]
        raw = "\n".join(lines[first:stop])[prefix_len:]
        tr = "".join(" ".join(t.splitlines()) for t in translations[lo:hi]).strip()
        if ext == ".txt":
            original = raw
            indent = raw[: len(raw) - len(raw.lstrip())]
            target = indent + tr + raw[len(raw.rstrip()) :] if tr else raw
            sep = "\n"
        else:
            original = _styled(raw, "", ext, strip)
            target = _styled(raw, tr, ext, strip)
            sep = "\n" if ext == ".vtt" else r"\N"
        if mode == "ja_only" or not tr or not target:
            target = original
        elif mode == "bilingual" and original:
            if ext == ".vtt":
                # A WebVTT timestamp may only occur once within a cue.
                target = re.sub(rf"<{_VTT_TIME}>", "", target)
            target = original + sep + target
        out.append(prefix + target)
    out.extend(lines[cursor:])
    return "\n".join(out).replace("\n", layout["newline"])
