"""Extract PDF text or run local Japanese OCR, then paginate translated text by source page."""

from contextlib import ExitStack
from difflib import SequenceMatcher
import hashlib
from importlib import import_module
from io import BytesIO
import json
from math import hypot
import os
from pathlib import Path
import re
from threading import Lock
import unicodedata

import numpy as np
from pypdf import PdfReader, PdfWriter

from core.errors import AppError, JobCancelledError
from core.paths import write_json_atomic

_WIDE = r"[\u3000-\u9fff\uff00-\uffef]"

# Some fonts store ordinary kanji as look-alike radicals and vertical punctuation as presentation forms.
# Only these characters are restored: NFKC on the whole text would also change full-width signs and digits.
_GLYPHS = {code: unicodedata.normalize("NFKC", chr(code)) for code in range(0x2F00, 0x2FD6)}
_GLYPHS |= str.maketrans(  # NFKC knows only two of the supplementary radicals. Source: Unicode EquivalentUnifiedIdeograph.
    "⺁⺂⺃⺄⺅⺆⺇⺈⺉⺊⺋⺌⺍⺎⺏⺐⺑⺒⺓⺔⺕⺖⺗⺘⺙⺛⺜⺝⺞⺟⺠⺡⺢⺣⺤⺥⺦⺧⺨⺩⺪⺫⺬⺭⺮⺯⺰⺱⺲⺳⺴⺵⺶⺷⺸⺹⺺"
    "⺻⺼⺽⺾⺿⻀⻁⻂⻃⻄⻅⻆⻇⻈⻉⻊⻋⻌⻍⻎⻏⻐⻑⻒⻓⻔⻕⻖⻗⻘⻙⻚⻛⻜⻝⻞⻟⻠⻡⻢⻣⻤⻥⻦⻧⻨⻩⻪⻫⻬⻭⻮⻯⻰⻱⻲⻳",
    "厂乛乚乙亻冂𠘨刀刂卜㔾小小兀尣尢𡯂巳幺彑𫜹忄心扌攵旡日月歺母民氵氺灬爫爫丬牛犭王𤴔目示礻𥫗糹纟罓罒㓁冗𦉫羊𦍌𦍋耂肀"
    "聿肉𦥑艹艹艹虎衤覀西见角𧢲讠贝𧾷车辶辶辶邑钅長镸长门𨸏阝雨青韦页风飞食𩙿飠饣𩠐马骨鬼鱼鸟卤麦黄黾斉齐歯齿竜龙龜亀龟",
)
_GLYPHS |= str.maketrans(
    "︐︑︒︓︔︕︖︗︘︙︰︱︲︳︵︶︷︸︹︺︻︼︽︾︿﹀﹁﹂﹃﹄﹇﹈", "，、。：；！？〖〗…‥—–＿（）｛｝〔〕【】《》〈〉「」『』［］"
)

# PDFium may not be used concurrently even on distinct documents.
_render_lock = Lock()


def _ocr_module(name):
    try:
        return import_module(name)
    except (ImportError, OSError) as exc:
        raise AppError(
            "OCR_UNAVAILABLE",
            "日文 OCR 组件无法加载，不是 PDF 文件的问题。请关闭程序，在程序目录运行 uv sync --frozen 修复后重试。"
            "有文字层的 PDF 也可重新添加并选「仅读取文字层」。",
            detail=f"{name}: {exc}",
        ) from exc


def _page_image(data, index):
    pdfium = _ocr_module("pypdfium2")
    with _render_lock, pdfium.PdfDocument(data) as doc:
        page = doc[index]
        scale = min(3, 1800 / max(page.get_size()))
        return page.render(scale=scale, grayscale=True).to_pil().copy()


def _scan_image(data, index, visible_only):
    """Return a page without its text layer when what remains looks like a scanned page of text, else None."""
    pdfium = _ocr_module("pypdfium2")
    with _render_lock, pdfium.PdfDocument(data) as doc:
        page = doc[index]
        left, bottom, right, top = page.get_cropbox()
        covered = np.zeros((50, 50), bool)
        texts = []
        for obj in page.get_objects():
            if obj.type == pdfium.raw.FPDF_PAGEOBJ_TEXT:
                texts.append(obj)
            elif obj.type == pdfium.raw.FPDF_PAGEOBJ_IMAGE:
                box, form = obj.get_bounds(), obj.container
                while form is not None:
                    box, form = form.get_matrix().on_rect(*box), form.container
                x0, x1 = (np.clip([box[0] - left, box[2] - left], 0, right - left) * 50 / (right - left)).round().astype(int)
                y0, y1 = (np.clip([box[1] - bottom, box[3] - bottom], 0, top - bottom) * 50 / (top - bottom)).round().astype(int)
                covered[y0:y1, x0:x1] = True
        if covered.mean() < .5:
            return None  # An illustration on a page of text.
        scale = min(3, 1800 / max(page.get_size()))
        whole = page.render(scale=scale, grayscale=True).to_numpy().copy()
        for obj in texts:
            page.remove_obj(obj)
        image = page.render(scale=scale, grayscale=True).to_pil().copy()
    pixels = np.asarray(image).astype(int)
    if visible_only and np.array_equal(whole.reshape(pixels.shape), pixels):
        return None  # The invisible text of a searchable scan already is what the image says.
    paper = np.median(pixels)
    # Photos and drawings have no even background. Leave those pages alone.
    if paper < 150 or (abs(pixels - paper) <= 25).mean() < .65 or (pixels < 160).mean() < .0003:
        return None
    return image


def _engine(folder, lang, vertical):
    tess = _ocr_module("tesserocr")
    if not (folder / f"{lang}.traineddata").is_file():
        raise AppError(
            "OCR_MODEL_MISSING",
            f"扫描页需要日文 OCR 模型。请把 {lang}.traineddata 放入 models/tessdata 后重试，"
            "下载方法见 FORK.md。有文字层的 PDF 也可选「仅读取文字层」。",
        )
    try:
        # Tesseract opens files through the ANSI code page, so prefer a path relative to the app folder.
        path = os.path.relpath(folder)
    except ValueError:
        path = str(folder)
    try:
        return tess.PyTessBaseAPI(
            path=path if path.isascii() or os.name != "nt" else path.encode("mbcs", "strict"),
            lang=lang,
            psm=tess.PSM.SINGLE_BLOCK_VERT_TEXT if vertical else tess.PSM.AUTO,
        )
    except (RuntimeError, UnicodeError) as exc:
        raise AppError(
            "OCR_MODEL_INVALID",
            f"无法加载 {lang}.traineddata。请重新下载该模型，并确认程序所在路径不含特殊字符。",
            detail=str(exc),
        ) from exc


def _recognize(image, direction, models_dir, engines, stack):
    """Return the lines of a scanned page and its mean confidence."""
    tess = _ocr_module("tesserocr")
    ink = np.asarray(image) < 160
    if ink.mean() < 0.0003:
        return [], 0
    # Empty gutters run parallel to the direction of the lines.
    vertical = direction == "vertical" or (
        direction == "auto" and (ink.mean(axis=0) < .005).mean() > (ink.mean(axis=1) < .005).mean()
    )
    lang = "jpn_vert" if vertical else "jpn"
    if lang not in engines:
        engines[lang] = stack.enter_context(_engine(models_dir / "tessdata", lang, vertical))
    api = engines[lang]
    if vertical:
        # Discard an isolated page number only when a wide blank band separates it.
        rows = np.flatnonzero(ink.mean(axis=1) > .002)
        breaks = np.flatnonzero(np.diff(rows) > image.height * .018)
        if len(breaks) and rows[breaks[0] + 1] < image.height * .16:
            image = image.crop((0, int(rows[breaks[0] + 1]) - 5, image.width, image.height))
    api.SetImage(image)
    if not api.Recognize():
        raise RuntimeError("Tesseract could not process the page")
    confidence = api.MeanTextConf()
    level = tess.RIL.TEXTLINE
    if confidence < 50 or not api.GetUTF8Text().strip():
        return [], confidence
    # Scan edges and stains come out as separate lines that Tesseract itself does not trust.
    lines = [line.GetUTF8Text(level) for line in tess.iterate_level(api.GetIterator(), level)
             if line.Confidence(level) >= 40]
    return [re.sub(rf"(?<={_WIDE})\s+|\s+(?={_WIDE})", "", line.strip()) for line in lines], confidence


def _text_lines(page):
    """Read the text layer. Browsers print vertical text one character at a time, so rebuild its columns."""
    runs = []

    def visit(text, cm, tm, _font, size):
        if text := text.strip("\n"):
            x, y = tm[4] * cm[0] + tm[5] * cm[2] + cm[4], tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
            scale = hypot(tm[0] * cm[0] + tm[1] * cm[2], tm[0] * cm[1] + tm[1] * cm[3])
            runs.append((text, x, y, size * scale * .6))

    lines = page.extract_text(visitor_text=visit).splitlines()
    pairs = list(zip(runs, runs[1:]))
    down = sum(len(a[0]) == 1 and abs(b[1] - a[1]) < b[3] < a[2] - b[2] for a, b in pairs)
    if len(pairs) > 4 and down > len(pairs) * .7:
        lines = [runs[0][0]]
        for a, b in pairs:
            if abs(b[1] - a[1]) < b[3]:
                lines[-1] += b[0]
            else:
                lines.append(b[0])
    return [line.translate(_GLYPHS) for line in lines]


def _paragraphs(lines):
    """Join lines that were only broken by the width of the page."""
    lines = [line.rstrip() for line in lines]
    full = max(map(len, lines), default=0) * .6
    out = []
    joinable = False
    for line in lines:
        if joinable and line.strip() and not re.match(r"[\s「『（［\[●■◆]", line):
            out[-1] += (" " if out[-1][-1].isascii() and line[0].isascii() else "") + line
        elif line.strip():
            out.append(line)
        joinable = len(line) >= full and not re.search(r"[。！？!?」』）］\]…]$", line)
    # Vertical text layers have no line breaks, only the indent of the next paragraph.
    parts = [part.strip() for text in out for part in re.split(r"(?<=[。！？」』])(?=[\u2003\u3000])", text)]
    return [part for part in parts if not re.fullmatch(r"[\s\d\-‐-―−_=|/.・*＊]*", part)]  # page numbers and rules


def _has_image(page):
    try:
        return bool(page.images.keys())
    except Exception:  # Broken resources must not stop a page whose text can be read.
        return False


def read_pdf(data, direction, models_dir, cancel, progress, log, cache_file=None):
    # Recognising a whole book takes minutes. A paused or failed job continues after the last finished page.
    # The version leaves behind caches of older builds, which could hold a failed page as an empty one.
    key = f"v2:{direction}:{hashlib.sha256(data).hexdigest()}"
    cache = {}
    if cache_file is not None and cache_file.is_file():
        try:
            saved = json.loads(cache_file.read_text("utf-8"))
            cache = saved["pages"] if saved["key"] == key else {}
        except (OSError, ValueError, KeyError, TypeError):
            pass
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise AppError("INVALID_DOCUMENT", "请先提供未加密的 PDF。")
        parts, pages, unread, ocr, engines = [], [], [], [], {}
        with ExitStack() as stack:
            total = len(reader.pages)
            for i, page in enumerate(reader.pages):
                if cancel is not None and cancel.is_set():
                    raise JobCancelledError("任务已取消")
                found = _paragraphs(_text_lines(page)) if direction in {"auto", "off"} else []
                size = sum(map(len, found))
                image = None
                if str(i) not in cache:
                    try:
                        if direction != "off" and not found:
                            image = _page_image(data, i)
                        # The only text of a scan may be a stamp or a watermark. A page full of text needs no second look.
                        elif direction == "auto" and size < 200 and _has_image(page):
                            image = _scan_image(data, i, size >= 20)
                        if image is not None:
                            scanned, confidence = _recognize(image, direction, models_dir, engines, stack)
                    except AppError:
                        raise
                    except Exception as exc:
                        raise AppError(
                            "OCR_FAILED",
                            f"PDF 第 {i + 1} 页 OCR 失败，已识别的页面会保留。请重试，仍失败时检查该页是否损坏。",
                            detail=str(exc),
                        ) from exc
                if image is not None:
                    cache[str(i)] = _paragraphs(scanned)
                    if cache_file is not None:
                        write_json_atomic(cache_file, {"key": key, "pages": cache})
                    if log:
                        log(f"PDF 第 {i + 1}/{total} 页 OCR 置信度 {confidence}"
                            + ("" if cache[str(i)] else "，没有可靠文字，保留原页"))
                if str(i) in cache:
                    scanned = cache[str(i)]
                    if not scanned:
                        unread.append(i)
                    # The text layer may itself be an earlier OCR of the same page.
                    elif SequenceMatcher(None, "".join(found), "".join(scanned), False).ratio() < .5:
                        ocr.append([len(parts) + len(found), len(parts) + len(found) + len(scanned)])
                        found = found + scanned
                start = len(parts)
                parts.extend(found)
                pages.append([start, len(parts)])
                if progress:
                    progress(i + 1, total)
    except (AppError, JobCancelledError):
        raise
    except Exception as exc:  # pypdf and PDFium raise many kinds of errors on damaged files.
        raise AppError("INVALID_DOCUMENT", "无法读取 PDF，请检查文件是否完整。", detail=str(exc)) from exc
    if not parts:
        raise AppError("INVALID_DOCUMENT", "PDF 未提取到可翻译的文字，请检查扫描质量或选择竖排、横排 OCR。")
    return parts, {"pages": pages, "unread": unread, "ocr": ocr, "_source": data}


def _font():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfbase.ttfonts import TTFont

    font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
    if font.is_file():
        if "SubSakuraYaHei" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("SubSakuraYaHei", str(font)))
        return "SubSakuraYaHei"
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    return "STSong-Light"


def write_pdf(layout, values, mode):
    from reportlab.pdfgen.canvas import Canvas

    if mode == "ja_only":
        return layout["_source"]
    reader = PdfReader(BytesIO(layout["_source"]))
    output = BytesIO()
    canvas = Canvas(output, pagesize=(595, 842))
    font = _font()
    counts = []
    for i, (lo, hi) in enumerate(layout["pages"], 1):
        count = 0
        y = 0
        for paragraph in values[lo:hi]:
            for line in _wrap(paragraph, font):
                if y < 52:
                    if count:
                        canvas.showPage()
                    count += 1
                    canvas.setFont(font, 9)
                    canvas.setFillColorRGB(.35, .38, .43)
                    canvas.drawString(52, 799, f"原文第 {i} 页    /    译文 {count}")
                    canvas.setFont(font, 12)
                    canvas.setFillColorRGB(.08, .09, .12)
                    y = 763
                canvas.drawString(52, y, line)
                y -= 21
            y -= 6
        if count:
            canvas.showPage()
        counts.append(count)
    canvas.save()
    translated = iter(PdfReader(output).pages)
    writer = PdfWriter()
    unread = layout.get("unread", [])
    for i, (page, count) in enumerate(zip(reader.pages, counts, strict=True)):
        if mode == "bilingual" or not count or i in unread:
            writer.add_page(page)
        for _ in range(count):
            writer.add_page(next(translated))
    result = BytesIO()
    writer.write(result)
    return result.getvalue()


def _wrap(text, font):
    from reportlab.pdfbase.pdfmetrics import stringWidth

    # The font has no glyphs for most special spaces and would draw a box.
    text = "".join("\u3000" if c in "\u2001\u2003\u3000" else " " if unicodedata.category(c) == "Zs" else c
                   for c in text if unicodedata.category(c) != "Cf")
    line, width = "", 0
    # Latin words stay whole, everything else may break after any character.
    for token in re.findall(r"[!-~\u00a1-\u024f]+|.", text):
        advance = stringWidth(token, font, 12)
        for piece in [token] if advance <= 491 else token:
            advance = stringWidth(piece, font, 12)
            # Closing punctuation may hang into the margin instead of starting a line.
            if width + advance > 491 and piece not in "，。、！？：；」』）》”’…":
                yield line.rstrip(" ")
                line, width = "", 0
                if piece == " ":
                    continue
            line += piece
            width += advance
    if line:
        yield line
