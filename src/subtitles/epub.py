"""Read EPUB spine documents in order. Never extract archive paths to disk."""

import posixpath
import re
import zlib
from io import BytesIO
from urllib.parse import unquote
from zipfile import BadZipFile, ZipFile, ZIP_STORED

from lxml import etree

from core.errors import AppError

_SKIP = {"style", "script", "code", "pre", "rt", "rp", "svg", "math", "audio", "video"}
_INLINE = {"a", "abbr", "b", "bdi", "bdo", "big", "cite", "del", "dfn", "em", "font", "i", "img", "ins", "kbd", "mark",
           "q", "rb", "rt", "rp", "rtc", "ruby", "s", "samp", "small", "span", "strong", "sub", "sup", "time", "tt", "u",
           "var", "wbr"}


def _xml(data):
    parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
    root = etree.fromstring(data, parser)
    dtd = root.getroottree().docinfo.internalDTD
    if dtd is not None and dtd.entities():
        raise ValueError("不支持自定义 XML 实体")
    return root


def _name(element):
    return etree.QName(element).localname if isinstance(element.tag, str) else ""


def _inline(element):
    return _name(element) in _INLINE and all(_name(d) in _INLINE for d in element.iterdescendants("{*}*"))


def _runs(root):
    """Return the text slots of each sentence flow, so ruby and inline styles do not split a sentence."""
    runs = [[]]

    def walk(element):
        if element.text:
            runs[-1].append((element, "text"))
        for child in element:
            name = _name(child)
            # Comments and entity references have no name and stay where they are.
            # A style that holds a line break is no break itself, the <br/> inside it is.
            inline = not name or name in _INLINE
            if not inline:
                runs.append([])
            if name and name not in _SKIP:
                walk(child)
            if not inline:
                runs.append([])
            if child.tail:
                runs[-1].append((child, "tail"))

    body = root.find(".//{*}body")
    if body is not None:
        walk(body)
    return [run for run in runs if _text(run)]


def _text(run):
    return re.sub(r"[ \t\r\n]+", " ", "".join(getattr(el, attr) for el, attr in run)).strip(" ")


def _translate(run, value, bilingual):
    if bilingual:
        # The original keeps its ruby and styles. Its translation follows on a new line of the same block.
        # An element holding a line break or a block belongs to several sentences, so the translation stays inside it.
        el, attr = run[-1]
        while attr == "text" and _inline(el):
            attr = "tail"
        while attr == "tail" and _inline(el.getparent()):
            el = el.getparent()
        parent, at = (el, 0) if attr == "text" else (el.getparent(), el.getparent().index(el) + 1)
        namespace = etree.QName(parent).namespace
        br = etree.Element(f"{{{namespace}}}br" if namespace else "br")
        br.tail = value
        parent.insert(at, br)
        return
    texts = [getattr(el, attr) if getattr(el, attr).strip() else "" for el, attr in run]
    total = sum(map(len, texts))
    used = left = 0
    for (el, attr), text in zip(run, texts, strict=True):
        used += len(text)
        right = round(len(value) * used / total)
        setattr(el, attr, value[left:right])
        left = right
    for ruby in {r for el, _ in run for r in (el, *el.iterancestors()) if _name(r) == "ruby"}:
        # Readings belong to the Japanese wording.
        etree.strip_elements(ruby, "{*}rt", "{*}rp", "{*}rtc", with_tail=False)


def read_book(data):
    try:
        with ZipFile(BytesIO(data)) as z:
            files = z.infolist()
            if (len(files) > 20000 or len(set(z.namelist())) != len(files)
                    or sum(f.file_size for f in files) > 512 * 1024**2
                    or any(f.flag_bits & 1 for f in files)):
                raise ValueError("压缩包过大、含重复条目或已加密")
            if z.read("mimetype").strip() != b"application/epub+zip":
                raise ValueError("非 EPUB 文件")
            container = _xml(z.read("META-INF/container.xml"))
            opf = next(container.iterfind(".//{*}rootfile")).attrib["full-path"]
            package = _xml(z.read(opf))
            items = {item.get("id"): item for item in package.findall("./{*}manifest/{*}item")}
            chapters = {}
            parts = []
            for ref in package.findall("./{*}spine/{*}itemref"):
                item = items[ref.attrib["idref"]]
                if item.get("media-type") not in {"application/xhtml+xml", "text/html"}:
                    continue
                href = unquote(item.attrib["href"].split("#")[0])
                name = posixpath.normpath(posixpath.join(posixpath.dirname(opf), href))
                if name in chapters:
                    continue
                start = len(parts)
                parts.extend(_text(run) for run in _runs(_xml(z.read(name))))
                if len(parts) > start:
                    chapters[name] = [start, len(parts)]
            return parts, {"chapters": chapters, "_source": data}
    except (BadZipFile, KeyError, StopIteration, ValueError, etree.Error, RuntimeError, zlib.error) as exc:
        raise AppError("INVALID_DOCUMENT", "无法解析 EPUB，请使用未加密且章节完整的 EPUB。", detail=str(exc)) from exc


def write_book(layout, values, mode):
    if mode == "ja_only":
        return layout["_source"]
    output = BytesIO()
    with ZipFile(BytesIO(layout["_source"])) as src, ZipFile(output, "w") as dest:
        dest.writestr("mimetype", b"application/epub+zip", compress_type=ZIP_STORED)
        for info in src.infolist():
            name = info.filename
            if name == "mimetype":
                continue
            data = src.read(info)
            if name in layout["chapters"]:
                first, end = layout["chapters"][name]
                root = _xml(data)
                for run, value in zip(_runs(root), values[first:end], strict=True):
                    if value.strip() != _text(run).strip():
                        _translate(run, value, mode == "bilingual")
                data = etree.tostring(root.getroottree(), encoding="UTF-8", xml_declaration=True)
            dest.writestr(info, data)
    return output.getvalue()
