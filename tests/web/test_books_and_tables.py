"""EPUB, JSON, CSV and PDF through the real queue and archive. Only the model reply and, where noted, OCR are stubbed."""

import csv
import hashlib
import json
import os
import re
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import pytest
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas

from cli import run_cli
from core.errors import AppError
from core.works import match_work_terms, parse_work_terms
from pipeline.publisher import extract_source_cues_from_archive
from subtitles import pdf
from subtitles.documents import load_document, render_document
from test_job_options import ANIME, JAV, _wait_until_finished
import test_work_glossary_ui as ui
from test_work_glossary_ui import Site

site = ui.site
browser = ui.browser
page = ui.page

MODELS = Path(__file__).resolve().parents[2] / "models"
XHTML = (
    '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>章</title><link rel="stylesheet" href="s.css"/></head>'
    '<body>{}</body></html>'
)
CHAPTER = XHTML.format(
    '<h1 class="t">はじめ</h1><!-- メモ -->\n<p id="a">　彼は<ruby>漢字<rt>かんじ</rt></ruby>を<em>読んだ</em>。</p>'
    '<p>朝<br/>夜</p><p>123</p><p><img src="a.png" alt="絵"/></p><pre>コード</pre>'
)
JSON = '{"id": 1.50, "text": "おはよう。", "path": "a/b", "rows": [{"message": "{name}さん\\\\C[2]、朝だ。"}], "text2": "未選択"}\n'
CSV = 'id,原文,備考\r\n1,"おはよう、""友""。\nまた",残す\r\n2,123,"a,b"\r\n'


def epub(path: Path, chapter: str = CHAPTER) -> bytes:
    with ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=ZIP_STORED)
        z.writestr("META-INF/container.xml", '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="OPS/book.opf"/></rootfiles></container>')
        z.writestr("OPS/book.opf", '<package xmlns="http://www.idpf.org/2007/opf"><manifest>'
                   '<item id="b" href="b.xhtml" media-type="application/xhtml+xml"/>'
                   '<item id="a" href="text%20a.xhtml" media-type="application/xhtml+xml"/>'
                   '<item id="x" href="extra.xhtml" media-type="application/xhtml+xml"/></manifest>'
                   '<spine><itemref idref="a"/><itemref idref="b"/></spine></package>')
        z.writestr("OPS/b.xhtml", XHTML.format("<p>おわり</p>"))
        z.writestr("OPS/text a.xhtml", chapter)
        z.writestr("OPS/extra.xhtml", XHTML.format("<p>付録</p>"))
        z.writestr("OPS/a.png", b"\x89PNG image")
        z.writestr("OPS/s.css", "h1 { color: red }")
    return path.read_bytes()


def text_pdf(path: Path, *pages: list[str]) -> bytes:
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    canvas = Canvas(str(path), pagesize=(400, 600))
    for lines in pages:
        canvas.setFont("HeiseiMin-W3", 12)
        for i, line in enumerate(lines):
            canvas.drawString(30, 550 - 20 * i, line)
        canvas.showPage()
    canvas.save()
    return path.read_bytes()


def scan(*columns: str) -> Image.Image:
    font = ImageFont.truetype(str(Path(os.environ["WINDIR"]) / "Fonts" / "msgothic.ttc"), 40) if os.name == "nt" else None
    image = Image.new("L", (1000, 1400), 255)
    draw = ImageDraw.Draw(image)
    for i, column in enumerate(columns):
        for j, char in enumerate(column):
            draw.text((850 - 80 * i, 150 + 46 * j), char, 0, font=font)
    return image


def pdf_text(path: Path | str) -> list[str]:
    return [p.extract_text() for p in PdfReader(path).pages]


def finish(site: Site, jid: str, status: str = "done") -> dict:
    job = _wait_until_finished(site.rt)[jid]
    assert job["status"] == status, job
    return job


@pytest.mark.parametrize("mode", [ANIME, JAV], ids=["acg", "jav"])
@pytest.mark.parametrize("ext", ["txt", "epub", "json", "csv", "pdf"])
def test_archive_outlives_the_source_in_both_modes(site: Site, ext: str, mode: dict) -> None:
    source = site.root / f"book.{ext}"
    if ext == "epub":
        epub(source)
    elif ext == "pdf":
        text_pdf(source, ["おはよう。"])
    else:
        source.write_bytes({"txt": "おはよう。\n", "json": JSON, "csv": CSV}[ext].encode())
    original = source.read_bytes()
    site.rt.settings.save({**mode, "SUBTITLE_STRIP_PUNCTUATION": "1"})
    if mode is JAV:
        site.reply = lambda _prompt: "好的。"
    word = "好的。" if mode is JAV else "译文"
    body = {"video_paths": [str(source)], "mode": "zh", "output_format": "srt"}
    preflight = site.api("POST", "/api/jobs/preflight", body)
    assert preflight.status_code == 200, preflight.text
    [jid] = site.api("POST", "/api/jobs", body).json()["ids"]
    job = finish(site, jid)
    first = Path(job["output_path"])
    assert first.name == f"book.zh.{ext}"
    assert source.read_bytes() == original

    def read(path: Path) -> str:
        if ext == "epub":
            return ZipFile(path).read("OPS/b.xhtml").decode()
        return "\n".join(pdf_text(path)) if ext == "pdf" else path.read_text("utf-8-sig")

    assert word in read(first)
    source.unlink()
    first_bytes = first.read_bytes()
    copy = Path(site.rt.reexport_job(jid, mode="zh")["output_path"])
    assert copy.name == f"book.zh.1.{ext}" and word in read(copy)
    both = Path(site.rt.reexport_job(jid, mode="bilingual")["output_path"])
    assert both.name == f"book.bilingual.{ext}" and word in read(both)
    back = Path(site.rt.reexport_job(jid, mode="ja_only")["output_path"])
    if ext == "csv":
        assert list(csv.reader(back.open(encoding="utf-8-sig", newline=""))) == list(csv.reader(CSV.splitlines(True)))
    else:
        assert back.read_bytes() == original
    site.reply = lambda prompt: "\n".join(["新版"] * len(prompt.split("翻译成中文：")[-1].strip().splitlines()))
    if mode is JAV:
        site.reply = lambda _prompt: "新版"
        site.rt.settings.save({"TRANSLATION_STYLE": "书面语"})
    else:
        site.rt.settings.save({"SAKURA_WORK_ID": site.rt.works.create("作品", "おはよう->早\nおわり->终")["id"]})
    again = finish(site, site.rt.retranslate_job(jid)["id"])
    assert "新版" in read(Path(again["output_path"]))
    assert first.read_bytes() == first_bytes
    result = site.api("GET", f"/api/jobs/{jid}/comparison").json()
    assert result["other_id"] == again["id"]
    assert all(row["line"] and row["start"] is None for row in result["rows"])
    # The archive of the second version is complete on its own.
    assert site.rt.reexport_job(again["id"], mode="bilingual")["ok"]


def test_epub_translates_sentences_and_keeps_the_rest(tmp_path: Path) -> None:
    path = tmp_path / "a.epub"
    epub(path)
    cues, layout = load_document(path)
    assert [c["text"] for c in cues] == ["はじめ", "彼は漢字を読んだ。", "朝", "夜", "おわり"]
    values = ["开始", "他读了\x01<汉字>。", "早", "晚", "完"]
    out = ZipFile(BytesIO(render_document(layout, values, "zh", True)))
    src = ZipFile(path)
    assert out.namelist() == src.namelist()
    assert out.infolist()[0].compress_type == ZIP_STORED
    changed = {"OPS/text a.xhtml", "OPS/b.xhtml"}
    assert all(out.read(n) == src.read(n) for n in out.namelist() if n not in changed)
    chapter = out.read("OPS/text a.xhtml").decode()
    assert chapter.count("<!DOCTYPE html>") == 1 and 'href="s.css"' in chapter
    assert "かんじ" not in chapter and "<!-- メモ -->" in chapter and "<pre>コード</pre>" in chapter
    root = pdf_free_text(chapter)
    assert "　他读了<汉字>。" in root and "123" in root and "早" in root
    assert '<img src="a.png" alt="絵"/>' in chapter and "<em>" in chapter
    both = ZipFile(BytesIO(render_document(layout, values, "bilingual", False))).read("OPS/text a.xhtml").decode()
    assert "<ruby>漢字<rt>かんじ</rt></ruby>を<em>読んだ</em>。<br/>　他读了&lt;汉字&gt;。</p>" in both
    assert "<p>朝<br/>早<br/>夜<br/>晚</p>" in both and both.count("123") == 1
    with pytest.raises(AppError):
        render_document(layout, ["开始", "", "早", "晚", "完"], "zh", False)


@pytest.mark.parametrize("tag", ["span", "b"])
def test_epub_line_breaks_inside_a_style_keep_each_translation_with_its_line(tmp_path: Path, tag: str) -> None:
    path = tmp_path / "a.epub"
    epub(path, XHTML.format(f"<p>前<{tag}>朝<br/>夜</{tag}>後</p><p><{tag}><i>海<br/>山</i></{tag}></p>"))
    cues, layout = load_document(path)
    assert [c["text"] for c in cues] == ["前朝", "夜後", "海", "山", "おわり"]
    values = ["T1", "T2", "T3", "T4", "T5"]
    for mode, first, second in (
        ("bilingual", "前朝|T1|夜後|T2", "海|T3|山|T4"),
        ("zh", "T1|T2", "T3|T4"),
    ):
        out = ZipFile(BytesIO(render_document(layout, values, mode, False))).read("OPS/text a.xhtml").decode()
        paragraphs = [pdf_free_text(f"<p>{p}</p>".replace("<br/>", "|")) for p in re.findall(r"<p>(.*?)</p>", out)]
        assert paragraphs == [first, second]


def pdf_free_text(xhtml: str) -> str:
    from lxml import etree

    return "".join(etree.fromstring(xhtml.encode()).itertext())


def test_json_changes_only_selected_strings(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    path.write_bytes(JSON.encode())
    cues, layout = load_document(path)
    assert [c["text"] for c in cues] == ["おはよう。", "さん", "、朝だ。"]
    out = render_document(layout, ['早"安"', "先生", "，天亮了。"], "zh", True)
    assert out == JSON.replace("おはよう。", '早\\"安\\"').replace("さん", "先生").replace("、朝だ。", "，天亮了。")
    both = json.loads(render_document(layout, ["早安", "先生", "，天亮了。"], "bilingual", True))
    assert both["text"] == "おはよう。\n早安"
    assert both["rows"][0]["message"] == "{name}さん\\C[2]、朝だ。\n{name}先生\\C[2]，天亮了。"
    assert [c["text"] for c in load_document(path, fields="text2")[0]] == ["未選択"]
    assert len(load_document(path, fields="*")[0]) == 5
    path.write_text('["おはよう", {"text": "[player]は\\n%d歳"}]', encoding="utf8")
    assert [c["text"] for c in load_document(path)[0]] == ["おはよう", "は", "歳"]
    for bad in ('{"text": "あ", "text": "い"}', '{"a": "あ"}', "{", '{"text": "123"}'):
        path.write_text(bad, encoding="utf8")
        with pytest.raises(AppError) as err:
            load_document(path)
        assert err.value.code == "INVALID_DOCUMENT"
    path.write_bytes(JSON.encode())
    with pytest.raises(AppError):
        load_document(path, fields="text,missing")


def test_automatic_fields_skip_paths_and_identifiers_but_chosen_fields_do_not(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    skipped = ["bg/school.png", "画像/学校.png", "背景.png", "https://example.com/ja", "event_042", "勇者_立ち絵", "Alice", "C:\\絵\\a"]
    kept = ["おはよう。", "HPが10/20になった。", "学校", "「背景.png」を開いて。", "A/Bテストだ"]
    path.write_text(json.dumps([{"source": s} for s in skipped + kept]), encoding="utf8")
    assert [c["text"] for c in load_document(path)[0]] == kept
    # A chosen field and * are taken at their word.
    assert load_document(path, fields="source")[0][0]["text"] == "bg/school.png"
    assert load_document(path, fields="*")[0][0]["text"] == "bg/school.png"
    path.write_text(json.dumps([{"source": "event_042"}]), encoding="utf8")
    with pytest.raises(AppError, match="跳过路径和标识符"):
        load_document(path)

    table = tmp_path / "a.csv"
    table.write_text("source,text\nbg/学校.png,おはよう。\nevent_042,hello\n", encoding="utf8")
    cues, layout = load_document(table)
    assert [c["text"] for c in cues] == ["おはよう。"]
    rows = list(csv.reader(render_document(layout, ["早。"], "zh", False).decode("utf-8-sig").splitlines()))
    assert rows == [["source", "text"], ["bg/学校.png", "早。"], ["event_042", "hello"]]
    assert [c["text"] for c in load_document(table, fields="source")[0]] == ["bg/学校.png", "event_042"]


PATHS = [
    "画像/背景01.dds", "data/日本語.dat", "voice/夏/001.bank", "assets/背景/朝",  # as reported
    "画像\\背景01.dds", "assets\\背景\\朝", "画像\\背景", "../画像/朝", "背景/昼.QXZ", "背景01.dds", "背景.xyz", "背景/朝01",
    "画像/朝の 背景.dds", "voice/「おはよう」.ogg", "img/{id}/朝.png", "img/立ち絵/", "chapter1/朝", "\\\\server\\共有\\絵",
]
LINES = [
    "はい/いいえ", "HPが10/20になった。", "春/夏/秋/冬", "ON/OFF切替", "BGM/ボイス設定", "Fate/Zeroの世界", "iPhone/Android対応",
    "hello/こんにちは", "え/なに？", "背景/立ち絵", "原作/Mr.Smith", "怪盗Mr.X", "距離は3.5km", "待て\\fb強調", "これを見て data/朝.png",
    "assets/背景/朝を開いて。",
]


@pytest.mark.parametrize("ext", ["json", "csv"])
def test_resource_paths_survive_a_real_job_and_lines_with_slashes_are_translated(site: Site, ext: str) -> None:
    site.rt.settings.save(ANIME)
    source = site.root / f"a.{ext}"

    def write() -> None:
        if ext == "json":
            source.write_text(json.dumps([{"source": v} for v in PATHS + LINES], ensure_ascii=False), encoding="utf8")
        else:
            with source.open("w", encoding="utf8", newline="") as f:
                csv.writer(f).writerows([["source"], *([v] for v in PATHS + LINES)])

    def read(path: str) -> list[str]:
        if ext == "json":
            return [row["source"] for row in json.loads(Path(path).read_text("utf8"))]
        return [row[0] for row in csv.reader(Path(path).open(encoding="utf-8-sig", newline=""))][1:]

    write()
    for mode in ("zh", "bilingual"):
        [jid] = site.rt.submit_user_paths([source], mode=mode)["ids"]
        out = read(finish(site, jid)["output_path"])
        assert out[: len(PATHS)] == PATHS
        assert [v for v, new in zip(LINES, out[len(PATHS):], strict=True) if "译文" not in new] == []
    sent = "\n".join(prompt for _, prompt in site.requests)
    assert "背景01" not in sent and "日本語" not in sent and "001.bank" not in sent
    # A field the user names is translated as it is, paths included.
    body = {"video_paths": [str(source)], "json_fields": "source", "csv_columns": "source"}
    [jid] = site.api("POST", "/api/jobs", body).json()["ids"]
    assert "译文" in read(finish(site, jid)["output_path"])[0]


def test_json_with_half_an_emoji_says_what_to_fix(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    path.write_text('{"text": "おはよう\\ud83d", "note": "x"}', encoding="utf8")
    with pytest.raises(AppError) as err:
        load_document(path)
    assert err.value.code == "INVALID_DOCUMENT"
    assert "おはよう\\ud83d" in err.value.user_message and "补全或删除" in err.value.user_message
    # Complete pairs, and halves in fields nobody translates, are no problem.
    path.write_text('{"text": "おはよう\\ud83d\\ude00", "note": "\\ud83d"}', encoding="utf8")
    cues, layout = load_document(path)
    assert cues[0]["text"] == "おはよう\U0001f600"
    assert '"note": "\\ud83d"' in render_document(layout, ["早"], "zh", False)


def test_csv_changes_only_the_chosen_middle_column(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    path.write_bytes(CSV.encode("cp932"))
    cues, layout = load_document(path)
    assert [c["text"] for c in cues] == ['おはよう、"友"。', "また"]
    out = render_document(layout, ['早,"友"。', "再见"], "zh", True)
    assert out.startswith(b"\xef\xbb\xbf")
    rows = list(csv.reader(out.decode("utf-8-sig").splitlines(True)))
    assert rows == [["id", "原文", "備考"], ["1", '早,"友"。\n再见', "残す"], ["2", "123", "a,b"]]
    assert [c["text"] for c in load_document(path, fields="原文,備考")[0]] == ['おはよう、"友"。', "また", "残す", "a,b"]
    path.write_text("1,あ\n2,い\n", encoding="utf8")
    assert [c["text"] for c in load_document(path, fields="#2")[0]] == ["あ", "い"]
    for fields in ("", "#3", "無い"):
        with pytest.raises(AppError):
            load_document(path, fields=fields)


@pytest.mark.parametrize("name", ["foo.json", "manifest.json"])
def test_json_names_do_not_clash_with_the_archive(site: Site, name: str) -> None:
    source = site.root / name
    source.write_text(JSON, encoding="utf8")
    site.rt.settings.save(ANIME)
    out = site.root / "out" if name.startswith("manifest") else site.root
    [jid] = site.rt.submit_user_paths([source], mode="bilingual", output_dir=str(out))["ids"]
    job = finish(site, jid)
    assert json.loads(Path(job["output_path"]).read_text("utf8"))["text"] == "おはよう。\n译文"
    assert site.api("GET", f"/api/jobs/{jid}/subtitles").json()["cues"][0]["translation"] == "译文"
    copy = site.rt.reexport_job(jid, mode="bilingual")
    assert Path(copy["output_path"]).read_bytes() == Path(job["output_path"]).read_bytes()


def test_chosen_fields_stay_with_the_job_when_it_is_retried(site: Site) -> None:
    site.rt.settings.save(ANIME)
    table, data = site.root / "a.csv", site.root / "b.json"
    table.write_bytes(CSV.encode())
    data.write_text(JSON, encoding="utf8")
    body = {"video_paths": [str(table), str(data)], "csv_columns": "備考", "json_fields": "text2,missing"}
    table_id, data_id = site.api("POST", "/api/jobs", body).json()["ids"]
    assert "字段" in finish(site, data_id, "failed")["error"]
    assert _wait_until_finished(site.rt)[table_id]["status"] == "done"
    rows = list(csv.reader(Path(site.rt.store.get_job(table_id)[0]["output_path"]).open(encoding="utf-8-sig", newline="")))
    assert rows[1][1:] == ['おはよう、"友"。\nまた', "译文"]
    data.write_text(JSON.replace('"path"', '"missing"'), encoding="utf8")
    site.rt.settings.save(JAV)
    site.reply = lambda _prompt: "好的。"
    site.rt.retry_job(data_id, use_current_settings=True)
    out = json.loads(Path(finish(site, data_id)["output_path"]).read_text("utf8"))
    assert out["text2"] == "好的。" and out["text"] == "おはよう。"
    assert site.api("POST", "/api/jobs", {**body, "pdf_ocr": "sideways"}).status_code in (400, 422)


def test_text_pdf_joins_wrapped_lines_and_pages_stay_paired(tmp_path: Path) -> None:
    path = tmp_path / "a.pdf"
    text_pdf(path, ["第一章", "　吾輩は猫である。名前はまだ無い。どこで生れたか", "とんと見当がつかぬ。", "「ここはどこ？」", "- 15 -"],
             [], ["おわり。"])
    cues, layout = load_document(path, ocr="off")
    assert [c["text"] for c in cues] == [
        "第一章", "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。", "「ここはどこ？」", "おわり。"
    ]
    values = ["第一章", "我是猫。" * 500, "“这是哪里？”", "The internationalization ended."]
    pages = pdf_text(BytesIO(render_document(layout, values, "zh", True)))
    assert "原文第 1 页" in pages[0] and "译文 2" in pages[1]
    assert pages[-2].strip() == "" and "internationalization" in pages[-1]
    assert "".join(pages).count("我是猫") >= 480
    both = pdf_text(BytesIO(render_document(layout, values, "bilingual", True)))
    assert "吾輩は" in both[0] and "我是猫" in both[1] and "おわり" in both[-2] and "ended" in both[-1]
    assert len(both) == len(pages) + 2


def test_unreadable_pdfs_say_why(tmp_path: Path) -> None:
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.7 broken")
    with pytest.raises(AppError, match="无法读取 PDF"):
        load_document(path)
    text_pdf(path, ["おわり。"])
    writer = PdfWriter(clone_from=path)
    writer.encrypt("secret", algorithm="RC4-128")
    writer.write(path)
    with pytest.raises(AppError, match="未加密"):
        load_document(path)
    Image.new("L", (300, 400), 255).save(path)
    with pytest.raises(AppError, match="未提取到"):
        load_document(path, ocr="off")
    scan("おはよう").save(path)
    with pytest.raises(AppError) as err:
        load_document(path, models_dir=tmp_path)
    assert err.value.code == "OCR_MODEL_MISSING" and "traineddata" in err.value.user_message
    (tmp_path / "tessdata").mkdir()
    for lang in ("jpn", "jpn_vert"):
        (tmp_path / "tessdata" / f"{lang}.traineddata").write_bytes(b"broken")
    with pytest.raises(AppError) as err:
        load_document(path, models_dir=tmp_path)
    assert err.value.code == "OCR_MODEL_INVALID"


def test_scanned_pages_are_recognised_once_and_mixed_with_text(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    """A page with only a number as text is still a scan. The failed job continues with the pages it has."""
    source = site.root / "book.pdf"
    writer = PdfWriter()
    for part in ("text", "scan", "blank"):
        path = site.root / f"{part}.pdf"
        if part == "text":
            text_pdf(path, ["ここには十分な長さの本文があるので、画像としては読まない。"])
        else:
            scan("本文" if part == "scan" else "").save(path)
        writer.append(path)
        path.unlink()
    writer.write(source)
    seen: list[str] = []

    def recognise(_image: object, direction: str, *_args: object) -> tuple[list[str], int]:
        seen.append(direction)
        return (["読み取った本文が次の", "行へ続く。"], 90) if len(seen) == 1 else ([], 20)

    monkeypatch.setattr(pdf, "_recognize", recognise)
    site.rt.settings.save(JAV)
    site.reply = lambda _prompt: ""
    [jid] = site.api("POST", "/api/jobs", {"video_paths": [str(source)], "pdf_ocr": "auto"}).json()["ids"]
    assert finish(site, jid, "failed")["error_code"] == "TRANSLATION_FAILED"
    assert seen == ["auto", "auto"]
    site.reply = lambda _prompt: "好的。"
    site.rt.retry_job(jid)
    job = finish(site, jid)
    assert len(seen) == 2
    cues = site.api("GET", f"/api/jobs/{jid}/subtitles").json()["cues"]
    assert cues[1]["ja"] == "読み取った本文が次の行へ続く。"
    reader = PdfReader(job["output_path"])
    assert len(reader.pages) == 3
    assert "好的。" in reader.pages[1].extract_text() and reader.pages[2].images


def picture_pdf(path: Path, image: Image.Image, box: tuple, text: str, y: int = 20, invisible: bool = False) -> None:
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    canvas = Canvas(str(path), pagesize=(400, 560))
    canvas.drawImage(ImageReader(image), *box)
    line = canvas.beginText(20, y)
    line.setFont("HeiseiMin-W3", 9)
    line.setTextRenderMode(3 if invisible else 0)
    line.textLine(text)
    canvas.drawText(line)
    canvas.save()


WATERMARK = "この電子書籍は購入者本人だけが利用できます。無断での複製を固く禁じます。"


def test_a_watermark_never_hides_a_scan_and_a_new_model_is_used_at_once(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = site.root / "book.pdf"
    picture_pdf(source, scan("本文である", "つづき"), (0, 0, 400, 560), WATERMARK)
    site.rt.settings.save(JAV)
    site.reply = lambda _prompt: "好的。"
    [jid] = site.api("POST", "/api/jobs", {"video_paths": [str(source)]}).json()["ids"]
    assert finish(site, jid, "failed")["error_code"] == "OCR_MODEL_MISSING"
    monkeypatch.setattr(pdf, "_recognize", lambda *_args: (["本文である。"], 90))
    site.rt.retry_job(jid)
    finish(site, jid)
    cues = site.api("GET", f"/api/jobs/{jid}/subtitles").json()["cues"]
    assert [c["ja"] for c in cues] == [WATERMARK, "本文である。"]


@pytest.mark.parametrize("mode", [ANIME, JAV], ids=["acg", "jav"])
def test_only_recognised_pages_of_a_mixed_pdf_accept_ocr_spellings(
    site: Site, monkeypatch: pytest.MonkeyPatch, mode: dict
) -> None:
    stamp = "ネオヨシワラー出版の見本です。転載と複製を固く禁じます。"
    source, part = site.root / "book.pdf", site.root / "part.pdf"
    writer = PdfWriter()
    text_pdf(part, ["ネオヨシワラーは別の店だ。"])
    writer.append(part)
    picture_pdf(part, scan("本文である", "つづき"), (0, 0, 400, 560), stamp)
    writer.append(part)
    writer.write(source)
    monkeypatch.setattr(pdf, "_recognize", lambda *_args: (["『ネオヨシワラーで会う。"], 90))
    work = site.rt.works.create("作品", "ネオヨシワラ->新吉原")
    site.rt.settings.save({**mode, "SAKURA_WORK_ID": work["id"], "HYMT_WORK_ID": work["id"]})

    def reply(prompt: str) -> str:
        if mode is ANIME:
            lines = prompt.split("翻译成中文：")[-1].strip().splitlines()
            return "\n".join(["新吉原。" if "新吉原" in prompt else "店。"] * len(lines))
        return "\n###\n".join(["新吉原。" if "新吉原" in prompt else "店。"] * (prompt.count("\n###\n") + 1))

    site.reply = reply

    def translations(jid: str) -> list[str]:
        cues = site.api("GET", f"/api/jobs/{jid}/subtitles").json()["cues"]
        assert [c["ja"] for c in cues] == ["ネオヨシワラーは別の店だ。", stamp, "『ネオヨシワラーで会う。"]
        return [c["translation"] for c in cues]

    [jid] = site.rt.submit_user_paths([source], mode="zh")["ids"]
    finish(site, jid)
    assert translations(jid) == ["店。", "店。", "新吉原。"]
    assert ["新吉原" in p for _, p in site.requests] == [False, True]

    # The archive remembers the source of each paragraph, so a new version is the same and comes from the cache.
    sent = len(site.requests)
    again = site.rt.retranslate_job(jid)["id"]
    finish(site, again)
    assert translations(again) == ["店。", "店。", "新吉原。"] and len(site.requests) == sent

    # Archives of older builds only have one flag for the whole file, or none. Those match exact names only.
    for old in ({"ocr": True}, {}):
        def read_old(gen_dir: Path, old: dict = old) -> tuple[list[dict], dict]:
            cues, meta = extract_source_cues_from_archive(gen_dir)
            document = {k: v for k, v in meta["document"].items() if k != "ocr"}
            return cues, {**meta, "document": {**document, **old}}

        monkeypatch.setattr("pipeline.runner.extract_source_cues_from_archive", read_old)
        again = site.rt.retranslate_job(jid)["id"]
        finish(site, again)
        assert translations(again) == ["店。", "店。", "店。"]


@pytest.mark.parametrize("case", ["photo", "half", "searchable"])
def test_pictures_and_searchable_scans_need_no_ocr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    monkeypatch.setattr(pdf, "_recognize", lambda *_args: pytest.fail("no OCR expected"))
    path = tmp_path / "a.pdf"
    gradient = Image.linear_gradient("L").resize((1000, 1400))
    if case == "photo":
        picture_pdf(path, gradient, (0, 0, 400, 560), WATERMARK)
    elif case == "half":
        picture_pdf(path, scan("看板"), (0, 300, 400, 260), WATERMARK, 200)
    else:
        picture_pdf(path, scan("本文である"), (0, 0, 400, 560), WATERMARK, invisible=True)
    cues, layout = load_document(path, models_dir=tmp_path)
    assert [c["text"] for c in cues] == [WATERMARK] and not layout["ocr"]


def test_failed_ocr_is_reported_and_never_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, cache = tmp_path / "a.pdf", tmp_path / "ocr.json"
    scan("本文").save(path)
    # Older builds stored a failed page as an empty one.
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cache.write_text(json.dumps({"key": f"auto:{digest}", "pages": {"0": []}}), encoding="utf8")

    def broken(*_args: object) -> None:
        raise RuntimeError("Tesseract could not process the page")

    monkeypatch.setattr(pdf, "_recognize", broken)
    before = cache.read_bytes()
    with pytest.raises(AppError, match="第 1 页 OCR 失败") as err:
        load_document(path, models_dir=tmp_path, ocr_cache=cache)
    assert err.value.code == "OCR_FAILED" and cache.read_bytes() == before
    monkeypatch.setattr(pdf, "_recognize", lambda *_args: (["本文。"], 90))
    for damaged in (before, b"[]", b'{"key'):
        cache.write_bytes(damaged)
        assert load_document(path, models_dir=tmp_path, ocr_cache=cache)[0][0]["text"] == "本文。"
    monkeypatch.setattr(pdf, "_recognize", broken)
    assert load_document(path, models_dir=tmp_path, ocr_cache=cache)[0][0]["text"] == "本文。"


def test_a_scan_that_cannot_be_read_stays_in_the_translated_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "a.pdf"
    picture_pdf(path, scan("本文である", "つづき"), (0, 0, 400, 560), WATERMARK)
    monkeypatch.setattr(pdf, "_recognize", lambda *_args: ([], 30))
    _, layout = load_document(path, models_dir=tmp_path)
    assert layout["unread"] == [0]
    reader = PdfReader(BytesIO(render_document(layout, ["仅限本人使用。"], "zh", False)))
    assert len(reader.pages) == 2 and reader.pages[0].images and "仅限本人" in reader.pages[1].extract_text()


def test_a_broken_ocr_component_is_not_blamed_on_the_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "a.pdf"
    scan("本文").save(path)
    monkeypatch.setitem(sys.modules, "tesserocr", None)
    with pytest.raises(AppError, match="uv sync --frozen") as err:
        load_document(path, models_dir=tmp_path)
    assert err.value.code == "OCR_UNAVAILABLE"
    text_pdf(path, ["おわり。"])
    assert load_document(path, models_dir=tmp_path)[0][0]["text"] == "おわり。"


def test_look_alike_radicals_are_restored_and_nothing_else(tmp_path: Path) -> None:
    path = tmp_path / "a.pdf"
    text_pdf(path, ["\u2fc7季は電\u2f26\u2f3f帳と\u2ed1い髪を見た。", "ＡＢＣ１２３！？①㈱ｶﾅ～"])
    cues, _ = load_document(path)
    assert [c["text"] for c in cues] == ["麻季は電子手帳と長い髪を見た。", "ＡＢＣ１２３！？①㈱ｶﾅ～"]
    terms = parse_work_terms("麻季->麻季 #人名\n電子手帳->电子记事本")[0]
    assert len(match_work_terms(terms, cues[0]["text"])) == 2


def test_vertical_text_layer_becomes_paragraphs(tmp_path: Path) -> None:
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    path = tmp_path / "a.pdf"
    canvas = Canvas(str(path), pagesize=(400, 600))
    canvas.setFont("HeiseiMin-W3", 12)
    for i, column in enumerate(["吾輩は猫である︒名前はまだ無い︑", "どこで生れたかとんと見当がつかぬ︒", "﹁ここはどこ︖﹂", "おわり︒"]):
        for j, char in enumerate(column):
            canvas.drawString(350 - 24 * i, 550 - 12 * j, char)
    canvas.save()
    assert [c["text"] for c in load_document(path)[0]] == [
        "吾輩は猫である。名前はまだ無い、どこで生れたかとんと見当がつかぬ。", "「ここはどこ？」", "おわり。"
    ]


def test_exported_pdf_has_no_character_without_a_glyph(tmp_path: Path) -> None:
    path = tmp_path / "a.pdf"
    text_pdf(path, ["おわり。"])
    _, layout = load_document(path)
    text = pdf_text(BytesIO(render_document(layout, ["第一章\u2003开\u2009始\u200b了\u00a0。"], "zh", False)))[0]
    assert "第一章\u3000开 始了 。" in text


@pytest.mark.skipif(
    os.name != "nt" or not (MODELS / "tessdata" / "jpn_vert.traineddata").is_file(), reason="needs the local OCR models"
)
@pytest.mark.parametrize("direction", ["auto", "vertical"])
def test_real_ocr_reads_vertical_japanese(tmp_path: Path, direction: str) -> None:
    path = tmp_path / "scan.pdf"
    scan("吾輩は猫である。名前はまだ無い。どこで生れたか", "とんと見当がつかぬ。", "何でも薄暗い所で泣いていた。").save(path)
    logs: list[str] = []
    cues, _ = load_document(path, ocr=direction, models_dir=MODELS, log=logs.append)
    text = "".join(c["text"] for c in cues)
    assert "吾輩は猫である" in text and text.index("猫") < text.index("泣いて")
    assert "置信度" in logs[0]


def test_cli_accepts_books_and_tables(site: Site, capsys: pytest.CaptureFixture) -> None:
    site.rt.settings.save(ANIME)
    source = site.root / "a.csv"
    source.write_bytes(CSV.encode())
    site.rt.shutdown()
    assert run_cli(["run", str(source), "--output", str(site.root / "a.srt"), "--dry-run", "--json"], paths=site.ws) != 0
    capsys.readouterr()
    assert run_cli(["run", str(source), "--csv-columns", "備考", "--json"], paths=site.ws) == 0
    rows = list(csv.reader((site.root / "a.zh.csv").open(encoding="utf-8-sig", newline="")))
    assert [r[2] for r in rows] == ["備考", "译文", "译文"]


def test_cli_dry_run_checks_fields_columns_and_ocr(site: Site, capsys: pytest.CaptureFixture) -> None:
    table, data, book = site.root / "a.csv", site.root / "b.json", site.root / "c.pdf"
    table.write_bytes(CSV.encode())
    data.write_text(JSON, encoding="utf8")
    text_pdf(book, ["おわり。"])
    site.rt.shutdown()

    def dry(*args: str) -> tuple[int, dict]:
        code = run_cli(["run", *args, "--dry-run", "--json"], paths=site.ws)
        return code, json.loads(capsys.readouterr().out)

    code, out = dry(str(table), str(data), str(book), "--csv-columns", "備考", "--json-fields", "text2")
    assert code == 0 and out["ok"] and out["warnings"] == []
    by_name = {Path(item["input_path"]).name: item for item in out["items"]}
    assert by_name["a.csv"]["document_options"] == {"document_fields": "備考"} and by_name["a.csv"]["text_count"] == 2
    assert by_name["b.json"]["document_options"] == {"document_fields": "text2"} and by_name["b.json"]["text_count"] == 1
    assert by_name["c.pdf"]["document_options"] == {"pdf_ocr": "auto"}
    assert by_name["c.pdf"]["missing_ocr_models"] == ["jpn", "jpn_vert"]

    code, out = dry(str(table), "--csv-columns", "無い", "--json-fields", "text")
    assert code == 2 and not out["ok"] and out["items"][0]["error_code"] == "INVALID_DOCUMENT"
    assert len(out["warnings"]) == 1 and "--json-fields" in out["warnings"][0]
    code, out = dry(str(book), "--pdf-ocr", "vertical")
    assert code == 2 and out["items"][0]["error_code"] == "OCR_MODEL_MISSING"

    assert run_cli(["run", str(table), "--csv-columns", "備考", "--dry-run"], paths=site.ws) == 0
    assert "CSV 列：備考，共 2 段" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run_cli(["run", "--help"], paths=site.ws)
    shown = capsys.readouterr().out
    assert all(word in shown for word in ("--json-fields", "--csv-columns", "--pdf-ocr", ".epub"))


@pytest.mark.e2e
def test_browser_shows_the_choices_for_the_pending_files(
    site: Site, page: ui.Page, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [site.root / name for name in ("a.json", "b.csv", "c.pdf", "d.epub")]
    files[0].write_text(JSON, encoding="utf8")
    files[1].write_bytes(CSV.encode())
    text_pdf(files[2], ["おはよう。"])
    epub(files[3])
    picked = [str(files[3])]
    monkeypatch.setattr("web.app.pick_native_videos", lambda: picked)
    site.rt.settings.save(ANIME)
    page.resize(924, 580)  # The smallest desktop window.
    page.load(with_notice=True)
    rows = ("json-fields-row", "csv-columns-row", "fields-note", "pdf-ocr-row", "pdf-note", "output-format")
    page.click("drop-zone")
    page.wait("document.querySelectorAll('.pending-item').length === 1")
    assert all(page.js(f"document.getElementById('{row}').hidden") for row in rows)
    assert page.text("output-format-info") == "EPUB"
    picked[:] = map(str, files)
    page.click("drop-zone")
    page.wait("document.querySelectorAll('.pending-item').length === 4")
    for field in ("json-fields", "csv-columns", "pdf-ocr"):
        page.click(field)
        page.press("Escape", 27)
        inside = "(e => { const b = e.getBoundingClientRect(), s = e.closest('.config-line').getBoundingClientRect();"
        assert page.js(inside + f" return b.width > 80 && b.right <= s.right + 1; }})(document.getElementById('{field}'))")
    page.enter("json-fields", "text2")
    page.enter("csv-columns", "備考")
    page.enter("pdf-ocr", "off", "change")
    page.click("btn-submit")
    page.wait("document.querySelectorAll('.status-pill.done').length === 4")
    options = [site.rt.store.get_job_options(job["id"]) for job in site.rt.store.list_jobs()[0]]
    assert {o["document_fields"] for o in options if "document_fields" in o} == {"text2", "備考"}
    assert [o["pdf_ocr"] for o in options if "pdf_ocr" in o] == ["off"]
    assert json.loads((site.root / "a.zh.json").read_text("utf8"))["text2"] == "译文"
    assert not page.problems
