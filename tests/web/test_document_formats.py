"""Real queue, API and archive paths with the local model reply stubbed."""

import json
from pathlib import Path

import pytest

from core.errors import AppError
from core.store import plan_batch_outputs
from subtitles.documents import load_document, render_document
from test_job_options import ANIME, _wait_until_finished
import test_work_glossary_ui as ui
from test_work_glossary_ui import Site
from web.security import resolve_dropped_video_paths

site = ui.site
browser = ui.browser
page = ui.page

ASS = (
    "[Script Info]\nTitle: Test\n[V4+ Styles]\nStyle: Default,Arial,36\n[Events]\n"
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    "Comment: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,メモ\n"
    "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,{\\p1}m 0 0 l 3 4\n"
    "Dialogue: 0,0:00:01.20,0:00:03.50,Default,ソラ,0,0,0,,{\\an8}おはよう。{\\i0}\n"
)
SSA = ASS.replace("Layer", "Marked").replace("Dialogue: 0,", "Dialogue: Marked=0,")
VTT = (
    "WEBVTT\n\nNOTE メモ\n\nSTYLE\n::cue { color: red; }\n\nline-a\n"
    "00:01.200 --> 00:03.500 align:start position:20%\n<v Sora><i>おはよう。</i></v>\n"
)
TXT = "　おはよう。\r\n\r\n  おはよう。  "


@pytest.mark.parametrize(("ext", "content"), [("ass", ASS), ("ssa", SSA), ("vtt", VTT), ("txt", TXT)])
def test_import_translate_archive_and_retranslate(site: Site, ext: str, content: str) -> None:
    source = site.root / f"episode.{ext}"
    source.write_bytes(content.encode("utf-8-sig"))
    site.rt.settings.save(ANIME)
    assert resolve_dropped_video_paths([str(source)]) == [str(source)]
    body = {"video_paths": [str(source)], "mode": "ja_only"}
    assert site.api("POST", "/api/jobs", body).status_code == 400
    body["mode"] = "zh"
    assert site.api("POST", "/api/jobs/preflight", body).json()["has_srt"]
    [jid] = site.api("POST", "/api/jobs", body).json()["ids"]
    job = _wait_until_finished(site.rt)[jid]
    assert job["status"] == "done", job
    assert job["job_kind"] == "srt"
    assert source.read_bytes() == content.encode("utf-8-sig")
    result = Path(job["output_path"])
    assert result == site.root / f"episode.zh.{ext}"
    assert result.read_bytes().decode() == content.replace("おはよう。", "译文")
    payload = site.api("GET", f"/api/jobs/{jid}/subtitles").json()
    assert payload["cues"][0]["ja"] == "おはよう。"
    assert payload["cues"][0]["translation"] == "译文"
    assert site.requests and all("Dialogue:" not in req and "<v Sora>" not in req for _, req in site.requests)
    assert site.api("POST", "/api/open-video", {"job_id": jid}).status_code == 400
    source.unlink()
    reexport = site.rt.reexport_job(jid, mode="bilingual", output_dir=str(site.root / "out"))
    out = Path(reexport["output_path"])
    assert out.suffix == f".{ext}"
    assert "おはよう。" in out.read_text("utf8") and "译文" in out.read_text("utf8")
    again = site.rt.retranslate_job(jid, mode="bilingual")["id"]
    new = _wait_until_finished(site.rt)[again]
    assert new["status"] == "done", new
    assert Path(new["output_path"]).read_bytes() == out.read_bytes()


@pytest.mark.parametrize(("ext", "content"), [("ass", ASS), ("ssa", SSA), ("vtt", VTT)])
def test_convert_to_srt_and_keep_format(site: Site, ext: str, content: str) -> None:
    source = site.root / f"episode.{ext}"
    source.write_text(content, encoding="utf8")
    site.rt.settings.save(ANIME)
    existing = site.root / "episode.srt"
    existing.write_bytes(b"keep")
    body = {"video_paths": [str(source)], "mode": "zh", "output_format": "srt", "on_exists": "rename"}
    preflight = site.api("POST", "/api/jobs/preflight", body).json()
    assert preflight["existing"][0]["output_name"] == existing.name
    [jid] = site.api("POST", "/api/jobs", body).json()["ids"]
    job = _wait_until_finished(site.rt)[jid]
    assert job["status"] == "done", job
    out = Path(job["output_path"])
    assert out.name == "episode.1.srt"
    assert "00:00:01,200 --> 00:00:03,500" in out.read_text("utf8")
    assert existing.read_bytes() == b"keep"
    again = site.rt.retranslate_job(jid, mode="bilingual")["id"]
    assert Path(_wait_until_finished(site.rt)[again]["output_path"]).suffix == ".srt"
    assert site.rt.reexport_job(jid, mode="bilingual")["output_name"].endswith(".srt")


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("bad.ass", "[Events]\nDialogue: bad"),
        ("bad.ssa", "no dialogues"),
        ("bad.vtt", "WEBVTT\n\n00:03.400 --> 00:02.101\nテスト"),
        ("bad.txt", "\n  \n"),
    ],
)
def test_invalid_document(tmp_path: Path, name: str, content: str) -> None:
    path = tmp_path / name
    path.write_text(content, encoding="utf8")
    with pytest.raises(AppError):
        load_document(path)


def test_txt_long_lines_and_collisions(tmp_path: Path) -> None:
    path = tmp_path / "story.TXT"
    path.write_bytes(("　" + "テスト。" * 400 + "\r\n\r\n").encode("cp932"))
    cues, layout = load_document(path)
    assert all(0 < len(c["text"]) <= 360 for c in cues)
    assert render_document(layout, ["好"] * len(cues), "zh", True) == "　" + "好" * len(cues) + "\r\n\r\n"
    plans = plan_batch_outputs([path, tmp_path / "story.zh.txt"], mode="zh")
    assert plans[0].base_srt.name == "story.zh.zh.txt"
    assert plans[0].protected_input_redirected


def test_embedded_tags_and_commas(tmp_path: Path) -> None:
    path = tmp_path / "test.ass"
    path.write_text(ASS.replace("おはよう。", "あ,い\\N{\\i1}うえお"), encoding="utf8")
    cues, layout = load_document(path)
    assert cues[0]["text"] == "あ,い\nうえお"
    assert cues[0]["speaker"] == "ソラ"
    assert r"{\an8}一二三\N{\i1}四五六{\i0}" in render_document(layout, ["一二三四五六"], "zh", False)
    path = tmp_path / "test.vtt"
    path.write_text(VTT.replace("おはよう。", "朝&amp;夜"), encoding="utf8")
    cues, layout = load_document(path)
    assert cues[0]["text"] == "朝&夜"
    assert "<v Sora><i>早&amp;晚</i></v>" in render_document(layout, ["早&晚"], "zh", False)


def test_short_translation_does_not_break_vtt(tmp_path: Path) -> None:
    path = tmp_path / "short.vtt"
    path.write_text("WEBVTT\n\n00:00.000 --> 00:01.000\nあ\nい\nう\nえ\nお\n", encoding="utf8")
    cues, layout = load_document(path)
    assert cues[0]["text"] == "あ\nい\nう\nえ\nお"
    rendered = render_document(layout, ["好"], "zh", False)
    assert rendered.replace("\r\n", "\n") == "WEBVTT\n\n00:00.000 --> 00:01.000\n好\n"


def test_cli_plans_native_and_converted_paths(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from cli import run_cli
    from core.paths import WorkspacePaths

    ws = WorkspacePaths(tmp_path / "ws")
    ws.ensure_runtime_dirs()
    paths = []
    for ext, text in (("ass", ASS), ("ssa", SSA), ("vtt", VTT), ("txt", TXT)):
        source = tmp_path / f"file.{ext}"
        source.write_text(text, encoding="utf8")
        paths.append(str(source))
    assert run_cli(["run", *paths, "--dry-run", "--json"], paths=ws) == 0
    items = json.loads(capsys.readouterr().out)["items"]
    assert [Path(i["output_path"]).name for i in items] == ["file.zh.ass", "file.zh.ssa", "file.zh.vtt", "file.zh.txt"]
    assert all(i["job_kind"] == "srt" for i in items)
    opts = ["--output", str(tmp_path / "converted.srt"), "--dry-run", "--json"]
    assert run_cli(["run", paths[0], *opts], paths=ws) == 0
    assert run_cli(["run", paths[-1], *opts], paths=ws) != 0
    assert not (tmp_path / "converted.srt").exists()


def test_reexport_vtt_keeps_structure_after_source_changes(site: Site) -> None:
    source = site.root / "episode.vtt"
    source.write_text(VTT, encoding="utf8")
    site.rt.settings.save(ANIME)
    [jid] = site.rt.submit_user_paths([source], mode="zh")["ids"]
    assert _wait_until_finished(site.rt)[jid]["status"] == "done"
    source.write_bytes(b"new edition")
    out = site.rt.reexport_job(jid, mode="ja_only")
    assert Path(out["output_path"]).name == "episode.ja.vtt"
    assert Path(out["output_path"]).read_text("utf8") == VTT
    assert source.read_bytes() == b"new edition"


def test_subfolder_per_source_and_preflight(site: Site) -> None:
    site.rt.settings.save(ANIME)
    files = []
    for folder in ("第一部", "第二部"):
        path = site.root / folder / "chapter.txt"
        path.parent.mkdir()
        path.write_bytes(TXT.encode("utf-8"))
        files.append(str(path))
    body = {"video_paths": files, "output_subfolder": True, "mode": "zh"}
    assert site.api("POST", "/api/jobs/preflight", {**body, "output_dir": str(site.root)}).status_code == 400
    assert site.api("POST", "/api/jobs/preflight", body).json()["existing_count"] == 0
    ids = site.api("POST", "/api/jobs", body).json()["ids"]
    jobs = _wait_until_finished(site.rt)
    assert len(ids) == 2
    for jid, source in zip(ids, files, strict=True):
        dest = Path(source).parent / "译文" / "chapter.txt"
        assert jobs[jid]["output_path"] == str(dest)
        assert dest.read_bytes().decode() == TXT.replace("おはよう。", "译文")
        assert resolve_dropped_video_paths([str(dest.parent.parent)]) == [source]
    assert site.api("POST", "/api/jobs/preflight", body).json()["existing_count"] == 2
    preview = site.api("POST", "/api/jobs/preflight", {**body, "preview_lang": "简体中文"}).json()
    assert preview == {"groups": [{"format": "TXT", "count": 2, "example": "chapter.1.txt"}], "numbered": True}
    ids = site.api("POST", "/api/jobs", {**body, "on_exists": "rename"}).json()["ids"]
    jobs = _wait_until_finished(site.rt)
    assert len(ids) == 2
    for jid in ids:
        assert Path(jobs[jid]["output_path"]).name == preview["groups"][0]["example"]


def test_submit_mixed_documents_from_browser(site: Site, page: ui.Page, monkeypatch: pytest.MonkeyPatch) -> None:
    episode, story = site.root / "episode.ass", site.root / "story.txt"
    episode.write_text(ASS, encoding="utf8")
    story.write_bytes(TXT.encode("utf8"))
    monkeypatch.setattr("web.app.pick_native_videos", lambda: [str(episode), str(story)])
    site.reply = lambda prompt: ui._sakura(prompt).replace("译文", "译文。")
    site.rt.settings.save({"SUBTITLE_STRIP_PUNCTUATION": "1"})
    page.resize(1180, 780)
    page.load(with_notice=True)
    page.click("preset-anime")
    page.click('#mode-segmented [data-mode="bilingual"]')
    page.click('#mode-segmented [data-mode="ja_only"]')
    page.click("drop-zone")
    page.wait("document.querySelectorAll('.pending-item').length === 2")
    assert page.value("r-mode") == "bilingual"
    page.enter("output-dest", "subfolder", "change")
    page.enter("output-format", "srt", "change")
    page.click("btn-submit")
    page.wait("document.querySelectorAll('.status-pill.done').length === 2")
    assert "2 段文本" in page.js("[...document.querySelectorAll('.job-detail')].map(row => row.innerText).join(' ')")
    dest = site.root / "译文"
    srt = (dest / "episode.srt").read_text("utf-8-sig")
    assert "00:00:01,200 --> 00:00:03,500" in srt and "译文" in srt and "。" not in srt
    assert (dest / "story.txt").read_bytes().decode() == (
        "　おはよう。\r\n　译文。\r\n\r\n  おはよう。  \r\n  译文。  "
    )
    assert not page.problems
