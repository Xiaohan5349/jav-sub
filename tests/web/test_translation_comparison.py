"""Version history goes through the real queue, archive verification, and HTTP routes."""

import json
from pathlib import Path

import pytest

from cli import run_cli
from test_job_options import ANIME, JAV, _wait_until_finished
import test_work_glossary_ui as ui
from test_work_glossary_ui import Site

site = ui.site
browser = ui.browser
page = ui.page


def _translate(site: Site, source: Path, reply: str, previous: str = "") -> dict:
    site.reply = lambda _prompt: reply
    if previous:
        route = f"/api/jobs/{previous}/retranslate"
        jid = site.api("POST", route, {}).json()["id"]
    else:
        [jid] = site.api("POST", "/api/jobs", {"video_paths": [str(source)]}).json()[
            "ids"
        ]
    job = _wait_until_finished(site.rt)[jid]
    assert job["status"] == "done", job
    return job


def test_versions_keep_files_and_frozen_style(site: Site) -> None:
    source = site.srt("第1话.srt")
    site.rt.settings.save({**JAV, "TRANSLATION_STYLE": "自然对话"})
    first = _translate(site, source, "他们来了。")
    url = f"/api/jobs/{first['id']}/comparison"
    assert site.api("GET", url).json()["rows"] == []
    assert site.api("POST", f"/api/jobs/{first['id']}/retry", {}).status_code == 409
    site.rt.settings.save({**JAV, "TRANSLATION_STYLE": "书面语"})
    second = _translate(site, source, "二人已至。", first["id"])
    site.rt.settings.save(ANIME)
    third = _translate(site, source, "他俩来啦。", second["id"])
    versions = [first, second, third]
    paths = [Path(job["output_path"]) for job in versions]
    assert [p.name for p in paths] == [
        "第1话.zh.srt",
        "第1话.zh.1.srt",
        "第1话.zh.2.srt",
    ]
    assert all(job["on_exists"] == "rename" for job in versions)
    saved = [p.read_bytes() for p in paths]
    assert all(
        v.encode() in data
        for data, v in zip(saved, ["他们来了", "二人已至", "他俩来啦"], strict=True)
    )
    copy = site.rt.reexport_job(first["id"], mode="zh")
    assert Path(copy["output_path"]) not in paths
    assert [p.read_bytes() for p in paths] == saved
    source.unlink()
    paths[0].unlink()
    paths[1].write_bytes(b"edited")
    count = len(site.requests)
    result = site.api("GET", url).json()
    assert result["other_id"] == third["id"]
    assert [v["id"] for v in result["versions"]] == [
        first["id"],
        third["id"],
        second["id"],
    ]
    assert [v["style"] for v in result["versions"]] == ["自然对话", None, "书面语"]
    assert result["versions"][1]["model"] == "sakura.gguf"
    assert result["versions"][1]["profile"] == "anime"
    assert result["rows"][0]["b"] == "他俩来啦。"
    chosen = site.api("GET", url + "?other_id=" + second["id"]).json()
    assert chosen["rows"] == [
        dict(
            ja="ヒンメルと堀。",
            a="他们来了。",
            b="二人已至。",
            start=1,
            end=3,
            line=None,
            speaker="",
        )
    ]
    assert len(site.requests) == count
    assert "api_endpoint" not in json.dumps(result)


def test_excludes_wrong_or_broken_versions(site: Site) -> None:
    site.rt.settings.save(ANIME)
    source = site.srt("同名.srt")
    original = _translate(site, source, "初版")
    url = f"/api/jobs/{original['id']}/comparison"
    other = site.root / "他处"
    other.mkdir()
    different = other / source.name
    different.write_bytes(source.read_bytes())
    unrelated = _translate(site, different, "另一部")
    changed = source.read_text("utf8").replace("03,000", "03,001")
    source.write_text(changed, encoding="utf8")
    shifted = _translate(site, source, "时间不同")
    site.srt(source.name, "また明日。")
    revised = _translate(site, source, "原文不同")
    broken = _translate(site, source, "损坏", original["id"])
    (Path(broken["generation_dir"]) / "manifest.json").write_bytes(b"broken")
    assert len(site.api("GET", url).json()["versions"]) == 1
    for wrong in (unrelated, shifted, revised, broken, original):
        res = site.api("GET", url + "?other_id=" + wrong["id"])
        assert res.status_code == 409 and res.json()["code"] == "VERSION_UNAVAILABLE"
    assert site.api("GET", "/api/jobs/missing/comparison").status_code == 404
    assert site.api("GET", f"/api/jobs/{broken['id']}/comparison").status_code == 409


def test_txt_comparison_groups_long_lines_and_counts_blanks(site: Site) -> None:
    site.rt.settings.save(ANIME)
    source = site.root / "小説.txt"
    line = "あしたは晴れる。" * 55
    source.write_text("\n" + line + "\n\nおはよう。\n", encoding="utf8")

    def translate(word: str, previous: str = "") -> str:
        site.reply = lambda prompt: "\n".join(
            word for _ in prompt.split("翻译成中文：")[1].strip().splitlines()
        )
        if previous:
            jid = site.rt.retranslate_job(previous)["id"]
        else:
            [jid] = site.rt.submit_user_paths([source], mode="zh")["ids"]
        assert _wait_until_finished(site.rt)[jid]["status"] == "done"
        return jid

    old = translate("早安")
    work = site.rt.works.create("朝", "おはよう->早上好")
    site.rt.settings.save({"SAKURA_WORK_ID": work["id"]})
    new = translate("早上好", old)
    result = site.rt.compare_job(new)
    assert [r["line"] for r in result["rows"]] == [2, 4]
    assert result["rows"][0] == dict(
        ja=line,
        a="早上好早上好",
        b="早安早安",
        start=None,
        end=None,
        line=2,
        speaker="",
    )


def test_cli_uses_numbered_siblings_unless_explicitly_overwriting(
    site: Site, capsys: pytest.CaptureFixture
) -> None:
    site.rt.settings.save(ANIME)
    source = site.srt("episode.07.srt")
    job = _translate(site, source, "初版")
    original = Path(job["output_path"])
    for args in (["run", str(source)], ["jobs", "retranslate", job["id"]]):
        for strategy, expected in (
            ([], "episode.07.zh.1.srt"),
            (["--on-exists", "overwrite"], original.name),
        ):
            assert (
                run_cli([*args, *strategy, "--dry-run", "--json"], paths=site.ws) == 0
            )
            payload = json.loads(capsys.readouterr().out)
            plan = payload["items"][0] if args[0] == "run" else payload
            assert Path(plan["output_path"]).name == expected


def test_file_created_during_inference_is_not_overwritten(site: Site) -> None:
    site.rt.settings.save(ANIME)
    source = site.root / "episode.ass"
    source.write_text(
        "[Events]\nDialogue: 0,0:00:01.00,0:00:01.02,Default,,0,0,0,,おはよう。\n",
        encoding="utf8",
    )
    original = _translate(site, source, "早上好")
    late_file = site.root / "episode.zh.1.ass"

    def reply(_prompt: str) -> str:
        late_file.write_bytes(b"manually edited")
        return "早安"

    site.rt.settings.save({**JAV, "TRANSLATION_STYLE": "简短"})
    site.reply = reply
    again = site.rt.retranslate_job(original["id"])["id"]
    job = _wait_until_finished(site.rt)[again]
    assert job["status"] == "done"
    assert Path(job["output_path"]).name == "episode.zh.2.ass"
    assert late_file.read_bytes() == b"manually edited"
    assert site.rt.compare_job(again)["rows"][0]["end"] == 1.02


@pytest.mark.e2e
def test_browser_opens_actual_archives_and_switches_versions(
    site: Site, page: ui.Page
) -> None:
    source = site.srt("夜.srt")
    site.rt.settings.save(JAV)
    original = _translate(site, source, "第一版。")
    site.rt.settings.save({**JAV, "TRANSLATION_STYLE": "用口语"})
    second = _translate(site, source, "第二版。", original["id"])
    site.rt.settings.save(ANIME)
    third = _translate(site, source, "第三版。", original["id"])
    page.resize(1180, 800)
    page.load(with_notice=True)
    page.open_job_menu(f"[data-job-id='{original['id']}'] .job-more-btn")
    page.click("[data-menu-action=compare]")
    page.wait("document.querySelector('#compare-rows mark')")
    assert page.value("compare-other") == third["id"]
    assert "第三版" in page.text("compare-rows")
    page.enter("compare-other", second["id"], "change")
    page.wait("document.querySelector('#compare-rows').textContent.includes('第二版')")
    assert "第三版" not in page.text("compare-rows")
    assert "自定义" in page.text("compare-b")
    page.click("btn-compare-close")
    assert not page.problems
