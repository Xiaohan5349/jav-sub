"""What came with the boards: background pictures, choosing several tasks, folding, and the end of the queue.

The computer is never put to sleep or switched off here: those two functions are replaced in every test.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import launcher
import test_work_glossary_ui as ui
from core.events import AppEvent
from test_settings_contract import _contrast_ratio
from test_work_glossary_ui import Page, Site
from web.desktop import find_picture, list_pictures

browser = ui.browser
page = ui.page
_el = ui._el
_PICTURE = io.BytesIO()
Image.new("RGB", (64, 40), (90, 140, 200)).save(_PICTURE, "PNG")
PNG = _PICTURE.getvalue()


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    made: list[str] = []
    for name in ("remind", "suspend_computer", "shut_down_computer"):
        monkeypatch.setattr(f"web.app.{name}", lambda name=name: made.append(name))
    return made


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> Any:
    made = Site(tmp_path, monkeypatch)
    yield made
    made.close()


def _seed(site: Site, *statuses: str) -> None:
    """Tasks that nobody works on. The dispatcher must not take them."""
    site.rt.store.claim_next_queued_job = lambda: None  # type: ignore[method-assign]
    now = time.time()
    with site.rt.store._tx() as _:
        for i, status in enumerate(statuses):
            site.rt.store._conn.execute(
                "INSERT INTO jobs (job_id, run_id, status, video_path, video_name, output_dir, output_srt_path, output_srt_norm,"
                " mode, target_lang, backend, stage, progress_pct, job_kind, options_json, queue_order, created_at, updated_at,"
                " revision, generation_dir) VALUES (?,?,?,?,?,'',?,?,'zh','简体中文','llamacpp','',?,'video','',?,?,?,1,'')",
                (f"j{i}", f"r{i}", status, f"{i}.mp4", f"{i}.mp4", f"{i}.srt", str(i), 100 if status == "done" else 0, i, now - i, now - i),
            )
    _tell(site)


def _tell(site: Site, sql: str = "", *values: Any) -> None:
    with site.rt.store._tx():
        if sql:
            site.rt.store._conn.execute(sql, values)
        revision = site.rt.store._bump_revision_in_tx()
    site.rt.event_bus.publish(AppEvent(kind="job", stage="queue", revision=revision, epoch=site.rt.store.epoch))


def _statuses(site: Site) -> dict[str, str]:
    return {job["id"]: job["status"] for job in site.rt.store.list_jobs()[0]}


# --- Server ---


def test_only_pictures_of_the_chosen_folder_are_served(site: Site, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folder = tmp_path / "pics"
    (folder / "sub.png").mkdir(parents=True)
    (folder / "风景 1.png").write_bytes(PNG)
    (folder / "notes.txt").write_text("private", "utf8")
    (tmp_path / "outside.png").write_bytes(PNG)
    assert site.api("GET", "/api/pictures").json() == {"folder": "", "names": []}
    assert site.api("GET", "/api/pictures/file?name=风景 1.png").status_code == 404

    chosen = [""]
    monkeypatch.setattr("web.app.pick_native_directory", lambda *_a: chosen[0])
    assert site.api("POST", "/api/pictures/pick-folder").json() == {"picked": False, "folder": "", "names": []}
    chosen[0] = str(folder)
    assert site.api("POST", "/api/pictures/pick-folder").json() == {"picked": True, "folder": str(folder), "names": ["风景 1.png"]}
    chosen[0] = ""  # Cancelled: the folder stays.
    assert site.api("POST", "/api/pictures/pick-folder").json()["folder"] == str(folder)

    served = site.api("GET", "/api/pictures/file?name=风景 1.png")
    assert (served.status_code, served.content, served.headers["x-content-type-options"]) == (200, PNG, "nosniff")
    for name in ("notes.txt", "sub.png", "../outside.png", "..\\outside.png", str(tmp_path / "outside.png"), "风景 1.png:x.png", ""):
        assert find_picture(str(folder), name) is None, name
        assert site.api("GET", "/api/pictures/file?name=" + name.replace("\\", "%5C")).status_code == 404, name
    assert site.api("POST", "/api/settings", {"UI_PICTURE_FOLDER": str(tmp_path)}).status_code >= 400 or (
        site.api("GET", "/api/pictures").json()["folder"] == str(folder)
    ), "only the folder dialog may choose it"
    assert list_pictures(str(tmp_path / "gone")) == []


def test_the_computer_sleeps_only_when_nothing_is_left(site: Site, calls: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    def all_done(action: str) -> int:
        return site.api("POST", "/api/all-done", {"action": action}).status_code

    assert all_done("format") == 422
    _seed(site, "queued", "done")
    assert [all_done(action) for action in ("sleep", "shutdown")] == [409, 409] and calls == []
    assert all_done("remind") == 200
    _tell(site, "UPDATE jobs SET status = 'paused' WHERE job_id = 'j0'")
    assert all_done("sleep") == 409
    _tell(site, "UPDATE jobs SET status = 'failed' WHERE job_id = 'j0'")
    for active in ({"gpu0", "gpu1"}, {"gpu1"}):
        monkeypatch.setattr(site.rt, "_active_job_ids", active)
        assert all_done("shutdown") == 409
    monkeypatch.setattr(site.rt, "_active_job_ids", set())
    monkeypatch.setattr(site.rt, "_pausing_job_ids", {"gpu1"})
    assert all_done("sleep") == 409
    monkeypatch.setattr(site.rt, "_pausing_job_ids", set())
    monkeypatch.setattr(site.rt.prefetch, "has_active_workers", lambda: True)
    assert all_done("shutdown") == 409
    monkeypatch.setattr(site.rt.prefetch, "has_active_workers", lambda: False)
    for work, value in (("_storage_cleaning", True), ("_archive_reads_inflight", 1), ("_name_draft_cancel", object()), ("_mux_active", True)):
        idle = getattr(site.rt, work)
        monkeypatch.setattr(site.rt, work, value)
        assert all_done("shutdown") == 409, work
        monkeypatch.setattr(site.rt, work, idle)
    monkeypatch.setattr("web.runtime.WorkspaceInstanceLock.active_peer_count", lambda _self: 1)
    assert all_done("shutdown") == 409, "another window"
    monkeypatch.setattr("web.runtime.WorkspaceInstanceLock.active_peer_count", lambda _self: 0)
    assert [all_done(action) for action in ("sleep", "shutdown")] == [200, 200]
    assert calls == ["remind", "suspend_computer", "shut_down_computer"]

    def refused() -> None:
        raise OSError("没有权限")

    monkeypatch.setattr("web.app.suspend_computer", refused)
    answer = site.api("POST", "/api/all-done", {"action": "sleep"})
    assert answer.status_code == 500 and "没有权限" in answer.json()["detail"]


def test_cancel_and_delete_leave_alone_what_has_changed_meanwhile(site: Site) -> None:
    _seed(site, "queued", "done")

    def delete(job: str, query: str) -> int:
        return site.api("DELETE", f"/api/jobs/{job}?{query}").status_code

    assert delete("j1", "intent=cancel&run_id=r1") == 409, "it has ended and would be deleted"
    assert delete("j0", "intent=delete&run_id=r0") == 409, "it was started again and would be cancelled"
    assert delete("j1", "intent=delete&run_id=older") == 409
    assert delete("j1", "intent=other") == 422
    assert _statuses(site) == {"j0": "queued", "j1": "done"}
    assert (delete("j0", "intent=cancel&run_id=r0"), delete("j1", "intent=delete&run_id=r1")) == (200, 200)
    assert _statuses(site) == {"j0": "cancelled"}


def test_failed_tasks_can_be_kept_when_the_rest_is_cleared(site: Site) -> None:
    _seed(site, "queued", "failed", "export_failed", "cancelled", "done")
    assert sorted(site.api("DELETE", "/api/jobs?keep_failed=true").json()["removed"]) == ["j3", "j4"]
    assert sorted(site.api("DELETE", "/api/jobs").json()["removed"]) == ["j1", "j2"]


def test_the_window_remembers_its_choices_but_never_old_files(site: Site) -> None:
    for path in ("/", "/style.css", "/js/main.js", "/v1/", "/v1/js/main.js", "/assets/images/whale-girl.webp"):
        answer = site.api("GET", path)
        assert (answer.status_code, answer.headers["cache-control"]) == (200, "no-cache"), path
    source = Path(launcher.__file__).read_text("utf8")
    assert "private_mode=False" in source and "storage_path=str(paths.window_data_dir)" in source
    assert site.ws.window_data_dir.is_relative_to(site.ws.root)


# --- Page ---


@pytest.mark.e2e
def test_one_action_for_several_tasks(site: Site, page: Page) -> None:
    _seed(site, "running", "queued", "queued", "queued", "failed", "failed", "done")
    page.resize(1164, 741)
    page.wait("document.querySelectorAll('.row').length === 6")

    def bar() -> str:
        return page.js(f"(b => b.hidden ? '' : b.innerText.replace(/\\s+/g, ' ').trim())({_el('batch-bar')})")

    def pick(job: str, shift: bool = False) -> None:
        x, y = page.find(f"[data-job-id={job}] .job-pick")
        for event in ("mousePressed", "mouseReleased"):
            page.call("Input.dispatchMouseEvent", type=event, x=x, y=y, button="left", clickCount=1, modifiers=8 if shift else 0)

    def press_ctrl_a() -> None:
        for event in ("keyDown", "keyUp"):
            page.call("Input.dispatchKeyEvent", type=event, key="a", code="KeyA", windowsVirtualKeyCode=65, modifiers=2)

    assert bar() == ""
    pick("j2")
    pick("j5", shift=True)
    assert bar() == "已选 4 项 取消任务 (2) 重试 (2) 更多 删除记录 (2) 全不选"
    page.press("Escape", 27)
    assert bar() == ""
    press_ctrl_a()
    assert bar().startswith("已选 6 项") and page.js(f"{_el('pick-all')}.checked"), "the running task is not part of it"

    # Delete asks, and the answer that has the focus is the harmless one.
    page.press("Delete", 46)
    assert bar() == "删除 3 条记录？字幕文件不会删除。 取消 删除" and page.js("document.activeElement.dataset.act") == "remove-no"
    # The question stays about the tasks it was asked for.
    _tell(site, "UPDATE jobs SET status = 'cancelled' WHERE job_id = 'j3'")
    page.wait("document.querySelector('[data-job-id=j3] .status-pill.cancelled')")
    assert bar().startswith("删除 3 条记录？")
    page.press("Escape", 27)
    assert bar().startswith("已选 6 项") and len(_statuses(site)) == 7
    _tell(site, "UPDATE jobs SET status = 'queued' WHERE job_id = 'j3'")
    page.wait("document.querySelector('[data-job-id=j3] .status-pill.queued')")
    page.click("#batch-bar [data-act=none]")

    page.click("pick-finished")
    assert bar().startswith("已选 3 项") and page.js(f"{_el('pick-all')}.indeterminate")
    page.click("pick-finished")

    # To the front in the order they were in.
    pick("j3")
    pick("j2")
    page.open_job_menu("#batch-bar [data-act=more]")
    page.click("[data-menu-action=batch-next]")
    page.wait("[...document.querySelectorAll('#job-waiting .row')].map(r => r.dataset.jobId).join() === 'j2,j3,j1'")
    pick("j2")
    pick("j4")
    page.click("#batch-bar [data-act=cancel]")
    page.wait("document.querySelector('[data-job-id=j2] .status-pill.cancelled')")
    assert _statuses(site)["j4"] == "failed", "an action leaves alone what it is not for"
    pick("j6")
    page.press("Delete", 46)
    page.click("#batch-bar [data-act=remove-yes]")
    page.wait("!document.querySelector('[data-job-id=j6]')")
    page.click("btn-retry-failed")
    page.wait("document.querySelectorAll('#job-finished .row').length === 1")
    assert _statuses(site) == {"j0": "running", "j1": "queued", "j2": "cancelled", "j3": "queued", "j4": "queued", "j5": "queued"}
    assert page.problems == []


@pytest.mark.e2e
def test_output_examples_and_failed_submission(site: Site, page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    files = [site.root / name for name in ("song.wav", "episode.ass", "book.txt", "table.csv")]
    for path in files:
        path.touch()
    (site.root / "song.srt").touch()
    monkeypatch.setattr("web.app.pick_native_videos", lambda: list(map(str, files)))
    assert page.text("output-format-info") == "按输入自动匹配"
    page.click("drop-zone")
    preview = _el("output-examples")
    page.wait(f"{preview}.textContent.includes('episode.zh.ass')")
    assert "SRT × 1" in page.text("preview-summary")
    assert page.js(
        "(() => { const b = document.querySelector('#preview-summary').getBoundingClientRect();"
        " const panel = document.querySelector('#section-output').getBoundingClientRect();"
        " return b.height >= 18 && b.bottom <= panel.bottom && b.right <= panel.right; })()"
    )
    _seed(site, "running", "queued", "queued")
    page.wait("document.querySelector('[data-job-id=j1] .job-pick')")
    page.click("[data-job-id=j1] .job-pick")
    page.wait(f"!{_el('batch-bar')}.hidden")
    page.click("preview-summary")
    page.wait(f"{_el('preview-detail')}.matches(':popover-open')")
    assert all(name in page.text("output-examples") for name in ("song.1.srt", "book.zh.txt", "table.zh.csv", "编号"))
    page.press("Escape", 27)
    page.wait(f"!{_el('preview-detail')}.matches(':popover-open')")
    assert page.js(f"!{_el('batch-bar')}.hidden")
    page.click("btn-submit")
    page.wait(f"{_el('submit-text')}.textContent === '等待选择'")
    assert page.js(f"{_el('conflict-opt-skip')}.checked")
    page.click("btn-conflict-cancel")
    page.wait(f"!{_el('btn-submit')}.disabled")
    page.enter("output-format", "srt", "change")
    page.wait(f"{preview}.textContent.includes('SRT × 2')")
    assert "ASS" not in page.text("output-examples")
    page.click("preset-anime")
    page.click('#mode-segmented [data-mode="bilingual"]')
    page.wait(f"{preview}.textContent.includes('book.bilingual.txt')")
    page.enter("output-dest", "subfolder", "change")
    page.wait(f"{preview}.textContent.includes('book.txt')")
    assert not (site.root / "译文").exists()
    page.js("window.fetch = ((real) => (url, options) => url === '/api/jobs' && options?.method === 'POST'"
            " ? Promise.resolve(new Response('{}', {status: 409})) : real(url, options))(window.fetch)")
    page.click("btn-submit")
    page.wait("document.querySelector('.toast-item.error')")
    page.wait(f"!{_el('btn-submit')}.disabled && {_el('btn-submit')}.getAttribute('aria-busy') === 'false'")
    assert page.text("submit-count") == "4" and page.text("submit-text") == "开始任务"
    page.click("btn-clear-pending")
    assert not page.text("output-examples") and page.text("output-format-info") == "按输入自动匹配"


@pytest.mark.e2e
def test_start_button_fits_a_full_batch(page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("web.app.pick_native_videos", lambda: [f"D:/clips/{i}.mp4" for i in range(2000)])
    page.click("drop-zone")
    page.wait(f"{_el('btn-submit')}.disabled === false")
    assert "2000" in page.text("btn-submit")
    for folded in (False, True):
        if folded:
            page.click("btn-fold")
            page.wait("document.querySelector('#steps').getAnimations().length === 0")
        for width, height in [(924, 580), (1081, 700), (1164, 741), (1440, 900)]:
            page.resize(width, height)
            if not folded:
                assert page.js("(e => e.scrollWidth <= e.clientWidth)(document.querySelector('.m-in header'))")
                assert page.js(f"{_el('submit-text')}.offsetWidth >= 130 && {_el('submit-text')}.offsetHeight >= 44")
            assert page.js(
                "(button => { const box = button.getBoundingClientRect();"
                " const text = document.createRange(); text.selectNodeContents(document.getElementById('submit-text'));"
                " const label = text.getBoundingClientRect();"
                " return box.width >= 110 && label.left >= box.left && label.right <= box.right &&"
                " label.top >= box.top && label.bottom <= box.bottom; })(document.getElementById('btn-submit'))"
            ), (width, folded)


@pytest.mark.e2e
def test_the_boards_fold_and_stay_usable(site: Site, page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("web.app.pick_native_videos", lambda: [str(site.srt("第1话.srt"))])
    folded = "document.querySelector('.app-shell').classList.contains('folded')"

    def fold() -> None:
        page.click("btn-fold")
        settle()

    def settle() -> None:  # What moves between press and release gets no click.
        page.wait("document.querySelector('#steps').getAnimations().length === 0")

    page.click("preset-anime")
    fold()
    page.click("btn-add-files")
    page.wait("document.querySelectorAll('.pending-item').length === 1")
    briefs = page.js("[...document.querySelectorAll('.tile > span')].map(e => e.textContent)")
    assert briefs == ["1 个待提交", "全是文本，跳过", "本地 ACG，简体中文", "仅译文，源文件所在目录"]
    page.click("btn-submit")
    page.wait("document.querySelector('.status-pill.done')")

    page.load(with_notice=True)
    assert page.js(folded), "kept over a restart"
    page.click("#section-output .tile")
    settle()
    assert not page.js(folded) and page.js("document.activeElement.closest('.sign').id") == "section-output"
    fold()
    page.enter("output-dest", "custom", "change")
    page.click("btn-add-files")
    page.wait("document.querySelectorAll('.pending-item').length === 1")
    page.click("btn-submit")
    page.wait(f"!{folded} && document.activeElement === {_el('f-output-dir')}")
    assert page.problems == []


@pytest.mark.e2e
def test_files_can_be_dropped_anywhere(page: Page) -> None:
    page.js(
        "window.drag = (type) => { const t = new DataTransfer(); t.items.add(new File(['x'], 'a.mp4'));"
        " const e = new DragEvent(type, { dataTransfer: t, bubbles: true, cancelable: true });"
        f" document.querySelector('#log-pane').dispatchEvent(e); return [e.defaultPrevented, {_el('drop-over')}.checkVisibility()]; }}"
    )
    assert page.js("drag('dragenter')") == [True, True]
    assert page.js("drag('drop')") == [True, False]
    page.js("drag('dragover')")
    page.wait(f"!{_el('drop-over')}.checkVisibility()")  # Some drags end without any event.


@pytest.mark.e2e
def test_the_end_of_the_queue(site: Site, page: Page, calls: list[str]) -> None:
    _seed(site, "running", "failed")

    def work(status: str) -> None:
        _tell(site, "UPDATE jobs SET status = ?, updated_at = ? WHERE job_id = 'j0'", status, time.time())
        page.wait(f"document.querySelector('.job-card[data-job-id=j0]').dataset.status === '{status}'")

    def called(*wanted: str) -> bool:
        deadline = time.monotonic() + 5
        while calls != list(wanted) and time.monotonic() < deadline:
            time.sleep(0.02)
        done, calls[:] = calls == list(wanted), []
        return done

    ending = f"{_el('ending-modal')}.checkVisibility()"
    page.wait("document.querySelector('.current-job')")
    work("done")
    assert called("remind") and not page.js(ending)

    page.enter("after-all", "shutdown", "change")
    work("running")
    work("done")
    page.wait(ending)
    for _ in range(3):  # Tab stays in the dialog.
        page.press("Tab", 9)
        assert page.js("document.activeElement.closest('.modal-backdrop')?.id") == "ending-modal"
    page.js(f"{_el('btn-ending-cancel')}.focus()")
    assert page.text("ending-result").startswith("完成 1 个。"), "older records do not count"
    assert page.value("after-all") == "remind", "valid once"
    page.press("Escape", 27)
    assert not page.js(ending) and called("remind")

    page.enter("after-all", "sleep", "change")
    work("running")
    work("done")
    page.wait(ending)
    work("running")  # New work stops it.
    page.wait(f"!{ending}")
    assert called("remind")

    # Emptied by hand: nothing happens, and the choice is not kept for the next queue.
    page.enter("after-all", "shutdown", "change")
    work("cancelled")
    assert page.value("after-all") == "remind" and not page.js(ending)
    work("running")
    page.enter("after-all", "shutdown", "change")
    _tell(site, "DELETE FROM jobs WHERE job_id = 'j0'")
    page.wait("document.querySelectorAll('.job-card').length === 1")
    assert page.value("after-all") == "remind" and not page.js(ending) and calls == []
    _seed(site, "running")
    page.wait("document.querySelector('.job-card[data-job-id=j0]')")

    page.enter("after-all", "sleep", "change")
    work("running")
    work("failed")
    page.wait(ending)
    page.js("(() => { const real = Date.now; Date.now = () => real() + 59500; })()")
    page.wait(f"!{ending}")
    assert called("remind", "suspend_computer")

    page.enter("after-all", "none", "change")
    page.load(with_notice=True)
    assert page.value("after-all") == "none"
    assert page.problems == []


@pytest.mark.e2e
def test_a_background_picture_and_the_old_page(site: Site, page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = site.root / "pics"
    folder.mkdir()
    (folder / "a.png").write_bytes(PNG)
    monkeypatch.setattr("web.app.pick_native_directory", lambda *_a: str(folder))
    drawn = page.js("getComputedStyle(document.documentElement).getPropertyValue('--pic')")
    stored = "JSON.parse(localStorage.getItem('jav_sub.scene') || '{}').pic"
    page.resize(1164, 741)
    page.click("btn-pictures")
    page.click("btn-picture-folder")
    page.wait("document.querySelector('#picture-list [data-pic=\"a.png\"]')")
    page.click('#picture-list [data-pic="own"]')
    page.press("ArrowRight", 39)
    page.wait(f"{stored} === 'a.png' && getComputedStyle(document.documentElement).getPropertyValue('--pic') !== {json.dumps(drawn)}")
    page.press("Escape", 27)
    assert page.js(f"!{_el('picture-pop')}.checkVisibility() && document.activeElement === {_el('btn-pictures')}")
    assert page.problems == []

    # A picture that is gone is replaced by the drawn one, with a word about it.
    deadline = time.monotonic() + 5
    while (folder / "a.png").exists():  # It may just be on its way to the page.
        with contextlib.suppress(PermissionError):
            (folder / "a.png").unlink()
        assert time.monotonic() < deadline
    page.load()
    page.wait(f"{stored} === 'own' && document.querySelector('.toast-item')?.textContent.includes('a.png')")
    page.problems.clear()

    page.click("btn-pictures")
    page.click("btn-old-page")
    page.wait("location.pathname === '/v1/' && document.querySelector('.sidebar-scroll')")
    page.js("location.href = '/'")
    page.wait("location.pathname === '/v1/' && document.querySelector('.sidebar-scroll')")
    page.js("[...document.querySelectorAll('button')].find(b => b.textContent.includes('换到新界面')).click()")
    page.wait("location.pathname === '/' && document.querySelector('.signs')")


@pytest.mark.e2e
def test_board_transparency_leaves_the_picture_sharp_and_the_controls_visible(page: Page) -> None:
    page.wait("document.documentElement.dataset.ready === '1'")
    page.click("btn-pictures")
    assert page.value("picture-clear") == "80"
    page.js("localStorage.setItem('jav_sub.scene', JSON.stringify({clear:100, pic:'own', points:{}}))")
    page.load()
    page.wait("document.documentElement.dataset.ready === '1'")
    page.click("btn-pictures")
    assert page.value("picture-clear") == "80"
    assert page.js("JSON.parse(localStorage.getItem('jav_sub.scene')).clearVersion") == 2
    page.enter("picture-clear", "90")
    assert page.js(f"getComputedStyle({_el('section-source')}, '::before').opacity") == "0.5"
    page.enter("picture-clear", "100")
    page.enter("picture-clear", "100", "change")
    assert page.text("picture-clear-value") == "100%"
    assert page.js(f"getComputedStyle({_el('picture-pop')}).backgroundImage.includes('url(')")
    page.load()
    page.wait("document.documentElement.dataset.ready === '1'")
    assert page.value("picture-clear") == "100"
    assert page.js(f"getComputedStyle({_el('btn-submit')}).opacity === '1'")
    assert page.js(
        "[...document.querySelectorAll('.app-shell .glass:not(.pop)')].every(e => "
        "getComputedStyle(e).backgroundImage === 'none' && getComputedStyle(e, '::before').content === 'none')"
    )
    page.enter("picture-clear", "0")
    assert page.text("picture-clear-value") == "0%"
    assert page.js(f"getComputedStyle({_el('section-source')}).getPropertyValue('--a')") == "1.000"


@pytest.mark.e2e
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_text_on_the_glass_is_legible_in_front_of_the_picture(page: Page, theme: str) -> None:
    """Measured on the pixels: what is really behind each panel, with the tint that was worked out for it."""
    page.js(f"localStorage.setItem('jav_sub.theme', '{theme}')")
    page.load(with_notice=True)
    page.resize(1164, 741)
    page.js("new Promise((done) => setTimeout(done, 400))")
    ink = page.js("getComputedStyle(document.documentElement).getPropertyValue('--fg2').trim()")
    panels = page.js(
        "(all => { for (const e of document.querySelectorAll('.roof *, .sign *, .tasks *')) e.style.visibility = 'hidden';"
        " return all.map(e => e.getBoundingClientRect()).map(b => [b.left + 3, b.top + 3, b.right - 3, b.bottom - 3]); })"
        "([...document.querySelectorAll('.sign, .roof, .tasks')].filter(e => e.checkVisibility()))"
    )
    image = Image.open(io.BytesIO(base64.b64decode(page.call("Page.captureScreenshot", format="png")["data"]))).convert("RGB")
    assert len(panels) >= 6
    for box in panels:
        colours = image.crop([round(v) for v in box]).resize((40, 20), Image.Resampling.NEAREST)
        ratios = sorted(_contrast_ratio(ink, "#%02x%02x%02x" % c) for c in colours.get_flattened_data())
        assert ratios[len(ratios) // 20] >= 4.5, (box, ratios[0])


@pytest.mark.e2e
@pytest.mark.parametrize("size", [(924, 580), (1164, 741), (1536, 826)])
def test_long_names_leave_the_buttons_in_place(site: Site, page: Page, size: tuple[int, int]) -> None:
    page.resize(*size)
    job = {"mode": "zh", "target_lang": "简体中文", "options": {"profile": "jav", "model": "m", "work_name": "长" * 60, "work_terms": 9}}
    jobs = [
        {**job, "id": "a", "status": "running", "progress": 3, "stage": "asr_loading", "stage_label": "准备语音识别引擎 0/1", "video_name": "旅" * 70},
        {**job, "id": "b", "status": "failed", "progress": 30, "error": "原因" * 60, "video_name": "行" * 70},
        *({**job, "id": f"q{i}", "status": "done", "video_name": f"{i}.mp4"} for i in range(300)),
    ]
    page.js(
        "import('/js/jobs.js').then((m) => { const state = m.createJobsState();"
        f" m.applyJobsSnapshot(state, {json.dumps(jobs)}, 1, 1); m.renderJobsView(state, () => {{}}, {{}}); }})"
    )
    for card in ("a", "b", "q0"):
        inside, title = page.js(
            f"(c => [[...c.querySelectorAll('button')].filter(b => b.checkVisibility()).every(b =>"
            " b.getBoundingClientRect().right <= c.getBoundingClientRect().right), c.querySelector('.job-title').offsetWidth])"
            f"({_el(f'.job-card[data-job-id={card}]')})"
        )
        assert inside and title > 25, (card, title)
    # What is being done does not run into the name of the next stage.
    assert page.js(
        "(all => all.every((e, i) => !i || all[i - 1].getBoundingClientRect().right <= e.getBoundingClientRect().left))"
        "([...document.querySelectorAll('.current-job .stage-name')].filter(e => e.checkVisibility()).map(e => {"
        " const r = document.createRange(); r.selectNodeContents(e); return r; }))"
    )
    assert page.js("(e => e.scrollWidth <= e.clientWidth)(document.querySelector('.tasks > header'))")


@pytest.mark.e2e
def test_the_list_of_api_models_is_not_cut_off_by_its_board(site: Site, page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("web.app.fetch_available_models", lambda *_a, **_k: [f"vendor/model-{i}" for i in range(14)])
    page.click("preset-api")
    page.wait_for_setting("translation_backend", "openai")
    page.enter("api-model", "vendor/a-model-with-a-name-that-is-longer-than-its-field-and-scrolls", "change")
    page.click("btn-fetch-models")
    page.wait("document.querySelector('.toast-item')")
    page.click("api-model")
    page.wait(f"{_el('api-model-list')}.checkVisibility()")
    height, seen = page.js(
        f"(e => {{ const b = e.getBoundingClientRect(); return [b.height, [b.top + 6, b.bottom - 6].map(y =>"
        f" e.contains(document.elementFromPoint(b.left + 20, y)))]; }})({_el('api-model-list')})"
    )
    assert height > 150 and seen == [True, True]
    page.click("#api-model-list li:nth-child(2)")
    page.wait(f"!{_el('api-model-list')}.checkVisibility()")
    assert page.value("api-model") == "vendor/model-1"
    page.wait_for_setting("model", "vendor/model-1")
