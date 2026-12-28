"""Work glossaries through the web API and the real page (headless Edge/Chrome).

Queue, runner, translator and archive are real. Only llama-server and the native file dialogs are replaced.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import itertools
import json
import subprocess
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from websockets.sync.client import ClientConnection, connect

from core.errors import AppError
from core.gpu import terminate_process_tree
from pipeline.publisher import publish_job_outputs
from test_browser_e2e import _find_chromium, _free_port
from test_job_options import ANIME, Desk, _wait_until_finished
from web.app import create_app

EPISODE = {
    "ヒンメルが来た。": "辛美尔来了。",
    "フェルン、行こう。": "菲伦，走吧。",
    "フェルンはまだ寝てる。": "菲伦还在睡。",
    "ヒンメルなら大丈夫。": "是辛美尔就没问题。",
}


def _srt(lines: Any) -> str:
    return "".join(f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},900\n{text}\n\n" for i, text in enumerate(lines, 1))


def _sakura(prompt: str) -> str:
    lines = prompt.split("翻译成中文：", 1)[1].strip().split("\n")
    return "\n".join(EPISODE.get(line, "译文") for line in lines)


class Site(Desk):
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        super().__init__(root, monkeypatch)
        # Saving settings would otherwise start downloading the real llama.cpp runtime.
        self.ws.config_file.write_text('{"LLAMACPP_AUTO_DOWNLOAD": "0"}', encoding="utf-8")
        images = self.ws.root / "src" / "assets" / "images"
        images.mkdir(parents=True)
        for image in (Path(__file__).resolve().parents[2] / "src" / "assets" / "images").glob("*"):
            (images / image.name).write_bytes(image.read_bytes())
        self.reply = _sakura
        self.app = create_app(paths=self.ws, start_background_probes=False)
        self.rt = self.app.state.runtime
        self._runtimes.append(self.rt)

    def api(self, method: str, path: str, body: Any = None) -> httpx.Response:
        async def send() -> httpx.Response:
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
                return await client.request(method, path, json=body)

        return asyncio.run(send())

    def finished_episode(self) -> str:
        path = self.root / "第1话.srt"
        path.write_text(_srt(EPISODE), encoding="utf-8")
        [job_id] = self.rt.submit_user_paths([path], mode="zh")["ids"]
        assert _wait_until_finished(self.rt)[job_id]["status"] == "done"
        return job_id


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Site]:
    made = Site(tmp_path, monkeypatch)
    yield made
    made.close()


def test_work_routes_never_overwrite_silently(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"name": "葬送的芙莉莲", "terms": "ヒンメル->辛美尔 #人名"}
    work = site.api("POST", "/api/works", body).json()
    url = f"/api/works/{work['id']}"
    assert site.api("GET", url).json() == work
    same_name = site.api("POST", "/api/works", body)
    assert (same_name.status_code, same_name.json()["code"]) == (409, "WORK_NAME_EXISTS")

    chosen = site.api("POST", "/api/settings", {"SAKURA_WORK_ID": work["id"]}).json()
    assert (chosen["work_id"], chosen["works"]) == (work["id"], [{"id": work["id"], "name": body["name"], "count": 1}])

    empty = site.api("PUT", url, {"name": "芙莉莲", "terms": "", "revision": work["revision"]}).json()
    assert empty["count"] == 0
    stale = site.api("PUT", url, {**body, "revision": work["revision"]})
    assert (stale.status_code, stale.json()["code"]) == (409, "WORK_STALE")
    invalid = site.api("PUT", url, {"name": "芙莉莲", "terms": "アイゼン->艾泽\n没有箭头", "revision": empty["revision"]})
    assert invalid.status_code == 400 and "第 2 行" in invalid.json()["detail"]
    assert site.api("GET", url).json() == empty

    monkeypatch.setattr("web.app.pick_native_directory", lambda *_a: str(site.root))
    exported = Path(site.api("POST", f"{url}/export").json()["path"])
    assert exported.parent == site.root and "芙莉莲" in exported.read_text(encoding="utf-8-sig")
    monkeypatch.setattr("web.app.pick_native_directory", lambda *_a: None)
    assert site.api("POST", f"{url}/export").json() == {"path": ""}

    assert site.api("GET", "/api/works/unknown").status_code == 404
    assert site.api("POST", "/api/settings", {"SAKURA_WORK_ID": "unknown"}).status_code == 404
    assert site.api("GET", "/api/settings").json()["work_id"] == work["id"]
    assert site.api("DELETE", f"{url}?revision={work['revision']}").status_code == 409
    assert site.api("DELETE", f"{url}?revision={empty['revision']}").status_code == 200
    after = site.api("GET", "/api/settings").json()
    assert (after["works"], after["work_id"]) == ([], "")


def test_a_damaged_glossary_file_is_reported_without_blocking_settings(site: Site) -> None:
    (site.ws.config_dir / "anime_glossaries.json").write_text("{broken", encoding="utf-8")
    settings = site.api("GET", "/api/settings")
    assert settings.status_code == 200 and settings.json()["works"] == [] and settings.json()["works_error"]
    assert site.api("POST", "/api/settings", {"TRANSLATION_STYLE": "口语"}).status_code == 200


def test_candidates_come_from_a_finished_job_or_uploaded_content_never_a_path(site: Site) -> None:
    site.rt.settings.save(ANIME)
    job = site.finished_episode()
    known = {"glossary": "フェルン->菲伦 #人名"}
    from_job = site.api("POST", "/api/term-candidates", {"job_id": job, **known}).json()
    assert from_job["cue_count"] == 4
    assert [(r["source"], r["count"], r["target"], r["current"]) for r in from_job["rows"]] == [
        ("ヒンメル", 2, "辛美尔", ""),
        ("フェルン", 2, "菲伦", "菲伦 #人名"),
    ]

    content = base64.b64encode(_srt(EPISODE).encode("shift_jis")).decode()
    from_file = site.api("POST", "/api/term-candidates", {"srt_base64": content}).json()
    assert [(r["source"], r["target"]) for r in from_file["rows"]] == [("ヒンメル", ""), ("フェルン", "")]
    assert site.rt.works.list_all() == []

    path = str(site.root / "第1话.srt")
    for body, status in (({"path": path}, 400), ({"srt_base64": path}, 400), ({"job_id": path}, 404)):
        assert site.api("POST", "/api/term-candidates", body).status_code == status


def test_candidates_come_from_a_video_that_was_only_recognised(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    def recognise(job_id: str, claimed_job: Any = None, **_kwargs: Any) -> None:
        published = publish_job_outputs(
            site.ws,
            job_id=job_id,
            run_id=str(claimed_job["run_id"]),
            video_path=Path(claimed_job["video_path"]),
            target_srt_path=Path(claimed_job["output_path"]),
            mode="ja_only",
            target_lang="简体中文",
            cues=[{"start": i, "end": i + 0.9, "speaker": "S01", "text": text} for i, text in enumerate(EPISODE)],
            translations=None,
            run_log_path=None,
        )
        folder = str(published.generation_dir)
        site.rt.store.finish_run(job_id, claimed_job["run_id"], status="done", generation_dir=folder)

    monkeypatch.setattr(site.rt.runner, "execute_job", recognise)
    video = site.root / "第2话.mp4"
    video.write_bytes(b"video")
    [job] = site.rt.submit_user_paths([video], mode="ja_only")["ids"]
    assert _wait_until_finished(site.rt)[job]["status"] == "done"
    rows = site.api("POST", "/api/term-candidates", {"job_id": job}).json()["rows"]
    assert [(r["source"], r["count"], r["target"]) for r in rows] == [("ヒンメル", 2, ""), ("フェルン", 2, "")]


def test_name_drafts_say_why_they_cannot_run(site: Site) -> None:
    body = {"sources": ["ヒンメル"]}
    not_anime = site.api("POST", "/api/term-candidates/draft-names", body)
    assert (not_anime.status_code, not_anime.json()["code"]) == (400, "SAKURA_UNAVAILABLE")
    site.rt.settings.save(ANIME)
    site.reply = lambda _prompt: "辛美尔"
    assert site.api("POST", "/api/term-candidates/draft-names", body).json() == {"names": ["辛美尔"]}


def test_jav_candidates_are_only_a_preview(site: Site) -> None:
    rows = site.api("POST", "/api/jav-candidates", {"glossary": "SNS-社群"}).json()["rows"]
    assert [r["current"] for r in rows if r["source"] == "SNS"] == ["SNS -> 社群"]
    assert len(rows) == 5 and all(r["reason"] and r["risk"] for r in rows)
    assert site.api("GET", "/api/settings").json()["custom_glossary"] == ""


class Page:
    """Just enough of the DevTools protocol to use the page like a person does."""

    ids = itertools.count(1)

    def __init__(self, connection: ClientConnection, url: str) -> None:
        self.connection = connection
        self.url = url
        self.problems: list[Any] = []
        self.call("Runtime.enable")
        self.call("Network.enable")

    def call(self, method: str, **params: Any) -> Any:
        sent = next(self.ids)
        self.connection.send(json.dumps({"id": sent, "method": method, "params": params}))
        while True:
            message = json.loads(self.connection.recv(timeout=20))
            if message.get("id") == sent:
                assert "error" not in message, message
                return message["result"]
            event, details = message.get("method"), message.get("params") or {}
            if event == "Runtime.exceptionThrown" or (
                event == "Runtime.consoleAPICalled" and details.get("type") == "error"
            ):
                self.problems.append(details)
            elif event == "Network.responseReceived" and details["response"]["status"] >= 400:
                self.problems.append((details["response"]["status"], details["response"]["url"].split("/api/")[-1]))

    def load(self, *, with_notice: bool = False) -> None:
        """Open the page, or open it again as a restart of the window would."""
        self.js("window.isOldPage = true")
        opened = self.call("Page.navigate", url=self.url)
        assert "errorText" not in opened, opened
        self.wait(f"!window.isOldPage && {_el('conn-dot')}?.classList.contains('connected')")
        if with_notice:
            self.wait_for_notice()
        self.js(f"{_el('panel-translation')}.open = true")

    def wait_for_notice(self) -> None:
        """An empty workspace lacks components. The sidebar says so once they are checked, which moves its cards."""
        self.wait(f"!{_el('panel-model-requirements')}.hidden")

    def resize(self, width: int, height: int) -> None:
        self.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)

    def js(self, expression: str) -> Any:
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        assert "exceptionDetails" not in result, result["exceptionDetails"]
        return result["result"].get("value")

    def wait(self, condition: str) -> None:
        deadline = time.monotonic() + 15.0
        while not self.js(f"Boolean({condition})"):
            assert time.monotonic() < deadline, f"timed out waiting for {condition}; page problems: {self.problems}"
            time.sleep(0.03)

    def click(self, element_id: str) -> None:
        """A real mouse click at once, which fails when anything lies on top. `element.click()` would not notice."""
        self.mouse(*self.find(element_id), "mousePressed", "mouseReleased")

    def mouse(self, x: float, y: float, *events: str) -> None:
        for event in events:
            button = "none" if event == "mouseMoved" else "left"
            self.call("Input.dispatchMouseEvent", type=event, x=x, y=y, button=button, clickCount=1)

    def find(self, element_id: str) -> tuple[float, float]:
        """Scroll to an element that can be used and return its centre."""
        self.wait(f"(e => !e.disabled && e.checkVisibility() && !e.closest('[inert]'))({_el(element_id)})")
        x, y, on_top = self.js(
            "(e => { e.scrollIntoView({block: 'nearest'}); const box = e.getBoundingClientRect();"
            " const x = box.x + box.width / 2, y = box.y + box.height / 2, top = document.elementFromPoint(x, y);"
            f" return [x, y, e.contains(top) ? '' : String(top && top.outerHTML)]; }})({_el(element_id)})"
        )
        assert not on_top, f"{element_id} is covered by {on_top[:200]}"
        return x, y

    def buttons_under_a_toast(self) -> list[str]:
        """Buttons of the topmost dialog that a toast lies on, even partly."""
        return self.js(
            "(() => { const box = (e) => e.getBoundingClientRect();"
            " const toasts = [...document.querySelectorAll('.toast-item')].map(box);"
            " const dialog = [...document.querySelectorAll('.modal-backdrop:not([hidden])')].at(-1);"
            " const on = (a, b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;"
            " return [...dialog.querySelectorAll('button')].filter(b => b.checkVisibility() && toasts.some(t => on(t, box(b))))"
            ".map(b => b.id); })()"
        )

    def text(self, element_id: str) -> str:
        return self.js(f"{_el(element_id)}.textContent")

    def value(self, element_id: str) -> str:
        return self.js(f"{_el(element_id)}.value")

    def enter(self, element_id: str, text: str, event: str = "input") -> None:
        self.js(f"(e => {{ e.value = {json.dumps(text)}; e.dispatchEvent(new Event('{event}')); }})({_el(element_id)})")

    def choose_file(self, element_id: str, name: str, content: str) -> None:
        self.js(
            f"(e => {{ const t = new DataTransfer(); t.items.add(new File([{json.dumps(content)}], {json.dumps(name)}));"
            f" e.files = t.files; e.dispatchEvent(new Event('change')); }})({_el(element_id)})"
        )

    def review_rows(self) -> list[list[Any]]:
        """[source, wording, ticked, can be ticked] of the open review list."""
        self.wait(f"!{_el('review-modal')}.hidden")
        return self.js(
            "[...document.querySelectorAll('#review-rows tr')].map(tr => { const [box, name] = tr.querySelectorAll('input');"
            " return [tr.querySelector('.review-source').textContent, name.value, box.checked, !box.disabled]; })"
        )

    def set_row(self, source: str, *, name: str | None = None, ticked: bool | None = None) -> None:
        self.js(
            f"(() => {{ const tr = [...document.querySelectorAll('#review-rows tr')]"
            f".find(r => r.querySelector('.review-source').textContent === {json.dumps(source)});"
            " const [box, name] = tr.querySelectorAll('input');"
            + (f" name.value = {json.dumps(name)}; name.dispatchEvent(new Event('input'));" if name is not None else "")
            + (f" if (box.checked !== {json.dumps(ticked)}) box.click();" if ticked is not None else "")
            + "})()"
        )

    def open_works(self) -> None:
        self.click("btn-manage-works")
        self.wait_for_editor()

    def save_work(self) -> None:
        self.click("btn-work-save")
        self.wait_for_editor()

    def wait_for_editor(self) -> None:
        self.wait(f"!{_el('work-modal')}.hidden && !document.querySelector('#work-modal [inert]')")

    def cards(self) -> dict[str, tuple[str, str]]:
        found = self.js(
            "[...document.querySelectorAll('.job-card')].map(c => ['.job-title', '.job-meta-tag', '.status-pill']"
            ".map(s => c.querySelector(s).textContent))"
        )
        return {title: (tag, status) for title, tag, status in found}


def _el(element_id: str) -> str:
    return f"document.getElementById('{element_id}')"


@pytest.fixture(scope="module")
def browser(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ClientConnection]:
    """One browser for all tests here. Edge closed within a second of starting leaves helper processes behind."""
    executable = _find_chromium()
    if executable is None:
        pytest.skip("No Edge/Chrome binary available")
    port = _free_port()
    process = subprocess.Popen(
        [
            str(executable),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-back-forward-cache",  # A cached page would keep its event stream open.
            f"--user-data-dir={tmp_path_factory.mktemp('browser')}",
            f"--remote-debugging-port={port}",
            "--window-size=1180,780",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        target = ""
        deadline = time.monotonic() + 20.0
        while not target:
            assert time.monotonic() < deadline, "browser did not start"
            with contextlib.suppress(OSError):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1) as response:
                    targets = json.load(response)
                    target = next((t["webSocketDebuggerUrl"] for t in targets if t["type"] == "page"), "")
            time.sleep(0.03)
        with connect(target, max_size=None) as connection:
            yield connection
    finally:
        terminate_process_tree(process)


@pytest.fixture
def page(site: Site, browser: ClientConnection) -> Iterator[Page]:
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(site.app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started:
        assert time.monotonic() < deadline, "server did not start"
        time.sleep(0.01)
    opened = Page(browser, f"http://127.0.0.1:{port}/")
    opened.resize(924, 580)  # The smallest desktop window is 940x620 with its frame.
    opened.load(with_notice=True)
    yield opened
    opened.call("Page.navigate", url="about:blank")
    server.should_exit = True
    thread.join(timeout=10)


@pytest.mark.e2e
def test_work_is_created_imported_into_and_protected_while_editing(site: Site, page: Page) -> None:
    works = site.rt.works
    assert page.js(f"{_el('work-field')}.hidden")
    page.click("preset-anime")
    page.open_works()
    page.enter("work-name", "葬送的芙莉莲")
    page.enter("work-terms", "ヒンメル->辛美尔 #人名\nハイター->海塔")
    assert page.text("work-state") == "有未保存的修改"
    page.save_work()
    [work] = works.list_all()
    # A new work is picked at once, and the page says that this choice still has to be saved.
    assert page.value("anime-work") == work["id"] and page.text("work-note").startswith("未保存")
    page.click("btn-work-close")
    page.click("btn-save-translation")
    page.wait(f"{_el('work-note')}.textContent.startsWith('已保存。新任务使用「葬送的芙莉莲」的 2 条术语')")
    assert site.rt.settings.current().raw("SAKURA_WORK_ID") == work["id"]

    page.open_works()
    assert page.js(f"{_el('work-import-file')}.accept") == ".txt"
    page.choose_file("work-import-file", "芙莉莲.txt", "ヒンメル->欣梅尔\nハイター->海塔\nフェルン->菲伦 #人名\n坏行")
    assert page.review_rows() == [
        ["ヒンメル", "欣梅尔", False, True],
        ["ハイター", "海塔", False, False],
        ["フェルン", "菲伦", True, True],
    ]
    assert "有 1 行用不了" in page.text("review-note")
    page.click("btn-review-confirm")
    page.wait(f"{_el('work-terms')}.value.includes('菲伦')")
    assert page.value("work-terms") == "ヒンメル->辛美尔 #人名\nハイター->海塔\nフェルン->菲伦 #人名"
    page.choose_file("work-import-file", "芙莉莲.txt", "ヒンメル->欣梅尔")
    page.review_rows()
    page.set_row("ヒンメル", ticked=True)
    page.click("btn-review-confirm")
    page.wait(f"{_el('work-terms')}.value.includes('欣梅尔')")

    # Leaving asks first. Nothing imported is stored before 保存词表.
    page.js("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'}))")
    page.wait(f"!{_el('work-confirm')}.hidden")
    page.click("btn-work-confirm-no")
    assert not page.js(f"{_el('work-modal')}.hidden") and works.get(work["id"])["count"] == 2
    page.save_work()
    stored = works.get(work["id"])
    assert stored["count"] == 3 and "欣梅尔" in stored["terms"]

    # The same work was changed elsewhere meanwhile: the text stays in the editor and nothing is overwritten.
    works.update(work["id"], name=work["name"], terms="ヒンメル->别处改的", revision=stored["revision"])
    page.enter("work-terms", "ヒンメル->这里改的")
    page.save_work()
    assert page.js(f"!{_el('work-error')}.hidden") and page.value("work-terms") == "ヒンメル->这里改的"
    assert works.get(work["id"])["terms"] == "ヒンメル->别处改的"
    assert page.problems == [(409, f"works/{work['id']}")]


@pytest.mark.e2e
def test_extracted_names_are_stored_only_after_review_and_save(site: Site, page: Page) -> None:
    site.rt.settings.save(ANIME)
    site.finished_episode()
    page.load(with_notice=True)
    page.open_works()
    page.enter("work-name", "葬送的芙莉莲")
    page.click("btn-work-extract")
    page.click("btn-work-extract-job")
    assert page.review_rows() == [["ヒンメル", "辛美尔", False, True], ["フェルン", "菲伦", False, True]]
    assert page.js(f"{_el('btn-review-confirm')}.disabled")
    page.set_row("ヒンメル", name="欣梅尔")
    page.click("btn-review-confirm")
    page.wait(f"{_el('work-terms')}.value === 'ヒンメル->欣梅尔'")
    assert site.rt.works.list_all() == []
    page.save_work()
    assert site.rt.works.list_all()[0]["terms"] == "ヒンメル->欣梅尔"

    # A subtitle without a translation has no names yet. The local model drafts them, still unticked.
    answers: list[Any] = [AppError("LLM_FAILED", "模型没有启动"), "菲伦"]

    def draft(_prompt: str) -> str:
        answer = answers.pop(0)
        if isinstance(answer, AppError):
            raise answer
        return answer

    site.reply = draft
    page.choose_file("work-srt-file", "第2话.srt", _srt(EPISODE))
    untranslated = [["ヒンメル", "", False, False], ["フェルン", "", False, True]]
    assert page.review_rows() == untranslated
    page.click("btn-review-draft")
    page.wait(f"{_el('review-error')}.textContent === '模型没有启动' && !{_el('btn-review-draft')}.disabled")
    assert page.review_rows() == untranslated
    page.click("btn-review-draft")
    page.wait(f"{_el('btn-review-draft')}.hidden && {_el('review-error')}.hidden")
    assert page.review_rows()[1] == ["フェルン", "菲伦", False, True]
    page.click("btn-review-cancel")
    page.wait_for_editor()
    assert page.value("work-terms") == "ヒンメル->欣梅尔"
    assert [url for _, url in page.problems] == ["term-candidates/draft-names"]


@pytest.mark.e2e
@pytest.mark.parametrize("size", [(965, 620), (924, 580)])
def test_messages_never_cover_the_dialog_buttons(
    site: Site, page: Page, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]
) -> None:
    """Every click lands right after a message appears. Waiting for it to go away would hide the problem."""
    monkeypatch.setattr("web.app.pick_native_directory", lambda *_a: str(site.root))
    page.resize(*size)
    site.rt.settings.save(ANIME)
    site.finished_episode()
    page.load(with_notice=True)
    # Another part of the app has something to report during all of this.
    page.js("import('/js/dom.js').then((dom) => dom.showToast('已封装 MKV -> 第1话.sub.mkv', 'ok', 60000))")
    page.open_works()
    assert page.buttons_under_a_toast() == []
    page.enter("work-name", "葬送的芙莉莲")
    page.click("btn-work-extract")
    page.click("btn-work-extract-job")
    page.review_rows()
    page.set_row("ヒンメル", name="", ticked=True)
    page.click("btn-review-confirm")
    assert page.text("review-error") == "「ヒンメル」还没有译名，请填写或取消勾选。"
    assert page.buttons_under_a_toast() == []
    page.set_row("ヒンメル", name="辛美尔")
    page.click("btn-review-confirm")
    page.wait_for_editor()
    assert page.text("work-notice") == "已放入 1 条，保存后生效"
    page.save_work()
    assert [work["terms"] for work in site.rt.works.list_all()] == ["ヒンメル->辛美尔"]
    assert page.text("work-notice") == "已保存，共 1 条术语"
    page.click("btn-work-export")
    page.wait_for_editor()
    assert page.text("work-notice").startswith(f"已导出到 {site.root}")
    page.enter("work-terms", "ヒンメル->欣梅尔")
    assert page.text("work-notice") == ""
    page.save_work()
    assert [work["terms"] for work in site.rt.works.list_all()] == ["ヒンメル->欣梅尔"]
    assert page.js("document.querySelectorAll('.toast-item').length") == 1
    page.click("btn-work-cancel")
    assert page.js(f"{_el('work-modal')}.hidden") and page.problems == []


@pytest.mark.e2e
@pytest.mark.parametrize("size", [(735, 463), (1164, 741), (3072, 1650)])
def test_the_first_click_works_when_the_component_notice_arrives_meanwhile(
    site: Site, page: Page, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]
) -> None:
    """Checking the components can take seconds after a start. The notice must not move what is being clicked.

    The sizes are the smallest desktop window on a scaled screen, the default window and one in which everything fits.
    """
    answer = threading.Event()
    check = site.rt.model_readiness

    def slow_check(**kwargs: Any) -> Any:
        assert answer.wait(timeout=20.0)
        return check(**kwargs)

    def click(element_id: str, *, folded: bool = False) -> tuple[float, float]:
        answer.clear()
        page.load()
        if folded:
            page.js(f"{_el(element_id)}.open = false")
        x, y = page.find(element_id)
        page.mouse(x, y, "mouseMoved", "mousePressed")
        assert page.js(f"{_el('panel-model-requirements')}.hidden")
        answer.set()
        page.wait_for_notice()
        page.mouse(x, y, "mouseReleased")
        return x, y

    monkeypatch.setattr(site.rt, "model_readiness", slow_check)
    monkeypatch.setattr("web.app.pick_native_videos", lambda: [str(site.srt("第1话.srt"))])
    page.resize(*size)
    click("drop-zone")
    page.wait(f"!{_el('btn-submit')}.disabled")
    click("panel-translation", folded=True)
    assert page.js(f"{_el('panel-translation')}.open"), "the first click missed the folded translation heading"
    x, y = click("preset-anime")
    assert page.js(f"{_el('preset-anime')}.getAttribute('aria-pressed')") == "true"
    # 日漫 has fewer settings than JAV, which does not move the button either. The notice is on screen.
    assert page.js(f"{_el('preset-anime')}.contains(document.elementFromPoint({x}, {y}))")
    assert page.js(
        f"{_el('panel-model-requirements')}.getBoundingClientRect().bottom"
        " > document.querySelector('.sidebar-scroll').getBoundingClientRect().top + 20"
    )


@pytest.mark.e2e
def test_the_sidebar_scrolls_for_a_notice_only_to_keep_visible_settings_in_place(page: Page) -> None:
    side, settings = "document.querySelector('.sidebar-scroll')", _el("panel-translation")

    def model_update(state: str) -> None:
        page.js(f"import('/js/settings.js').then((m) => m.syncModelUpdatePanel({state}))")

    page.mouse(900, 5, "mouseMoved")
    model_update("{show_sidebar_notice: true}")
    # The settings were still closed when the first notice came, and are below the visible part now.
    assert page.js(f"{side}.scrollTop") == 0

    model_update("null")
    page.resize(3072, 1650)  # Everything fits here, so scrolling needs extra room.
    top = page.js(f"{settings}.getBoundingClientRect().top")
    model_update("{show_sidebar_notice: true}")
    assert page.js(f"{side}.scrollTop") > 20
    assert abs(page.js(f"{settings}.getBoundingClientRect().top") - top) < 1

    page.resize(924, 580)
    page.js(f"{side}.scrollTop = {side}.scrollHeight")
    space = f"{side}.getBoundingClientRect().bottom - {side}.lastElementChild.getBoundingClientRect().bottom"
    assert round(page.js(space)) == 16, "the extra room is left as empty space"
    model_update("null")
    page.resize(3072, 1650)
    assert page.js(f"{side}.scrollTop") == 0, "everything fits again, but the top is hidden"
    model_update("{show_sidebar_notice: true}")
    page.js(f"{settings}.open = false")
    assert page.js(f"{side}.scrollTop") == 0


@pytest.mark.e2e
def test_queued_cards_keep_their_mode_and_work_when_the_page_switches(
    site: Site, page: Page, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = site.rt.works.create("葬送的芙莉莲", "ヒンメル->辛美尔")
    files = [site.srt("第1话.srt"), site.srt("SSIS-588.srt"), site.srt("第2话.srt", "フェルンはどこ？")]
    picks = [str(path) for path in files]
    monkeypatch.setattr("web.app.pick_native_videos", lambda: [picks.pop(0)])
    release = threading.Event()

    def held(_prompt: str) -> str:
        assert release.wait(timeout=20.0)
        return "译文。"

    site.reply = held

    def submit(title: str) -> None:
        page.click("drop-zone")
        page.click("btn-submit")
        page.wait(f"[...document.querySelectorAll('.job-title')].some(t => t.textContent === '{title}')")

    page.click("preset-anime")
    page.click("btn-save-translation")
    page.wait(f"{_el('anime-work')}.options.length === 2")
    page.enter("anime-work", work["id"], "change")
    submit("第1话.srt")  # Unsaved choices are saved by starting the job.
    page.click("preset-jav")
    submit("SSIS-588.srt")
    page.load(with_notice=True)
    page.wait("document.querySelectorAll('.job-card').length === 2")
    tags = {title: tag for title, (tag, _) in page.cards().items()}
    assert "本地 ACG · 葬送的芙莉莲" in tags["第1话.srt"] and "本地影视" in tags["SSIS-588.srt"]
    release.set()
    _wait_until_finished(site.rt)
    assert [model for model, _ in site.requests] == ["sakura.gguf", "hy-mt3.gguf"]
    assert ["辛美尔" in prompt for _, prompt in site.requests] == [True, False]

    def broken(_prompt: str) -> str:
        raise AppError("LLM_FAILED", "模型没有启动")

    site.reply = broken
    submit("第2话.srt")
    page.wait("document.querySelector('.status-pill.failed')")
    assert "本地影视" in page.cards()["第2话.srt"][0]
    page.click("preset-anime")
    site.reply = lambda _prompt: "译文。"
    page.js("[...document.querySelectorAll('.job-actions button')].find(b => b.textContent === '按当前设置重试').click()")
    page.wait("document.querySelectorAll('.status-pill.done').length === 3")
    assert "本地 ACG · 葬送的芙莉莲" in page.cards()["第2话.srt"][0] and site.requests[-1][0] == "sakura.gguf"
    assert page.problems == []


@pytest.mark.e2e
def test_jav_candidates_are_appended_after_the_users_own_terms(site: Site, page: Page) -> None:
    page.click("btn-toggle-style-tune")
    page.enter("api-glossary", "SNS->社群")
    page.click("btn-jav-candidates")
    rows = page.review_rows()
    assert [row[0] for row in rows if not row[3]] == ["SNS"] and not any(row[2] for row in rows)
    page.click("btn-review-cancel")
    assert page.value("api-glossary") == "SNS->社群"

    page.click("btn-jav-candidates")
    page.review_rows()
    page.set_row("すごい匂い", ticked=True)
    page.click("btn-review-confirm")
    page.wait(f"{_el('api-glossary')}.value === 'SNS->社群\\nすごい匂い->味道好重'")
    assert site.rt.settings.current().raw("TRANSLATION_CUSTOM_GLOSSARY") == ""
    page.click("btn-save-translation")
    page.wait(f"{_el('btn-save-translation')}.textContent === '保存翻译设置'")
    assert site.rt.settings.current().raw("TRANSLATION_CUSTOM_GLOSSARY").startswith("SNS")
    page.click("preset-anime")
    assert page.js(f"{_el('translation-style-field')}.hidden && {_el('btn-jav-candidates')}.hidden")
    assert page.problems == []
