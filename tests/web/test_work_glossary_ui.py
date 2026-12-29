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

    chosen = site.api("POST", "/api/settings", {"SAKURA_WORK_ID": work["id"], "HYMT_WORK_ID": work["id"]}).json()
    assert chosen["hymt_work_id"] == work["id"]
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
    assert site.api("POST", "/api/settings", {"HYMT_WORK_ID": "unknown"}).status_code == 404
    assert site.api("GET", "/api/settings").json()["work_id"] == work["id"]
    assert site.api("DELETE", f"{url}?revision={work['revision']}").status_code == 409
    assert site.api("DELETE", f"{url}?revision={empty['revision']}").status_code == 200
    after = site.api("GET", "/api/settings").json()
    assert (after["works"], after["work_id"], after["hymt_work_id"]) == ([], "", "")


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

    def wait_for_notice(self) -> None:
        """An empty workspace lacks components. The sidebar says so once they are checked."""
        self.wait(f"!{_el('panel-model-requirements')}.hidden")

    def resize(self, width: int, height: int) -> None:
        self.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)

    def js(self, expression: str) -> Any:
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        assert "exceptionDetails" not in result, result["exceptionDetails"]
        return result["result"].get("value")

    def wait(self, condition: str) -> None:
        deadline = time.monotonic() + 15.0
        while not self.js(f"Promise.resolve({condition}).then(Boolean)"):
            assert time.monotonic() < deadline, f"timed out waiting for {condition}; page problems: {self.problems}"
            time.sleep(0.03)

    def click(self, element_id: str) -> None:
        """A real mouse click at once, which fails when anything lies on top. `element.click()` would not notice."""
        self.mouse(*self.find(element_id), "mousePressed", "mouseReleased")

    def open_job_menu(self, button: str) -> None:
        """Scrolling closes the menu, also when the event for it comes a frame after the click."""
        self.find(button)
        self.js("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(() => done())))")
        self.click(button)
        self.wait(_el(".job-more-menu"))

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

    def wait_for_setting(self, key: str, value: Any) -> None:
        self.wait(f"(async () => (await (await fetch('/api/settings')).json()).{key} === {json.dumps(value)})()")

    def press(self, key: str, code: int) -> None:
        for event in ("keyDown", "keyUp"):
            self.call("Input.dispatchKeyEvent", type=event, key=key, code=key, windowsVirtualKeyCode=code)

    def pages(self) -> list[str]:
        """Categories of the open settings dialog, the shown one first in brackets."""
        return self.js(
            "(all => [`[${all.find(b => b.getAttribute('aria-current') === 'true').textContent}]`, ...all.map(b => b.textContent)])"
            "([...document.querySelectorAll('.settings-nav button:not([hidden])')])"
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
            "[...document.querySelectorAll('.job-card')].map(c => [c.querySelector('.job-title').textContent,"
            # Only what the row has room for, wherever the row itself is scrolled to.
            " (m => [...m.children].filter(s => s.offsetWidth && s.getBoundingClientRect().left + 8"
            " < m.getBoundingClientRect().right).map(s => s.textContent).join(' · '))(c.querySelector('.job-meta-tag')),"
            " c.querySelector('.status-pill').textContent])"
        )
        return {title: (tag, status) for title, tag, status in found}


def _el(element: str) -> str:
    """An element by its id, or by a selector for what has none."""
    if element.replace("-", "").isalnum():
        return f"document.getElementById('{element}')"
    return f"document.querySelector({json.dumps(element)})"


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
def test_local_modes_share_works_but_keep_independent_choices(site: Site, page: Page) -> None:
    page.open_works()
    page.enter("work-name", "共用词表")
    page.enter("work-terms", "ヒンメル->辛美尔 #人名")
    page.save_work()
    [work] = site.rt.works.list_all()
    page.wait_for_setting("hymt_work_id", work["id"])
    page.click("btn-work-close")
    page.click("preset-anime")
    assert page.value("anime-work") == ""
    page.enter("anime-work", work["id"], "change")
    page.wait_for_setting("work_id", work["id"])
    page.click("preset-api")
    assert page.js(f"{_el('work-field')}.hidden")
    page.click("preset-jav")
    assert page.value("hymt-work") == work["id"]
    # Other target languages cannot use Chinese names, but the choice stays.
    page.enter("api-target-lang", "English", "change")
    page.wait_for_setting("target_lang", "English")
    assert page.js(f"{_el('hymt-work')}.disabled") and "只用于中文译文" in page.text("work-warning")
    assert page.value("hymt-work") == work["id"] == site.rt.settings.current().raw("HYMT_WORK_ID")
    page.enter("api-target-lang", "简体中文", "change")
    page.wait_for_setting("target_lang", "简体中文")
    assert not page.js(f"{_el('hymt-work')}.disabled") and page.js(f"{_el('work-warning')}.hidden")
    page.enter("hymt-work", "", "change")
    page.wait_for_setting("hymt_work_id", "")
    page.click("preset-anime")
    assert page.value("anime-work") == work["id"]


@pytest.mark.e2e
def test_work_is_created_imported_into_and_protected_while_editing(site: Site, page: Page) -> None:
    works = site.rt.works
    assert page.js(f"!{_el('work-field')}.hidden")
    page.click("preset-anime")
    page.open_works()
    page.enter("work-name", "葬送的芙莉莲")
    page.enter("work-terms", "ヒンメル->辛美尔 #人名\nハイター->海塔")
    assert page.text("work-state") == "有未保存的修改"
    page.save_work()
    [work] = works.list_all()
    # A new work is picked at once, like any other choice in the sidebar.
    assert page.value("anime-work") == work["id"]
    page.wait_for_setting("work_id", work["id"])
    assert page.text("work-note").startswith("新任务使用「葬送的芙莉莲」的 2 条术语")
    page.click("btn-work-close")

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

    def click(element_id: str) -> tuple[float, float]:
        answer.clear()
        page.load()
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
    for opener in ("btn-open-translation", "btn-open-subtitle"):
        click(opener)
        assert not page.js(f"{_el('settings-modal')}.hidden"), f"the first click missed {opener}"
    x, y = click("preset-anime")
    assert page.js(f"{_el('preset-anime')}.getAttribute('aria-pressed')") == "true"
    # ACG has other settings than 影视, which does not move the button either.
    assert page.js(f"{_el('preset-anime')}.contains(document.elementFromPoint({x}, {y}))")


@pytest.mark.e2e
@pytest.mark.parametrize("size", [(735, 463), (924, 580), (1164, 741), (3072, 1650)])
def test_the_first_click_works_when_a_notice_that_is_there_changes(page: Page, size: tuple[int, int]) -> None:
    update = "{show_sidebar_notice: true, can_update: true, notice_summary: '语音识别模型有新版本可用。'.repeat(4)}"

    def change(state: str) -> None:
        page.js(f"import('/js/settings.js').then((m) => m.syncModelUpdatePanel({state}))")

    page.resize(*size)
    # The notice grows, shrinks, and goes away.
    for before, after in (("null", update), (update, "null"), (update, "gone")):
        page.mouse(size[0] - 5, 5, "mouseMoved")
        change(before)
        x, y = page.find("btn-open-subtitle")
        page.mouse(x, y, "mouseMoved", "mousePressed")
        if after == "gone":
            change("null")
            page.js(f"{_el('panel-model-requirements')}.hidden = true")
        else:
            change(after)
        page.mouse(x, y, "mouseReleased")
        assert not page.js(f"{_el('settings-modal')}.hidden"), f"the click missed after {before} -> {after}"
        page.click("btn-settings-close")


@pytest.mark.e2e
def test_a_notice_moves_nothing_under_the_pointer_and_can_be_seen_once_it_has_left(page: Page) -> None:
    def model_update(state: str) -> None:
        page.js(f"import('/js/settings.js').then((m) => m.syncModelUpdatePanel({state}))")

    def top(element_id: str) -> float:
        return page.js(f"{_el(element_id)}.getBoundingClientRect().top")

    page.resize(1164, 741)  # The default window.
    page.mouse(900, 5, "mouseMoved")
    model_update("null")
    page.js(f"{_el('panel-model-requirements')}.hidden = true")
    parts = ("preset-anime", "output-dest")
    page.mouse(*page.find("preset-anime"), "mouseMoved")
    before = [top(part) for part in parts]
    model_update("{show_sidebar_notice: true}")
    assert [top(part) for part in parts] == before
    assert top("panel-model-requirements") > before[1]

    page.mouse(900, 5, "mouseMoved")
    side = "document.querySelector('.sidebar-scroll').getBoundingClientRect()"
    page.wait(f"{_el('panel-model-requirements')}.getBoundingClientRect().top + 60 < {side}.bottom")


@pytest.mark.e2e
def test_escape_closes_only_what_is_on_top_of_the_settings(page: Page) -> None:
    def escape() -> None:
        page.press("Escape", 27)

    page.click("preset-anime")
    page.click("btn-open-settings")
    page.click("[data-page=works]")
    page.click("btn-settings-works")
    page.wait_for_editor()
    name = page.find("work-name")
    for event in ("mousePressed", "mouseReleased"):
        page.call("Input.dispatchMouseEvent", type=event, x=name[0], y=name[1], button="right", clickCount=1)
    page.wait(_el(".ctx-paste-menu"))
    escape()
    assert page.js(f"!{_el('.ctx-paste-menu')} && !{_el('work-modal')}.hidden")
    escape()
    assert page.js(f"{_el('work-modal')}.hidden && !{_el('settings-modal')}.hidden")
    for category, opener, modal in (("models", "btn-settings-models", "update-modal"), ("storage", "btn-settings-storage", "storage-modal")):
        page.click(f"[data-page={category}]")
        page.click(opener)
        page.wait(f"!{_el(modal)}.hidden")
        escape()
        assert page.js(f"{_el(modal)}.hidden && !{_el('settings-modal')}.hidden")
    escape()
    assert page.js(f"{_el('settings-modal')}.hidden && document.activeElement === {_el('btn-open-settings')}")


@pytest.mark.e2e
@pytest.mark.parametrize("size", [(735, 463), (924, 580), (1164, 741)])
def test_settings_are_stored_together_or_not_at_all(site: Site, page: Page, size: tuple[int, int]) -> None:
    current = site.rt.settings.current
    page.resize(*size)
    before = {key: current().raw(key) for key in ("SUBTITLE_STRIP_PUNCTUATION", "PROXY_HOST", "TRANSLATION_CUSTOM_GLOSSARY")}

    def edit() -> None:
        page.click("btn-open-translation")
        page.enter("api-glossary", "田中-Tanaka")
        page.click("[data-page=subtitle]")
        page.click("strip-punctuation")
        page.click("[data-page=proxy]")
        page.enter("proxy-host", "127.0.0.1")
        page.enter("proxy-port", "7890")
        page.click("proxy-enabled")
        assert page.text("settings-state") == "有未保存的修改"

    edit()
    page.press("Escape", 27)  # Easy to press by accident, so it asks.
    page.click("btn-settings-keep")
    page.click("btn-settings-close")
    page.click("btn-settings-discard")
    assert page.js(f"{_el('settings-modal')}.hidden")
    assert {key: current().raw(key) for key in before} == before
    edit()
    page.click("btn-settings-cancel")
    page.click("btn-open-subtitle")
    assert page.pages() == ["[字幕处理]", "翻译引擎", "语音识别", "字幕处理", "作品词表", "网络代理", "模型管理", "存储与缓存"]
    assert not page.js(f"{_el('strip-punctuation')}.checked || {_el('proxy-enabled')}.checked")
    assert page.value("api-glossary") == page.value("proxy-host") == ""
    page.click("btn-settings-cancel")

    # What the server refuses is said in the dialog, and nothing of it is stored.
    edit()
    page.enter("proxy-port", "99999999")
    page.click("btn-settings-save")
    page.wait(f"!{_el('settings-error')}.hidden")
    assert {key: current().raw(key) for key in before} == before
    page.enter("proxy-port", "7890")
    page.click("btn-settings-save")
    page.wait(f"{_el('settings-modal')}.hidden")
    assert (current().strip_punctuation, current().raw("PROXY_HOST"), current().glossary) == (True, "127.0.0.1", "田中-Tanaka")
    assert page.js(f"document.activeElement === {_el('btn-open-translation')}")

    # Only the last page is left to check: components are the real ones.
    page.click("btn-open-settings")
    page.click("[data-page=models]")
    assert "语音识别模型" in page.text("component-list") and "未就绪" in page.text("component-list")
    assert [status for status, _ in page.problems] == [400]


@pytest.mark.e2e
def test_a_sidebar_choice_still_being_saved_is_no_edit_in_the_dialog(site: Site, page: Page) -> None:
    page.js(
        "(() => { const real = window.fetch; window.fetch = async (url, options) => {"
        " if (url === '/api/settings' && options?.method === 'POST') await new Promise((r) => setTimeout(r, 300));"
        " return real(url, options); }; })()"
    )
    assert site.rt.settings.current().filter_vocalisations
    page.enter("api-target-lang", "繁體中文", "change")
    page.click("preset-anime")  # Turns the filter off, which has to wait for the first save.
    page.click("btn-open-settings")
    assert page.text("settings-state") == "队列中的任务保持原设置"
    page.wait_for_setting("filter_vocalisations", False)
    page.press("Escape", 27)
    assert page.js(f"{_el('settings-modal')}.hidden")

    # An edit on top of such a choice is dropped alone.
    page.enter("api-target-lang", "简体中文", "change")
    page.click("preset-jav")
    page.click("btn-open-settings")
    page.click("[data-page=asr]")
    page.click("filter-vocalisations")
    assert page.text("settings-state") == "有未保存的修改"
    page.click("btn-settings-cancel")
    page.wait_for_setting("filter_vocalisations", True)
    assert page.js(f"{_el('filter-vocalisations')}.checked")


@pytest.mark.e2e
def test_every_mode_remembers_its_own_filter_and_model(site: Site, page: Page) -> None:
    def mode(button: str, *, filtered: bool) -> None:
        page.click(button)
        page.wait_for_setting("filter_vocalisations", filtered)

    original = '#mode-segmented [data-mode="ja_only"]'
    translated = '#mode-segmented [data-mode="bilingual"]'
    assert site.rt.settings.current().filter_vocalisations
    page.click(translated)
    mode("preset-anime", filtered=False)
    page.click("btn-open-settings")
    page.click("[data-page=asr]")
    page.click("filter-vocalisations")
    page.click("btn-settings-save")
    page.wait(f"{_el('settings-modal')}.hidden")
    mode(original, filtered=False)
    assert page.js(f"{_el('translate-rows')}.hidden && {_el('btn-open-translation')}.hidden")
    assert page.text("translation-heading") == "语音识别"
    page.click("btn-open-settings")
    assert page.pages() == ["[语音识别]", "语音识别", "字幕处理", "网络代理", "模型管理", "存储与缓存"]
    page.click("btn-settings-cancel")
    mode(translated, filtered=True)
    mode("preset-api", filtered=False)
    assert site.rt.settings.current().translation_backend == "openai"
    mode("preset-jav", filtered=True)

    # Kept over a restart of the window, also the one switched in the sidebar.
    mode(original, filtered=False)
    page.click("original-filter")
    page.wait_for_setting("filter_vocalisations", True)
    page.load(with_notice=True)
    assert page.js(f"{_el('r-mode')}.value === 'ja_only' && {_el('original-filter')}.checked")
    page.click(translated)
    mode("preset-api", filtered=False)
    mode("preset-anime", filtered=True)

    # English is not for Sakura, and comes back with the other modes.
    page.click("preset-jav")
    page.enter("api-target-lang", "English", "change")
    page.click("preset-anime")
    page.wait_for_setting("target_lang", "简体中文")
    page.click("preset-jav")
    page.wait_for_setting("target_lang", "English")
    assert page.problems == []


@pytest.mark.e2e
def test_the_chosen_files_decide_what_can_be_set(page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    picks: list[str] = []
    monkeypatch.setattr("web.app.pick_native_videos", lambda: picks)
    # The server side of the new formats is tested elsewhere. Here it only matters what the page asks for.
    page.js(
        "(() => { const real = window.fetch; window.sent = []; window.fetch = (url, options) => {"
        " if (!/^\\/api\\/jobs(\\/preflight)?$/.test(url) || options.method !== 'POST') return real(url, options);"
        " window.sent.push([url, JSON.parse(options.body)]);"
        " return Promise.resolve(new Response(JSON.stringify({ existing_count: 0, ids: [] }))); }; })()"
    )
    zh, bilingual, original = (f'#mode-segmented [data-mode="{mode}"]' for mode in ("zh", "bilingual", "ja_only"))

    def choose(*names: str) -> None:
        picks[:] = [f"D:\\x\\{name}" for name in names]
        if page.js(f"!{_el('btn-clear-pending')}.hidden"):
            page.click("btn-clear-pending")
        page.click("drop-zone")
        page.wait(f"document.querySelectorAll('.pending-item').length === {len(names)}")

    def submit() -> dict[str, Any]:
        page.js("window.sent = []")
        page.click("btn-submit")
        page.wait("window.sent.length === 2 && !document.querySelector('.pending-item')")
        (check, first), (create, second) = page.js("window.sent")
        assert (check, create) == ("/api/jobs/preflight", "/api/jobs")
        del second["max_workers"], second["on_exists"]
        assert first == second, "the check has to ask for what is submitted"
        del first["video_paths"]
        return first

    def formats() -> list[str] | str:
        return page.js(
            f"(s => s.hidden ? {_el('output-format-info')}.textContent : [...s.options].map(o => o.textContent))({_el('output-format')})"
        )

    page.click(bilingual)
    page.click(original)
    choose("a.mkv")
    assert page.value("r-mode") == "ja_only" and formats() == "SRT 字幕"
    assert submit() == {"mode": "ja_only", "output_dir": "", "output_subfolder": False}

    # A file that is Japanese text already has no use for 仅原文. The last translated choice comes back, also in a mixture.
    for names in (["a.srt"], ["a.mkv", "b.txt"]):
        page.click(original)
        choose(*names)
        assert page.value("r-mode") == "bilingual"
        assert page.js(f"{_el(original)}.disabled && !{_el('mode-note')}.hidden")
        page.click("btn-clear-pending")
        assert page.js(f"!{_el(original)}.disabled && {_el('mode-note')}.hidden")

    page.click(zh)
    choose("a.ass")
    assert formats() == ["ASS（原格式）", "SRT"] and page.value("output-format") == "source"
    page.click("btn-open-subtitle")
    assert "语音识别" not in page.pages() and page.pages()[0] == "[字幕处理]"
    page.click("btn-settings-cancel")
    page.enter("output-dest", "subfolder", "change")
    assert submit() == {"mode": "zh", "output_dir": "", "output_subfolder": True, "output_format": "source"}
    choose("a.vtt", "b.ssa", "c.mp4")
    assert formats() == ["按文件类型分别导出", "字幕都导出为 SRT"]
    page.enter("output-format", "srt", "change")
    page.enter("output-dest", "custom", "change")
    page.click("btn-submit")  # Without a folder it says so instead of using another one.
    page.wait("document.querySelector('.toast-item.error')")
    assert page.js(f"document.activeElement === {_el('f-output-dir')} && !window.sent.some(([, b]) => b.video_paths.length === 3)")
    page.enter("f-output-dir", "D:\\out", "change")
    assert submit() == {"mode": "zh", "output_dir": "D:\\out", "output_subfolder": False, "output_format": "srt"}

    # Plain text has neither subtitle settings nor a choice of formats. The next files start with their own format.
    choose("a.txt")
    assert formats() == "TXT 纯文本" and page.js(f"{_el('btn-open-subtitle')}.hidden")
    page.click("btn-open-settings")
    assert page.pages() == ["[翻译引擎]", "翻译引擎", "作品词表", "网络代理", "模型管理", "存储与缓存"]
    page.click("btn-settings-cancel")
    assert "output_format" not in submit()
    choose("a.ass")
    assert page.value("output-format") == "source"
    page.click("btn-clear-pending")

    # The keyboard opens the file dialog too.
    page.js(f"{_el('drop-zone')}.focus()")
    page.call("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter", windowsVirtualKeyCode=13, text="\r")
    page.wait("document.querySelectorAll('.pending-item').length === 1")
    page.load()
    assert page.value("output-dest") == "custom" and page.value("f-output-dir") == "D:\\out"
    assert page.problems == []


@pytest.mark.e2e
def test_exporting_again_offers_the_format_of_the_job(page: Page) -> None:
    base = {"mode": "zh", "status": "done", "target_lang": "简体中文", "archive_available": True, "archive_has_translation": True}
    jobs = [
        {**base, "id": "v", "job_kind": "video", "video_path": "a.mkv", "output_path": "a.srt"},
        {**base, "id": "a", "job_kind": "srt", "video_path": "b.ass", "output_path": "b.zh.ass", "output_dir": "D:\\x"},
        {**base, "id": "t", "job_kind": "srt", "video_path": "c.txt", "output_path": "c.zh.txt", "subtitle_cue_count": 3},
    ]
    page.resize(1164, 741)
    page.js(
        "import('/js/jobs.js').then((m) => { const state = m.createJobsState();"
        f" m.applyJobsSnapshot(state, {json.dumps(jobs)}, 1, 1); m.renderJobsView(state, () => {{}}, {{}}); }})"
    )
    menus = {}
    for job in "vat":
        page.open_job_menu(f"[data-job-id={job}] .job-more-btn")
        menus[job] = page.js("[...document.querySelectorAll('.job-more-item-meta')].map(e => e.textContent)")
        page.press("Escape", 27)
    assert menus == {"v": [".srt", ".srt", ".ja.srt", ".mkv"], "a": [".ass", ".ass", ".ja.ass"], "t": [".txt", ".txt", ".ja.txt"]}
    play = "[...document.querySelectorAll('[aria-label=播放]')].map(b => b.closest('.job-card').dataset.jobId)"
    assert page.js(play) == ["v"]
    assert page.js(f"{_el('[data-job-id=t] .job-line')}.innerText").count("3 段文本") == 1


@pytest.mark.e2e
@pytest.mark.parametrize("log_open", [True, False])
@pytest.mark.parametrize("size", [(735, 463), (924, 580), (1164, 741)])
def test_every_job_can_be_read_and_used(page: Page, size: tuple[int, int], log_open: bool) -> None:
    """With everything above the lists that takes room: a current job and the message about a stuck GPU process."""
    page.resize(*size)
    if log_open:
        page.click("btn-log-toggle")
    job = {"mode": "zh", "target_lang": "简体中文", "revision": 1, "options": {"profile": "jav", "model": "m.gguf"}}
    jobs = [
        {**job, "id": "a", "status": "running", "progress": 39, "stage": "asr_transcribing"},
        {**job, "id": "b", "status": "running", "progress": 70, "stage": "translating", "stage_label": "翻译 7/9"},
        {**job, "id": "c", "status": "queued", "progress": 52},
        {**job, "id": "d", "status": "paused", "progress": 44},
        {**job, "id": "e", "status": "failed", "progress": 73, "error": "模型没有启动，请检查显存占用后重试。" * 3},
        {**job, "id": "f", "status": "export_failed", "progress": 96, "error": "无法写入"},
        {**job, "id": "g", "status": "cancelled", "progress": 60},
    ]
    page.js(
        "Promise.all([import('/js/jobs.js'), import('/js/dom.js')]).then(([m]) => {"
        " const state = m.createJobsState(); let revision = 1;"
        " window.show = (jobs) => { m.applyJobsSnapshot(state, jobs, 1, ++revision); m.renderJobsView(state, () => {},"
        " { onRetryWithCurrent: (job) => { window.retried = job.id; } }); };"
        " m.renderGpuBanner({ stuck: true, message: '上一个 GPU 进程尚未释放显存，请点击「重试清理」后重试。' }, () => {}); })"
    )
    page.js(f"window.show({json.dumps(jobs)})")
    for card, (tag, _) in page.cards().items():
        assert tag == "简体中文 · 本地影视", f"{card} has no room for its mode"
    line = {j["id"]: page.js(f"{_el(f'''[data-job-id={j['id']}] .job-line''')}?.innerText") for j in jobs[1:]}
    assert [f"{j['progress']}%" in line[j["id"]] for j in jobs[1:]] == [True] * 6, line
    assert "翻译 7/9" in line["b"]
    for wanted in "bcdefg":
        page.find(f"[data-job-id={wanted}] .job-actions button:last-child")  # Fails when it cannot be scrolled to.
    assert page.js("document.documentElement.scrollHeight <= innerHeight && scrollY === 0")

    # A menu does not outlive the state it was opened for.
    if size[0] < 1090:
        page.open_job_menu("[data-job-id=e] .job-more-btn")
        page.js(f"window.show({json.dumps([{**j, 'revision': 2, 'status': 'queued'} if j['id'] == 'e' else j for j in jobs])})")
        assert page.js(f"!{_el('.job-more-menu')}")
        page.js(f"window.show({json.dumps([{**j, 'revision': 3} for j in jobs])})")
        page.open_job_menu("[data-job-id=e] .job-more-btn")
        page.click("[data-menu-action=retry-current]")
    else:
        page.click("[data-job-id=e] .job-retry-current")
    assert page.js("window.retried") == "e"

    # The overview never runs into the counts next to it, however many jobs there are.
    many = [{**job, "id": f"j{i}", "status": ("done", "failed")[i % 2]} for i in range(120)]
    for shown in (many, [*many, {**job, "id": "a", "status": "running"}], [jobs[0], *({**job, "id": str(i), "status": "queued"} for i in range(39))]):
        page.js(f"window.show({json.dumps([{**j, 'revision': 9} for j in shown])})")
        assert page.js(
            "(() => { const right = document.getElementById('job-bars').getBoundingClientRect().right;"
            " return [...document.querySelectorAll('#job-bars i')].every(b => !b.offsetWidth"
            " || b.getBoundingClientRect().right <= right + 1) || !document.getElementById('job-bars').clientWidth; })()"
        ), f"{len(shown)} jobs"


@pytest.mark.e2e
def test_the_log_keeps_following_while_it_is_collapsed(page: Page) -> None:
    page.js("import('/js/dom.js').then((dom) => { window.log = (n) => { while (n--) dom.appendLogLine(`第 ${n} 行`); }; })")
    left = "(e => e.scrollHeight - e.scrollTop - e.clientHeight)(document.getElementById('log-scroll'))"
    page.click("btn-log-toggle")
    for lines in (0, 60):  # Collapsed while empty, and while full.
        page.click("log-clear")
        page.js(f"window.log({lines})")
        page.click("btn-log-toggle")
        page.js("window.log(100)")
        page.click("btn-log-toggle")
        assert page.js(left) < 2
        page.js("window.log(1)")
        assert page.js(left) < 2

    # Someone reading further up is not pulled down.
    page.js(f"new Promise((done) => {{ {_el('log-scroll')}.scrollTop = 200; requestAnimationFrame(() => requestAnimationFrame(done)); }})")
    page.js("window.log(1)")
    page.click("btn-log-toggle")
    page.js("window.log(20)")
    page.click("btn-log-toggle")
    assert page.js(f"{_el('log-scroll')}.scrollTop") == 200


@pytest.mark.e2e
def test_a_collapsed_log_shows_its_newest_line_and_counts_unseen_warnings(page: Page) -> None:
    page.js("import('/js/dom.js').then((dom) => { window.log = dom.appendLogLine; })")

    def seen() -> list[Any]:
        """Whether the whole log is open, and what its header says besides the title."""
        return page.js(
            f"[{_el('log-scroll')}.checkVisibility(), ...['log-unseen', 'log-latest'].map(id => document.getElementById(id))"
            ".map(e => e.checkVisibility() ? e.textContent.replace(/^\\[[\\d:]+\\] /, '') : '')]"
        )

    page.js("window.log('正在加载模型')")
    assert seen() == [False, "", "正在加载模型"]
    page.js("window.log('字幕有 2 处建议复核\\n00:04:12 连续重复', 'warn')")
    page.js("window.log('任务失败', 'stage-error')")
    page.js("window.log('任务完成' + '，很长的文件名'.repeat(40))")
    unseen, latest = seen()[1:]
    assert unseen == "2 条提醒" and latest.startswith("任务完成")
    assert page.js(f"{_el('log-pane')}.scrollWidth <= {_el('log-pane')}.clientWidth"), "a long line has to be cut off"

    page.click("log-latest")  # The whole line opens the log, not only its title.
    assert seen() == [True, "", ""]
    page.js("window.log('音轨有误', 'warn')")  # Seen as it comes in.
    page.click("btn-log-toggle")
    assert seen() == [False, "", "音轨有误"]


@pytest.mark.e2e
@pytest.mark.parametrize("size", [(735, 463), (924, 580), (1164, 741)])
def test_finished_jobs_are_cleared_only_after_a_question(site: Site, page: Page, size: tuple[int, int]) -> None:
    def broken(_prompt: str) -> str:
        raise AppError("LLM_FAILED", "模型没有启动")

    page.resize(*size)
    asked = f"[{_el('clear-confirm')}.checkVisibility(), document.activeElement.id]"
    site.reply = lambda _prompt: "译文。"
    done = site.submit(site.rt, "第1话.srt")
    exported = Path(_wait_until_finished(site.rt)[done]["output_path"])
    site.reply = broken
    site.submit(site.rt, "第2话.srt", "フェルンはどこ？")
    _wait_until_finished(site.rt)
    page.wait("document.querySelectorAll('#job-finished .job-card').length === 2")

    # A double click only asks: the button stays where it is and the answer is somewhere else.
    page.mouse(*page.find("btn-clear-done"), *("mousePressed", "mouseReleased") * 2)
    assert page.js(asked) == [True, "btn-clear-no"]
    assert page.text("clear-confirm-text").startswith("清空 2 条记录（含 1 条未成功）？")
    page.press("Escape", 27)
    assert page.js(asked) == [False, "btn-clear-done"]
    page.click("btn-clear-done")
    page.click("btn-clear-no")
    assert page.js(asked) == [False, "btn-clear-done"] and len(site.rt.store.list_jobs()[0]) == 2

    # The question keeps up with jobs that finish meanwhile.
    page.click("btn-clear-done")
    site.reply = lambda _prompt: "译文。"
    site.submit(site.rt, "第3话.srt")
    page.wait(f"{_el('clear-confirm-text')}.textContent.startsWith('清空 3 条记录（含 1 条')")
    page.click("btn-clear-yes")
    page.wait("!document.querySelector('.job-card')")
    assert site.rt.store.list_jobs()[0] == [] and exported.is_file()
    site.submit(site.rt, "第4话.srt")
    page.wait(f"{_el('btn-clear-done')}.checkVisibility()")
    assert page.js(asked)[0] is False, "it has to ask again"
    assert page.problems == []


@pytest.mark.e2e
@pytest.mark.parametrize(
    ("size", "log_open"),
    [((735, 463), False), ((924, 580), False), ((1164, 741), False), ((1920, 1080), False), ((1920, 1080), True)],
)
def test_finished_jobs_get_the_room_while_nothing_waits(page: Page, size: tuple[int, int], log_open: bool) -> None:
    page.resize(*size)
    if log_open:
        page.click("btn-log-toggle")
    page.js(
        "import('/js/jobs.js').then((m) => { const state = m.createJobsState(); let revision = 1; window.show = (...all) => {"
        " m.applyJobsSnapshot(state, all.map((status) => ({ id: status, status, mode: 'zh', target_lang: '简体中文' })), 1, ++revision);"
        " m.renderJobsView(state, () => {}, {}); return ['.waiting-tile', '.finished-tile', '#job-finished button:last-child']"
        ".map((s) => document.querySelector(s)).map((e) => { const b = e.getBoundingClientRect();"
        " return e.checkVisibility() && [b.left, b.right, b.top, b.bottom].map(Math.round); }); }; })"
    )
    waiting, finished, button = page.js("window.show('running', 'queued', 'done')")
    alone = page.js("window.show('running', 'done')")
    if size[0] > 800:
        assert alone == [False, [waiting[0], *finished[1:]], button], "wider to the left, the buttons stay where they are"
    else:
        assert alone == [waiting, finished, button]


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
    page.wait(f"{_el('anime-work')}.options.length === 2")
    page.enter("anime-work", work["id"], "change")
    submit("第1话.srt")  # Starting the job waits until the choices are saved.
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
    page.open_job_menu(".job-retry-more")
    page.click("[data-menu-action=retry-current]")
    page.wait("document.querySelectorAll('.status-pill.done').length === 3")
    assert "本地 ACG · 葬送的芙莉莲" in page.cards()["第2话.srt"][0] and site.requests[-1][0] == "sakura.gguf"
    assert page.problems == []


@pytest.mark.e2e
def test_jav_candidates_are_appended_after_the_users_own_terms(site: Site, page: Page) -> None:
    page.click("btn-open-translation")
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
    page.click("btn-settings-save")
    page.wait(f"{_el('settings-modal')}.hidden")
    assert site.rt.settings.current().raw("TRANSLATION_CUSTOM_GLOSSARY").startswith("SNS")
    page.click("preset-anime")
    assert page.js(f"{_el('translation-style-field')}.hidden && {_el('btn-jav-candidates')}.hidden")
    assert page.problems == []


COMPARED = [
    {"ja": f"原文{i}", "a": f"第{i}句相同", "b": f"第{i}句相同", "start": i * 2.0, "end": i * 2 + 1.5, "line": None, "speaker": None}
    for i in range(250)
]
COMPARED[20] |= {"a": "菲伦还在睡。", "b": "菲伦仍在睡。", "speaker": "S01"}
COMPARED[120] |= {"a": "<img src=x onerror=window.hacked=1>", "b": ""}
VERSIONS = [
    {"id": "now", "model": "sakura-14b.gguf", "profile": "anime", "style": "", "created_at": 1766900000, "target_lang": "简体中文", "output_name": "第1话.zh.2.srt"},
    {"id": "b1", "model": "<b>api</b>", "profile": "api", "style": "像广播剧", "created_at": 1766800000, "target_lang": "简体中文", "output_name": "第1话.zh.srt"},
    {"id": "b2", "model": "", "profile": "", "style": None, "created_at": 1766700000, "target_lang": "简体中文", "output_name": ""},
]


def _open_comparison(site: Site, page: Page, answers: dict[str, Any]) -> str:
    """Through the job menu. `answers` maps other_id to [milliseconds, status, body]; the route itself is replaced."""
    site.rt.settings.save(ANIME)
    job_id = site.finished_episode()
    page.js(
        f"(() => {{ window.answers = {json.dumps(answers)}; window.asked = []; const real = window.fetch;"
        " window.fetch = async (url, options) => { const at = new URL(url, location.href);"
        " if (!at.pathname.endsWith('/comparison')) return real(url, options);"
        " window.asked.push(at.pathname.split('/')[3] + at.search);"
        " const [wait, status, body] = window.answers[at.searchParams.get('other_id') || ''];"
        " await new Promise((done) => setTimeout(done, wait)); return new Response(JSON.stringify(body), { status }); }; })()"
    )
    page.open_job_menu(f"[data-job-id='{job_id}'] .job-more-btn")
    page.click("[data-menu-action=compare]")
    return job_id


def _compared(other_id: str, rows: list[dict[str, Any]], versions: list[dict[str, Any]] = VERSIONS) -> dict[str, Any]:
    return {"versions": versions, "other_id": other_id, "rows": rows}


@pytest.mark.e2e
@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("size", [(420, 700), (735, 463), (924, 580), (1164, 741)])
def test_two_translations_are_compared_line_by_line(site: Site, page: Page, size: tuple[int, int], theme: str) -> None:
    page.js(f"document.documentElement.dataset.theme = '{theme}'")
    job_id = _open_comparison(site, page, {"": [0, 200, _compared("b1", COMPARED)]})
    page.resize(*size)
    page.wait(f"!{_el('compare-scroll')}.hidden")
    assert page.js("window.asked") == [job_id]
    assert page.js("document.querySelector('.app-shell').inert")
    listed = "[...document.querySelectorAll('#compare-rows [data-row]')].map(r => Number(r.dataset.row))"
    marks = "[...document.querySelectorAll('#compare-rows mark')].map(m => m.textContent)"

    # Text from files and models is never markup.
    assert "sakura-14b.gguf" in page.text("compare-a") and "Sakura 自带" in page.text("compare-a")
    assert "<b>api</b>" in page.text("compare-b") and "风格：自定义" in page.text("compare-b")
    assert page.js(f"{_el('compare-b')}.querySelector('details').open") is False
    assert page.text("compare-count") == "共 250 行，2 行不同"
    assert page.js(listed) == list(range(100))
    assert page.js(marks) == ["还", "仍"]
    assert page.js("document.querySelector('[data-row=\"20\"] .compare-place').innerText").split() == ["00:00:40.000", "00:00:41.500", "S01"]
    page.click("btn-compare-next")
    assert page.js(listed)[0] == 100 and page.js("window.hacked === undefined && !document.querySelector('#compare-modal img')")
    assert page.js("document.querySelector('[data-row=\"120\"] [data-label=B]').textContent") == "（无译文）"
    page.enter("compare-page", "99", "change")
    assert (page.value("compare-page"), page.js(listed)[-1]) == ("3", 249)

    # The reader stays at the same line when equal lines are hidden and shown again.
    page.enter("compare-page", "2", "change")
    page.click("compare-only-diff")
    assert page.js(listed) == [20, 120]
    page.click("#compare-rows .compare-gap:nth-child(3) button")
    assert page.js(listed) == [20, 21, 22, 23, 117, 118, 119, 120]
    assert page.js("document.activeElement.id") == "compare-scroll"
    page.click("compare-only-diff")
    assert page.js(listed)[0] in (0, 100)

    # Nothing is cut off or pushed out of the window.
    assert page.js(
        "(() => { const dialog = document.querySelector('.modal-dialog-compare'), box = dialog.getBoundingClientRect();"
        " const fits = [...document.querySelectorAll('#compare-modal *')].every(e => e.closest('svg, option') || !e.checkVisibility()"
        " || (e.getBoundingClientRect().left >= box.left && e.getBoundingClientRect().right <= box.right));"
        " return fits && dialog.scrollHeight <= dialog.clientHeight && box.left >= 0 && box.top >= 0 && box.right <= innerWidth && box.bottom <= innerHeight; })()"
    )
    page.press("Escape", 27)
    assert page.js(f"{_el('compare-modal')}.hidden && !document.querySelector('.app-shell').inert")
    assert page.js("document.activeElement.className").count("job-more-btn") == 1
    assert page.problems == []


@pytest.mark.e2e
def test_only_the_version_chosen_last_is_shown_and_a_failure_can_be_retried(site: Site, page: Page) -> None:
    line = {**COMPARED[0], "start": None, "end": None, "line": 7}
    _open_comparison(
        site,
        page,
        {
            "": [0, 200, _compared("b1", [line])],
            "b1": [400, 200, _compared("b1", [{**line, "b": "太迟"}])],
            "b2": [0, 409, {"detail": "归档已清理"}],
        },
    )
    page.wait(f"!{_el('compare-scroll')}.hidden")
    assert page.js("document.querySelector('.compare-place').innerText") == "第 7 行"
    page.click("compare-only-diff")
    assert "完全相同" in page.text("compare-status")

    page.enter("compare-other", "b1", "change")
    page.enter("compare-other", "b2", "change")
    page.wait(f"!{_el('compare-error')}.hidden")
    page.js("new Promise((done) => setTimeout(done, 500))")
    assert page.text("compare-error-text") == "读取译文失败：归档已清理"
    assert page.js(f"{_el('compare-scroll')}.hidden") and page.value("compare-other") == "b2"
    assert "风格：未记录" in page.text("compare-b") and "模型未记录" in page.text("compare-b")

    page.js(f"window.answers.b2 = [0, 200, {json.dumps(_compared('b2', [{**line, 'b': '第0句不同'}]))}]")
    page.click("btn-compare-retry")
    page.wait(f"!{_el('compare-scroll')}.hidden")
    assert page.js(f"{_el('compare-error')}.hidden")
    assert page.js("[...document.querySelectorAll('#compare-rows mark')].map(m => m.textContent)") == ["相", "不"]
    assert page.js("window.asked.map(a => a.split('?')[1] || '')") == ["", "other_id=b1", "other_id=b2", "other_id=b2"]


@pytest.mark.e2e
def test_a_job_without_another_translation_says_how_to_get_one(site: Site, page: Page) -> None:
    _open_comparison(site, page, {"": [0, 200, _compared("", [], VERSIONS[:1])]})
    page.wait(f"{_el('compare-status')}.textContent.includes('重新翻译')")
    assert "另存为新文件" in page.text("compare-status")
    assert page.js(f"{_el('compare-card-b')}.hidden && {_el('compare-scroll')}.hidden && {_el('compare-footer')}.hidden")
    page.click("btn-compare-close")
    assert page.js(f"{_el('compare-modal')}.hidden")
