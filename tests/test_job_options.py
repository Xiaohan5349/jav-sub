"""Queued jobs keep the model, work glossary, style and filters they were submitted with.

These tests run the real queue, runner and translator on small SRT files. Only llama-server is replaced.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cli import run_cli
from core.errors import AppError
from core.paths import WorkspaceInstanceLock, WorkspacePaths
from core.settings import SettingsManager
from core.store import JobStore, NewJobRequest, OutputConflictError
from llm import translator
from llm.local_server import LlamaServerManager
from pipeline.job_options import freeze_job_options, pinned_model_files
from test_core_storage_and_asr_cache import _create_hf_hub_revision
from test_work_glossary import write_gguf
from web.runtime import WebRuntime

ANIME = {"LOCAL_TRANSLATION_GGUF_PATH": "models/local/sakura.gguf", "SUBTITLE_FILTER_VOCALISATIONS": "0"}
JAV = {"LOCAL_TRANSLATION_GGUF_PATH": "", "SUBTITLE_FILTER_VOCALISATIONS": "1"}
LINE = "ヒンメルと堀。"


class Desk:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.ws = WorkspacePaths(root / "ws")
        self.ws.ensure_runtime_dirs()
        write_gguf(self.ws.models_dir / "local" / "sakura.gguf")
        default_model = write_gguf(root / "hy-mt3.gguf", b"Hy-MT3", b"1")
        self.requests: list[tuple[str, str]] = []
        self.reply: Any = lambda _prompt: "译文。"
        self._runtimes: list[WebRuntime] = []

        def ensure_running(_self: Any, snapshot: Any, **_kwargs: Any) -> Any:
            chosen = snapshot.raw("LOCAL_TRANSLATION_GGUF_PATH")
            model = self.ws.root / chosen if chosen else default_model
            plan = SimpleNamespace(parallel=1, ctx_per_slot=2048)
            return SimpleNamespace(model_path=model, base_url=model.name, plan=plan)

        def chat(model: str, messages: list[dict[str, str]], **_kwargs: Any) -> str:
            self.requests.append((model, messages[0]["content"]))
            return self.reply(messages[0]["content"])

        monkeypatch.setattr(LlamaServerManager, "ensure_running", ensure_running)
        monkeypatch.setattr(LlamaServerManager, "shutdown", lambda *_args, **_kwargs: True)
        monkeypatch.setattr(translator, "call_llamacpp_chat", chat)

    def runtime(self, *, idle: bool = True) -> WebRuntime:
        """An idle runtime never starts queued jobs by itself, so the test decides when they run."""
        rt = WebRuntime(paths=self.ws, start_worker=not idle)
        self._runtimes.append(rt)
        return rt

    def srt(self, name: str, text: str = LINE) -> Path:
        path = self.root / name
        path.write_text(f"1\n00:00:01,000 --> 00:00:03,000\n{text}\n", encoding="utf-8")
        return path

    def submit(self, rt: WebRuntime, name: str, text: str = LINE) -> str:
        [job_id] = rt.submit_user_paths([self.srt(name, text)], mode="zh")["ids"]
        return job_id

    def close(self) -> None:
        for rt in self._runtimes:
            rt.shutdown()


@pytest.fixture
def desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    made = Desk(tmp_path, monkeypatch)
    yield made
    made.close()


def _works(rt: WebRuntime) -> tuple[dict[str, Any], dict[str, Any]]:
    return rt.works.create("葬送的芙莉莲", "ヒンメル->辛美尔 #人名"), rt.works.create("堀与宫村", "堀->堀京子")


def _wait_until_finished(rt: WebRuntime) -> dict[str, dict[str, Any]]:
    deadline = time.monotonic() + 15.0
    while True:
        jobs = {job["id"]: job for job in rt.store.list_jobs()[0]}
        if all(job["status"] not in ("queued", "running", "paused") for job in jobs.values()):
            return jobs
        assert time.monotonic() < deadline, {j["id"]: j["status"] for j in jobs.values()}
        time.sleep(0.03)


def test_queued_jobs_survive_switching_works_modes_pause_and_restart(desk: Desk) -> None:
    rt = desk.runtime()
    frieren, horimiya = _works(rt)
    rt.settings.save({**ANIME, "SAKURA_WORK_ID": frieren["id"], "SUBTITLE_STRIP_PUNCTUATION": "0"})
    first = desk.submit(rt, "第1话.srt")
    rt.settings.save({"SAKURA_WORK_ID": horimiya["id"]})
    second = desk.submit(rt, "第2话.srt")
    rt.settings.save(
        {
            **JAV,
            "TRANSLATION_STYLE": "粗俗直白的口吻",
            "TRANSLATION_CUSTOM_GLOSSARY": "堀-阿堀",
            "TRANSLATION_TERM_MALE": "老二",
            "LOCAL_STOP_PHRASE_GUARD": "0",
        }
    )
    third = desk.submit(rt, "SSIS-588.srt", "ヒンメルと堀とチンポ。")
    assert rt.pause_all_jobs()["paused_queued"] == 3
    rt.shutdown()

    # Everything those jobs were queued with is changed or gone before they run.
    rt = desk.runtime()
    rt.works.update(frieren["id"], name="改名", terms="ヒンメル->改过的译名", revision=frieren["revision"])
    rt.works.delete(horimiya["id"], revision=horimiya["revision"])
    rt.settings.save(
        {
            "SAKURA_WORK_ID": "",
            "TRANSLATION_STYLE": "",
            "TRANSLATION_CUSTOM_GLOSSARY": "",
            "TRANSLATION_TERM_MALE": "",
            "SUBTITLE_STRIP_PUNCTUATION": "1",
        }
    )
    rt.shutdown()

    desk.reply = lambda prompt: "辛美尔和阿堀的老二！" if "老二" in prompt else "译文！"
    rt = desk.runtime(idle=False)
    assert rt.resume_all_jobs()["resumed"] == 3
    jobs = _wait_until_finished(rt)
    assert [jobs[j]["status"] for j in (first, second, third)] == ["done"] * 3

    assert [model for model, _ in desk.requests] == ["sakura.gguf", "sakura.gguf", "hy-mt3.gguf"]
    one, two, jav = (prompt for _, prompt in desk.requests)
    assert "ヒンメル->辛美尔 #人名" in one and "堀京子" not in one
    assert "堀->堀京子" in two and "辛美尔" not in two
    assert all(word in jav for word in ("粗俗直白的口吻", "阿堀", "老二"))
    assert not any(word in jav for word in ("辛美尔", "堀京子"))
    assert not any(word in one + two for word in ("粗俗直白", "阿堀", "老二"))
    # Punctuation stripping was off when these jobs were queued.
    assert all("！" in Path(jobs[j]["output_path"]).read_text(encoding="utf-8") for j in jobs)

    assert {j: (job["options"]["profile"], job["options"]["work_name"]) for j, job in jobs.items()} == {
        first: ("anime", "葬送的芙莉莲"),
        second: ("anime", "堀与宫村"),
        third: ("jav", ""),
    }


@pytest.mark.parametrize("explicit", [False, True])
def test_hymt_work_is_frozen_and_retranslation_uses_current_terms(desk: Desk, explicit: bool) -> None:
    rt = desk.runtime()
    work, other = _works(rt)
    settings = {**JAV, "SAKURA_WORK_ID": other["id"], "HYMT_WORK_ID": work["id"],
                "TRANSLATION_CUSTOM_GLOSSARY": "ヒンメル-旧名\n堀-阿堀", "TRANSLATION_TERM_MALE": "老二"}
    if explicit:
        path = write_gguf(desk.ws.models_dir / "local" / "Hy-MT3-Q8.gguf", b"Hy-MT3", b"1")
        settings["LOCAL_TRANSLATION_GGUF_PATH"] = str(path)
    rt.settings.save(settings)
    job = desk.submit(rt, "第1话.srt", "ヒンメルと堀とチンポ。")
    rt.works.update(work["id"], name="更新", terms="ヒンメル->欣梅尔", revision=work["revision"])
    desk.reply = lambda p: ("辛美尔" if "辛美尔" in p else "欣梅尔") + "和阿堀的老二。"
    assert rt.runner.execute_job(job).status == "done"
    again = rt.retranslate_job(job)["id"]
    assert rt.runner.execute_job(again).status == "done"
    first, second = [p for _, p in desk.requests]
    assert "辛美尔" in first and "欣梅尔" in second
    for prompt in (first, second):
        assert "阿堀" in prompt and "老二" in prompt
        assert not any(s in prompt for s in ("#人名", "旧名", "堀京子"))
    assert rt.settings.current().glossary == settings["TRANSLATION_CUSTOM_GLOSSARY"]


@pytest.mark.parametrize("use_current", [False, True])
def test_hymt_retry_selects_the_right_work_snapshot(desk: Desk, use_current: bool) -> None:
    rt = desk.runtime()
    first, second = _works(rt)
    rt.settings.save({**JAV, "HYMT_WORK_ID": first["id"]})
    job = desk.submit(rt, "retry.srt")

    def fail(_prompt: str) -> str:
        raise AppError("LLM_FAILED", "无法启动")

    desk.reply = fail
    assert rt.runner.execute_job(job).status == "failed"
    rt.settings.save({"HYMT_WORK_ID": second["id"]})
    rt.retry_job(job, use_current_settings=use_current)
    desk.reply = lambda _: "辛美尔与堀京子。"
    assert rt.runner.execute_job(job).status == "done"
    prompt = desk.requests[-1][1]
    assert ("辛美尔" in prompt, "堀京子" in prompt) == (not use_current, use_current)


def test_chinese_names_are_not_forced_on_other_languages(desk: Desk) -> None:
    rt = desk.runtime()
    work = rt.works.create("作品", "ヒンメル->辛美尔")
    rt.settings.save({**JAV, "HYMT_WORK_ID": work["id"], "TARGET_LANG": "English"})
    desk.reply = lambda _prompt: "Himmel and Hori."
    job = desk.submit(rt, "第1话.srt")
    assert not rt.store.get_job_options(job).get("work")
    assert rt.runner.execute_job(job).status == "done"
    assert all("辛美尔" not in prompt for _, prompt in desk.requests)
    # The choice is still there for the next Chinese job.
    assert rt.settings.current().raw("HYMT_WORK_ID") == work["id"]
    rt.settings.save({"TARGET_LANG": "繁體中文"})
    assert rt.store.get_job_options(desk.submit(rt, "第2话.srt"))["work"]["terms"] == work["terms"]


def test_a_queued_job_of_an_older_build_ignores_its_work_for_other_languages(desk: Desk) -> None:
    rt = desk.runtime()
    work = rt.works.create("作品", "ヒンメル->辛美尔")
    rt.settings.save({**JAV, "HYMT_WORK_ID": work["id"], "TARGET_LANG": "English"})
    job = desk.submit(rt, "第1话.srt")
    options = {**rt.store.get_job_options(job), "work": {"id": work["id"], "name": work["name"], "terms": work["terms"]}}
    with rt.store._conn as conn:
        conn.execute("UPDATE jobs SET options_json = ? WHERE job_id = ?", (json.dumps(options), job))
    desk.reply = lambda _prompt: "Himmel and Hori."
    assert rt.runner.execute_job(job).status == "done"
    assert desk.requests and all("辛美尔" not in prompt for _, prompt in desk.requests)


def test_retranslation_is_a_new_job_with_the_current_choices(desk: Desk) -> None:
    rt = desk.runtime()
    frieren, horimiya = _works(rt)
    rt.settings.save({**ANIME, "SAKURA_WORK_ID": frieren["id"]})
    original = desk.submit(rt, "第1话.srt")
    assert rt.runner.execute_job(original).status == "done"

    rt.settings.save({"SAKURA_WORK_ID": horimiya["id"]})
    again = rt.retranslate_job(original)["id"]
    assert rt.runner.execute_job(again).status == "done"
    assert ["辛美尔" in prompt for _, prompt in desk.requests] == [True, False]
    assert ["堀京子" in prompt for _, prompt in desk.requests] == [False, True]
    names = {job["id"]: job["options"]["work_name"] for job in rt.store.list_jobs()[0]}
    assert names == {original: "葬送的芙莉莲", again: "堀与宫村"}


@pytest.mark.parametrize(("use_current", "model"), [(False, "sakura.gguf"), (True, "hy-mt3.gguf")])
def test_retry_keeps_the_queued_settings_unless_asked(desk: Desk, use_current: bool, model: str) -> None:
    rt = desk.runtime()
    frieren, _ = _works(rt)
    rt.settings.save({**ANIME, "SAKURA_WORK_ID": frieren["id"]})
    job = desk.submit(rt, "第1话.srt")

    def broken(_prompt: str) -> str:
        raise AppError("LLM_FAILED", "模型崩溃")

    desk.reply = broken
    assert rt.runner.execute_job(job).status == "failed"
    desk.reply = lambda _prompt: "译文。"
    rt.settings.save(JAV)
    rt.retry_job(job, use_current_settings=use_current)
    assert rt.runner.execute_job(job).status == "done"
    assert desk.requests[-1][0] == model
    assert ("辛美尔" in desk.requests[-1][1]) is not use_current


def test_jobs_from_an_older_version_still_run_with_the_current_settings(desk: Desk) -> None:
    rt = desk.runtime()
    request = NewJobRequest(
        video_path=desk.srt("旧任务.srt"),
        output_dir="",
        mode="zh",
        target_lang="简体中文",
        backend="llamacpp",
        job_kind="srt",
    )
    [old], _, _ = rt.store.submit_batch([request], paused=True)
    rt.shutdown()
    # The previous version's database has no such column.
    db = sqlite3.connect(desk.ws.web_db_path)
    db.execute("ALTER TABLE jobs DROP COLUMN options_json")
    db.commit()
    db.close()

    rt = desk.runtime()
    job = rt.store.get_job(old)[0]
    assert job is not None and job["status"] == "paused" and job["options"] is None
    rt.settings.save({**ANIME, "SAKURA_WORK_ID": _works(rt)[0]["id"]})
    rt.resume_all_jobs()
    assert rt.runner.execute_job(old).status == "done"
    assert desk.requests[-1][0] == "sakura.gguf" and "辛美尔" in desk.requests[-1][1]


def test_api_jobs_store_no_secret_and_stop_when_the_service_changed(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = desk.runtime()
    rt.settings.save(
        {
            "TRANSLATION_BACKEND": "openai",
            "API_KEY": "sk-top-secret",
            "OPENAI_COMPATIBILITY_BASE_URL": "https://a.example/v1",
            "LLM_MODEL_NAME": "model-a",
            "SAKURA_WORK_ID": _works(rt)[0]["id"],
            "HYMT_WORK_ID": "must-not-read-local-works",
        }
    )
    job = desk.submit(rt, "第1话.srt")
    options = rt.store.get_job_options(job)
    assert (options["profile"], options["api_endpoint"], options["work"]) == ("api", "https://a.example/v1", None)
    stored = b"".join(p.read_bytes() for p in desk.ws.web_db_path.parent.glob(desk.ws.web_db_path.name + "*"))
    assert job.encode() in stored and b"sk-top-secret" not in stored

    embedded = rt.settings.current().with_overrides(
        OPENAI_COMPATIBILITY_BASE_URL="https://user:sk-in-url@a.example:8443/v1?key=sk-query"
    )
    assert "sk-" not in str(freeze_job_options(desk.ws, embedded, mode="zh"))

    rt.settings.save({"OPENAI_COMPATIBILITY_BASE_URL": "https://b.example/v1"})
    monkeypatch.setattr(rt.runner.translator, "translate_cues", lambda *_a, **_k: pytest.fail("sent to b.example"))
    result = rt.runner.execute_job(job)
    assert (result.status, result.error_code) == ("failed", "API_ENDPOINT_CHANGED")


def test_a_missing_work_stops_only_the_submission_that_needs_it(desk: Desk) -> None:
    rt = desk.runtime()
    frieren, _ = _works(rt)
    rt.settings.save({**ANIME, "SAKURA_WORK_ID": frieren["id"]})
    rt.works.delete(frieren["id"], revision=frieren["revision"])
    with pytest.raises(AppError) as err:
        desk.submit(rt, "第1话.srt")
    assert err.value.code == "WORK_NOT_FOUND" and rt.store.list_jobs()[0] == []

    assert freeze_job_options(desk.ws, rt.settings.current(), mode="ja_only")["profile"] == ""
    rt.settings.save(JAV)
    (desk.ws.config_dir / "anime_glossaries.json").write_text("{broken", encoding="utf-8")
    assert rt.runner.execute_job(desk.submit(rt, "第1话.srt")).status == "done"


def test_resubmitting_a_queued_file_with_other_choices_is_reported(desk: Desk) -> None:
    rt = desk.runtime()
    frieren, horimiya = _works(rt)
    rt.settings.save({**ANIME, "SAKURA_WORK_ID": frieren["id"]})
    first = desk.submit(rt, "第1话.srt")
    assert desk.submit(rt, "第1话.srt") == first
    rt.settings.save({"SAKURA_WORK_ID": horimiya["id"]})
    with pytest.raises(OutputConflictError):
        desk.submit(rt, "第1话.srt")


def test_cleanup_keeps_the_model_a_paused_job_was_queued_with(desk: Desk) -> None:
    rt = desk.runtime()
    snapshot = rt.settings.current()
    _, files = _create_hf_hub_revision(
        desk.ws.models_dir / "hub",
        str(snapshot.get("LOCAL_TRANSLATION_MODEL_REPO")),
        "2" * 40,
        {str(snapshot.get("LOCAL_TRANSLATION_MODEL_FILE")): b"H" * 6000},
    )
    [default_model] = files.values()
    rt.settings.save(JAV)
    job = desk.submit(rt, "SSIS-588.srt")
    rt.pause_all_jobs()
    rt.settings.save(ANIME)

    pinned = pinned_model_files(desk.ws, rt.settings.current(), rt.store.active_job_options())
    assert default_model.resolve() in pinned
    assert rt.storage_summary()["obsolete_models"] == []
    rt.cancel_or_delete_job(job)
    assert [m["bytes"] for m in rt.storage_summary()["obsolete_models"]] == [6000]


def test_command_line_runs_use_the_selected_work_too(desk: Desk) -> None:
    settings = SettingsManager(desk.ws)
    rt = desk.runtime()
    frieren, _ = _works(rt)
    rt.shutdown()
    settings.save({**ANIME, "SAKURA_WORK_ID": frieren["id"]})
    assert run_cli(["run", str(desk.srt("第1话.srt")), "--mode", "zh"], paths=desk.ws) == 0
    assert desk.requests[-1][0] == "sakura.gguf" and "ヒンメル->辛美尔 #人名" in desk.requests[-1][1]

    store = JobStore(desk.ws.web_db_path)
    [job] = store.list_jobs()[0]
    store.close()
    assert job["options"] == {
        "profile": "anime",
        "model": "sakura.gguf",
        "work_name": "葬送的芙莉莲",
        "work_terms": 1,
    }


def test_command_line_reports_a_file_the_page_has_queued(desk: Desk, capsys: pytest.CaptureFixture[str]) -> None:
    WorkspaceInstanceLock(desk.ws).acquire()  # Like launcher.py. Without an open window, queued jobs count as interrupted.
    rt = desk.runtime()
    rt.settings.save(ANIME)
    files = [str(desk.srt(name)) for name in ("第1话.srt", "第2话.srt")]
    queued: list[str] = []

    def reply(_prompt: str) -> str:
        # The second file is still free when the run starts. The page queues it while the first one is translated.
        queued.append(desk.submit(rt, "第2话.srt"))
        return "译文。"

    def reported(*args: str) -> dict[str, Any]:
        assert run_cli(["run", *args, "--mode", "zh", "--json"], paths=desk.ws) == 2
        return json.loads(capsys.readouterr().out.splitlines()[-1])

    desk.reply = reply
    during, before = reported(*files), reported(files[1])
    [job_id] = queued
    job = rt.store.get_job(job_id)[0]
    assert job is not None and job["status"] == "queued" and len(desk.requests) == 1
    for event in (during, before):
        assert (event["kind"], event["ok"], event["code"]) == ("error", False, "OUTPUT_CONFLICT")
        assert "第2话.srt" in event["message"] and job["output_path"] in event["message"]


def test_name_drafts_and_jobs_never_run_together(desk: Desk) -> None:
    rt = desk.runtime(idle=False)
    rt.settings.save(ANIME)
    drafting, release = threading.Event(), threading.Event()

    def slow_reply(_prompt: str) -> str:
        drafting.set()
        assert release.wait(timeout=10.0)
        return "辛美尔"

    desk.reply = slow_reply
    names: list[str] = []
    draft = threading.Thread(target=lambda: names.extend(rt.draft_term_names(["ヒンメル"])))
    draft.start()
    try:
        assert drafting.wait(timeout=10.0)
        job = desk.submit(rt, "第1话.srt")
        with pytest.raises(AppError) as err:
            rt.draft_term_names(["堀"])
        assert err.value.code == "LOCAL_MODEL_BUSY"
        assert rt._can_start_update()[0] is False and rt.storage_summary()["can_clean"] is False
        time.sleep(0.3)
        assert rt.store.get_job(job)[0]["status"] == "queued" and len(desk.requests) == 1
    finally:
        release.set()
        draft.join(timeout=10.0)
    assert names == ["辛美尔"]
    assert _wait_until_finished(rt)[job]["status"] == "done"


def test_name_drafts_wait_for_the_queue(desk: Desk) -> None:
    rt = desk.runtime()
    rt.settings.save(ANIME)
    desk.submit(rt, "第1话.srt")
    with pytest.raises(AppError, match="争用显卡"):
        rt.draft_term_names(["ヒンメル"])
    rt.pause_all_jobs()
    assert rt.draft_term_names(["ヒンメル"]) == ["译文。"]


def test_prefetch_uses_queued_audio_language(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    rt = desk.runtime()
    audio = desk.root / "track.wav"
    audio.write_bytes(b"audio")
    rt.settings.save({"ASR_SOURCE_LANG": "ja"})
    document = desk.root / "book.txt"
    document.write_text("test", encoding="utf-8")
    rt.submit_user_paths([audio, desk.srt("dialog.srt"), document], mode="zh")
    rt.settings.save({"ASR_SOURCE_LANG": "en"})
    # Enable candidate lookup without starting an actual dispatch loop.
    monkeypatch.setattr(WebRuntime, "_worker_thread", threading.current_thread())
    media, subtitle, book = rt._prefetch_candidates()
    assert media.job_kind == "video" and media.snapshot.asr_source_lang == "ja"
    assert subtitle.job_kind == book.job_kind == "srt"


def test_prefetch_blocks_idle_action(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    rt = desk.runtime()
    monkeypatch.setattr(WorkspaceInstanceLock, "active_peer_count", lambda _self: 0)
    calls = []
    monkeypatch.setattr(rt.prefetch, "has_active_workers", lambda: True)
    assert not rt.when_idle(lambda: calls.append("early"))
    monkeypatch.setattr(rt.prefetch, "has_active_workers", lambda: False)
    assert rt.when_idle(lambda: calls.append("done"))
    assert calls == ["done"]


@pytest.mark.parametrize("current", [False, True])
def test_selected_retry_keeps_order_and_individual_snapshots(desk: Desk, current: bool) -> None:
    rt = desk.runtime()
    work = _works(rt)[0]
    rt.settings.save({**ANIME, "SAKURA_WORK_ID": work["id"], "ASR_DEGRADED_TOLERANCE": "strict"})
    first = desk.submit(rt, "one.srt")
    rt.settings.save({**JAV, "ASR_DEGRADED_TOLERANCE": "relaxed"})
    data = desk.root / "lines.json"
    data.write_text('{"name":"花"}', encoding="utf-8")
    [second] = rt.submit_user_paths([data], mode="zh", json_fields="name")["ids"]
    third = desk.submit(rt, "three.srt")
    runs = {}
    for jid in (first, second, third):
        runs[jid] = rt.store.start_run(jid)["run_id"]
        rt.store.finish_run(jid, runs[jid], status="cancelled" if jid == second else "failed")
    frozen = {jid: rt.store.get_job_options(jid) for jid in runs}
    rt.settings.save({"ASR_DEGRADED_TOLERANCE": "auto", "TARGET_LANG": "English"})
    rt.works.delete(work["id"], revision=work["revision"])
    result = rt.retry_failed_jobs(
        runs={third: "stale", second: runs[second], first: runs[first]}, use_current_settings=current,
    )
    assert result["ids"] == [first, second]
    assert result["skipped_count"] == 1 and result["skipped"][0]["code"] == "JOB_CHANGED"
    assert rt.store.get_job(third)[0]["status"] == "failed"
    for jid in (first, second):
        options = rt.store.get_job_options(jid)
        if current:
            assert options["profile"] == "jav" and options["settings"]["ASR_DEGRADED_TOLERANCE"] == "auto"
            assert rt.store.get_job(jid)[0]["target_lang"] == "English"
        else:
            assert options == frozen[jid]
            assert rt.store.get_job(jid)[0]["target_lang"] == "简体中文"
    assert rt.store.get_job_options(second)["document_fields"] == "name"
    assert Path(rt.store.get_job(second)[0]["output_path"]).suffix == ".json"


def test_retry_source_only_ignores_changed_api_and_keeps_asr(desk: Desk) -> None:
    rt = desk.runtime()
    rt.settings.save({
        "TRANSLATION_BACKEND": "openai", "OPENAI_COMPATIBILITY_BASE_URL": "https://a.example/v1",
        "ASR_DEGRADED_TOLERANCE": "strict", "ASR_SOURCE_LANG": "ja", "ASR_GGUF_PATH": "original.gguf",
    })
    video = desk.root / "clip.mp4"
    video.write_bytes(b"video")
    [jid] = rt.submit_user_paths([video], mode="zh")["ids"]
    run = rt.store.start_run(jid)
    rt.store.finish_run(jid, run["run_id"], status="failed", error_code="API_ERROR")
    rt.settings.save({
        "TRANSLATION_BACKEND": "llamacpp", "OPENAI_COMPATIBILITY_BASE_URL": "https://b.example/v1",
        "ASR_DEGRADED_TOLERANCE": "relaxed", "ASR_SOURCE_LANG": "en", "ASR_GGUF_PATH": "current.gguf",
    })
    rt.retry_job(jid, mode="ja_only")
    options = rt.store.get_job_options(jid)
    assert options["settings"]["ASR_DEGRADED_TOLERANCE"] == "strict"
    assert options["settings"]["ASR_SOURCE_LANG"] == "ja"
    assert options["settings"]["ASR_GGUF_PATH"] == "original.gguf"
    assert not options["profile"] and not options["api_endpoint"]
    assert "LLM_MODEL_NAME" not in options["settings"]
    assert rt.store.get_job(jid)[0]["output_path"].endswith(".ja.srt")
    run = rt.store.start_run(jid)
    rt.store.finish_run(jid, run["run_id"], status="failed")
    rt.retry_job(jid, mode="zh")
    options = rt.store.get_job_options(jid)
    assert options["profile"] == "jav" and not options["api_endpoint"]
    assert options["settings"]["ASR_DEGRADED_TOLERANCE"] == "strict"


@pytest.mark.parametrize("ext", ["srt", "txt", "json", "epub"])
def test_changed_retry_target_never_inherits_overwrite(desk: Desk, ext: str) -> None:
    rt = desk.runtime()
    source = desk.root / f"book.{ext}"
    source.write_bytes(b"source")
    [jid] = rt.submit_user_paths([source], mode="zh", on_exists="overwrite")["ids"]
    run = rt.store.start_run(jid)
    rt.store.finish_run(jid, run["run_id"], status="failed")
    manual = desk.root / f"book.en.{ext}"
    manual.write_bytes(b"manual")
    rt.settings.save({"TARGET_LANG": "English"})
    rt.retry_job(jid, use_current_settings=True)
    run = rt.store.start_run(jid)
    assert Path(run["output_path"]).name == f"book.en.1.{ext}"
    assert run["on_exists"] == "rename"
    rt.store.finish_run(jid, run["run_id"], status="failed")
    rt.retry_job(jid, mode="bilingual")
    assert Path(rt.store.get_job(jid)[0]["output_path"]).name == f"book.bilingual.{ext}"
    assert manual.read_bytes() == b"manual"


def test_cancel_last_pausing_slot_waits_for_ordered_resume(desk: Desk) -> None:
    rt = desk.runtime()
    first, second, third = (desk.submit(rt, f"{i}.srt") for i in range(3))
    slot = rt._dispatch_slots[0]
    a, b = rt._claim_next_for_slot(slot), rt._claim_next_for_slot(slot)
    assert a[0]["id"] == first and b[0]["id"] == second
    rt.pause_all_jobs()
    rt.resume_all_jobs()
    rt.store.finish_run(first, a[0]["run_id"], status="paused")
    rt._on_dispatched_job_done(slot, a, SimpleNamespace(status="paused"), None)
    rt.cancel_or_delete_job(second, intent="cancel", run_id=b[0]["run_id"])
    assert rt._claim_next_for_slot(slot) is None
    rt.store.finish_run(second, b[0]["run_id"], status="cancelled")
    rt._on_dispatched_job_done(slot, b, SimpleNamespace(status="cancelled"), None)
    assert rt._can_dispatch_next()
    assert [j["id"] for j in rt.store.list_queued_jobs(limit=3)] == [first, third]
