import struct
from types import SimpleNamespace

import pytest

from asr.recovery import recover_short_ranges
from asr.review import review_ranges, review_text
from core.errors import AppError
from core.paths import WorkspacePaths
from core.settings import SettingsManager
from llm import translator
from llm.prompt import FormatRetryError, parse_sakura_reply, sakura_messages
from llm.vram import inspect_gguf_geometry


@pytest.mark.parametrize("loop", [True, False])
def test_broken_speaker_tail_preserves_end_for_recovery(loop):
    from asr.worker import _extract_segments_from_decode

    raw = "[0.18][S01]こんにちは[0.74][2.94][S02]うん[3.10][3.12][S02"
    out = SimpleNamespace(text=raw, truncated_at_cap=not loop)
    rows = _extract_segments_from_decode(out, 14.25, loop_detected=loop)
    assert out.text == raw
    assert [(s["start"], s["end"], s["text"]) for s in rows] == [
        (0.18, 0.74, "こんにちは"), (2.94, 3.1, "うん"),
    ]
    chunk = SimpleNamespace(start_s=0, start_frame=0, duration_s=14.25)
    result = dict(segments=rows, degraded_ranges=[dict(start=0, end=14.25, empty=False)])
    retry = [
        dict(start=1, end=3, text="重なっている"),
        dict(start=6.98, end=8.74, text="行きましょう"),
        dict(start=8.84, end=12.82, text="分かりました"),
        dict(start=13, end=15, text="範囲外です"),
    ]
    recover_short_ranges(chunk, result, 120, lambda a, b: dict(segments=retry), lambda _: None)
    assert [(s["start"], s["end"]) for s in result["segments"]] == [
        (0.18, 0.74), (2.94, 3.1), (7.98, 9.74), (9.84, 13.82),
    ]
    assert result["degraded_ranges"] == [dict(start=0, end=14.25, empty=False, recovered_count=2)]


@pytest.mark.parametrize("speakers, count", [("1111", 1), ("1212", 4)])
def test_loop_tail_only_collapses_same_speaker(speakers, count):
    from asr.worker import _extract_segments_from_decode

    raw = "".join(f"[{i}][S0{speaker}]うん[{i+1}]" for i, speaker in enumerate(speakers))
    out = SimpleNamespace(text=raw + "[4.1][S02", truncated_at_cap=False)
    rows = _extract_segments_from_decode(out, 14.25, loop_detected=True)
    assert len(rows) == count
    assert rows[-1]["end"] == count


def test_repair_does_not_invent_missing_time_or_speech():
    from asr.worker import _extract_segments_from_decode

    out = SimpleNamespace(text="[1][S01]こんにちは[S02", truncated_at_cap=True)
    rows = _extract_segments_from_decode(out, 14.25, loop_detected=False)
    # No end timestamp to preserve. Use upstream's bounded estimate without inventing a second speaker.
    assert len(rows) == 1 and rows[0]["start"] == 1
    assert 1 < rows[0]["end"] < 14.25
    assert rows == _extract_segments_from_decode(
        SimpleNamespace(text=out.text, truncated_at_cap=False), 14.25, loop_detected=False,
    )
    out.text = "[3.12][S02"
    assert not _extract_segments_from_decode(out, 14.25, loop_detected=False)
    chunk = SimpleNamespace(start_s=0, start_frame=0, duration_s=14.25)
    result = dict(segments=[], degraded_ranges=[dict(start=0, end=14.25, empty=True)])
    recover_short_ranges(chunk, result, 120, lambda a, b: dict(segments=[]), pytest.fail)
    assert not result["segments"]


def test_retry_keeps_prefix_and_uses_local_time():
    chunk = SimpleNamespace(start_s=0, start_frame=0, duration_s=15)
    prefix = dict(start=0, end=2, text="はい")
    response = {"segments": [prefix], "degraded_ranges": [dict(start=0, end=15, empty=False)]}

    def decode(a, b):
        assert (a, b) == (1, 46)
        return {"segments": [dict(start=0, end=2, text="こんばんは"),
                             dict(start=2, end=5, text="行きましょう"),
                             dict(start=6, end=8, text="  "),
                             dict(start=14, end=17, text="さようなら")]}

    recover_short_ranges(chunk, response, 90, decode, lambda _: None)
    assert response["segments"] == [prefix, dict(start=3, end=6, text="行きましょう")]
    assert response["degraded_ranges"] and response["used_enhanced_retry"]
    assert response["degraded_ranges"] == [dict(start=0, end=15, empty=False, recovered_count=1)]


def test_batch_retry_after_stream_before_strict_empty_check(tmp_path, monkeypatch):
    from asr import worker
    from core.gpu import GpuCoordinator, GpuDeviceInfo

    ws = WorkspacePaths(tmp_path)
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current().with_overrides(ASR_PARALLEL=2, ASR_DEGRADED_TOLERANCE="strict")
    mgr = worker.AsrWorkerManager(ws, gpu=GpuCoordinator())
    wav = tmp_path / "input.wav"
    wav.write_bytes(b"fake")
    pair = SimpleNamespace(model_path=wav, mmproj_path=wav, model_sha256="a"*64, mmproj_sha256="b"*64)
    gpu = GpuDeviceInfo(index=0, name="Test GPU", total_mb=16384, free_mb=14000, used_mb=2384, backend="vulkan")
    monkeypatch.setattr(worker, "inspect_local_asr_pair", lambda *a, **kw: pair)
    monkeypatch.setattr(worker, "ensure_llama_runtime", lambda *a, **kw: tmp_path)
    monkeypatch.setattr(worker, "require_cuda_gpu", lambda **kw: gpu)
    monkeypatch.setattr(mgr, "_schedule_idle_shutdown", lambda *a: None)
    events = []

    def load(*args, **kwargs):
        mgr._loaded_parallel = 2
        return SimpleNamespace(poll=lambda: None)

    def batch(proc, payload, *, on_chunk_done, **kwargs):
        on_chunk_done(dict(item_id=1, segments=[], degraded_ranges=[
            dict(start=5, end=20, reason="loop_detected", empty=True)
        ]))
        on_chunk_done(dict(item_id=0, segments=[]))
        events.append("batch_done")
        return dict(ok=True)

    def retry(proc, payload, **kwargs):
        assert events == ["batch_done"]
        assert (payload["start_frame"], payload["end_frame"]) == (60 * 16000, 105 * 16000)
        events.append("retry")
        return dict(ok=True, segments=[dict(start=7, end=10, text="行きましょう")])

    monkeypatch.setattr(mgr, "_ensure_worker_loaded", load)
    monkeypatch.setattr(mgr, "_send_batch_command", batch)
    monkeypatch.setattr(mgr, "_send_command", retry)
    chunks = [
        worker.AudioChunkSpec(i, i*60, (i+1)*60, wav, f"h{i}", 60,
                              start_frame=i*960000, end_frame=(i+1)*960000)
        for i in range(2)
    ]
    degraded = []
    rows = mgr.transcribe_chunks(chunks, snap, out_degraded_ranges=degraded)
    assert events == ["batch_done", "retry"]
    assert [(r["start"], r["end"]) for r in rows] == [(67, 70)]
    assert degraded == [dict(start=65, end=80, reason="loop_detected", empty=False, recovered_count=1)]


@pytest.mark.parametrize("text", ["うん" * 10, "字幕翻訳", "え"])
def test_reject_unsafe_retry(text):
    chunk = SimpleNamespace(start_s=60, start_frame=960000, duration_s=15)
    result = dict(segments=[], degraded_ranges=[dict(start=0, end=15, empty=True)])
    recover_short_ranges(chunk, result, 120,
                         lambda a, b: dict(segments=[dict(start=7, end=10, text=text)]), pytest.fail)
    assert not result["segments"] and result["degraded_ranges"][0]["empty"]


def test_review_only_marks(tmp_path):
    rows = [dict(start=i, end=i+1, text="うん") for i in range(4)]
    rows.append(dict(start=10, end=31, text="え"))
    marks = review_ranges(rows, 60, None, tmp_path)
    assert len(marks) == 2 and len(rows) == 5
    assert "00:00:00 – 00:00:04" in review_text(marks)


def test_sakura_alignment():
    with pytest.raises(FormatRetryError):
        parse_sakura_reply("早上好\n\n晚上好", [0, 1, 2])
    assert sakura_messages(["はい\nそうです"])[0]["content"].endswith("\nはい そうです")


def test_sakura_split_and_cache(tmp_path, monkeypatch):
    ws = WorkspacePaths(tmp_path)
    ws.ensure_runtime_dirs()
    path = tmp_path / "model.gguf"

    def string(s):
        return struct.pack("<Q", len(s)) + s

    header = struct.pack("<4sIQQ", b"GGUF", 3, 0, 2)
    for k, v in [(b"general.name", b"Sakura-14B-Qwen3"), (b"general.version", b"v2.0beta1")]:
        header += string(k) + struct.pack("<I", 8) + string(v)
    path.write_bytes(header)
    assert inspect_gguf_geometry(path).sakura
    snap = SettingsManager(ws).save({"LOCAL_TRANSLATION_GGUF_PATH": str(path), "TRANSLATION_BACKEND": "llamacpp"})
    engine = translator.SubtitleTranslator(ws, gpu=translator.GpuCoordinator())
    endpoint = SimpleNamespace(model_path=path, base_url="fake", plan=SimpleNamespace(parallel=1, ctx_per_slot=2048))
    monkeypatch.setattr(engine.local_server, "ensure_running", lambda *a, **kw: endpoint)
    calls = []

    def chat(url, messages, **kwargs):
        assert kwargs["sakura"] and kwargs["temperature"] == 0.1 and kwargs["repeat_penalty"] == 1
        assert len(messages) == 1 and "###" not in messages[0]["content"]
        calls.append(messages[0]["content"])
        return ["两个合并", "早上好", "晚上好"][len(calls)-1]

    monkeypatch.setattr(translator, "call_llamacpp_chat", chat)
    cues = [dict(id=0, text="おはよう"), dict(id=1, text="こんばんは")]
    assert engine.translate_cues(cues, snap) == ["早上好", "晚上好"]
    assert len(calls) == 3
    monkeypatch.setattr(engine.local_server, "ensure_running", lambda *a, **kw: pytest.fail("cache miss"))
    assert engine.translate_cues(cues, snap) == ["早上好", "晚上好"]
    with pytest.raises(AppError, match="Sakura"):
        engine.translate_cues(cues, snap.with_overrides(TARGET_LANG="English"))


def test_review_archive(tmp_path):
    from pipeline.publisher import extract_source_cues_from_archive, publish_job_outputs, verify_generation_dir

    ws = WorkspacePaths(tmp_path)
    ws.ensure_runtime_dirs()
    rows = [dict(start=0, end=25, speaker="S01", text="はい")]
    marks = review_ranges(rows, 25, None, tmp_path)
    target = tmp_path / "sample.srt"
    result = publish_job_outputs(
        ws, job_id="review", run_id="one", video_path=tmp_path / "sample.mp4",
        target_srt_path=target, mode="ja_only", target_lang="简体中文", cues=rows,
        translations=None, run_log_path=None, metadata={"review_ranges": marks},
    )
    archive = result.generation_dir
    assert "review.txt" in verify_generation_dir(archive)["files"]
    assert (archive / "review.txt").read_text("utf-8-sig") == review_text(marks)
    assert extract_source_cues_from_archive(archive)[1]["review_ranges"] == marks
    assert "はい" in target.read_text("utf-8-sig")


def test_sakura_memory_plan(tmp_path, monkeypatch):
    from dataclasses import replace
    from llm import vram

    geom = replace(vram.DEFAULT_HYMT3_GEOMETRY, weights_mib=11560, n_layer=40, sakura=True)
    monkeypatch.setattr(vram, "inspect_gguf_geometry", lambda p: geom)
    device = SimpleNamespace(backend="cuda", index=0, runtime_name="CUDA0", total_mb=16303, free_mb=11590)
    plan = vram.plan_llama_vram(tmp_path, {}, device=device)
    assert plan.auto_fit and plan.parallel == 1
    device.free_mb = 15000
    assert not vram.plan_llama_vram(tmp_path, {}, device=device).auto_fit


def test_stop_hints_are_exact_and_respect_custom_glossary():
    hints = translator._stop_hints
    entry = translator.GlossaryEntry
    assert hints(["やめてよ！"], []) == [entry("やめてよ", "住手")]
    assert not hints(["やめないで", "ダメじゃないよ", "もうやめてよ"], [])
    assert hints(["やめて", "やめないで"], []) == [entry("やめて", "住手")]
    assert not hints(["やめて", "もうやめてほしい"], [])
    custom = [entry("やめて", "停下")]
    assert hints(["やめて"], custom) == custom


@pytest.mark.parametrize("guard,fallback", [(True, True), (True, False), (False, True), (False, False)])
def test_local_guards(tmp_path, monkeypatch, guard, fallback):
    from pathlib import Path

    js = Path("src/web/static/js/settings.js").read_text("utf8")
    assert translator.SPICY_STYLE_PROMPT in js
    ws = WorkspacePaths(tmp_path)
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current().with_overrides(
        LOCAL_STOP_PHRASE_GUARD=str(int(guard)), LOCAL_SPICY_FALLBACK=str(int(fallback)),
        TRANSLATION_STYLE=translator.SPICY_STYLE_PROMPT,
    )
    assert translator._local_guards(snap.with_overrides(TARGET_LANG="English")) == (False, False)
    assert translator._local_guards(snap.with_overrides(TRANSLATION_STYLE="自定义")) == (guard, False)
    engine = translator.SubtitleTranslator(ws, gpu=translator.GpuCoordinator())
    ep = SimpleNamespace(model_path=tmp_path / "fake.gguf", base_url="fake", plan=SimpleNamespace(parallel=1, ctx_per_slot=2048))
    monkeypatch.setattr(engine.local_server, "ensure_running", lambda *a, **kw: ep)
    calls = []
    replies = iter(["缺少分隔符", "住手", "好的", "あ", "あ", "住手"])

    def chat(url, messages, **kwargs):
        calls.append(messages[0]["content"])
        return next(replies)

    monkeypatch.setattr(translator, "call_llamacpp_chat", chat)
    cues = [dict(id=0, text="やめて"), dict(id=1, text="はい")]
    assert engine.translate_cues(cues, snap) == ["住手", "好的"]
    assert engine.translate_cues([dict(id=0, text="やめてよ")], snap) == ["住手"]
    assert len(calls) == 6
    assert [translator.SPICY_STYLE_PROMPT in c for c in calls] == [
        True, not fallback, not fallback, True, not fallback, not fallback,
    ]
    assert [("翻译成 住手" in c) for c in calls] == [guard, guard, False, guard, guard, guard]
