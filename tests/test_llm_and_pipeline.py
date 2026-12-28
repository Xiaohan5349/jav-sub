"""Unit tests for LLM prompt/repair, GGUF VRAM sizing, PipelineRunner, and headless CLI."""

from __future__ import annotations

import json
import re
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cli import run_cli
from core.paths import WorkspacePaths
from core.settings import SettingsManager
from core.store import JobStore, NewJobRequest
from llm import translator as translator_mod
from llm.cache import build_film_cache_key
from llm.prompt import (
    LOCAL_BATCH_DELIMITER,
    NO_KANA_PLAIN_GBNF,
    FormatRetryError,
    SourceContext,
    build_batch_messages,
    build_local_delimiter_messages,
    build_local_single_messages,
    check_cue_issues,
    map_hymt_target_lang,
    parse_glossary,
    parse_local_delimiter_reply,
    parse_local_single_reply,
    parse_translation_json,
    resolve_glossary_entries,
)
from llm.translator import SubtitleTranslator
from llm.vram import DEFAULT_HYMT3_GEOMETRY, estimate_vram_mib, plan_llama_vram
from pipeline.runner import PipelineRunner


def test_prompt_v41_focus_schema_and_response_parser() -> None:
    cues = [
        {"id": 0, "text": "昨日は雨だったけど、", "continues_from_previous": False, "continues_into_next": True},
        {"id": 1, "text": "今日は晴れてよかったね。", "continues_from_previous": True, "continues_into_next": False},
        {"id": 2, "text": "ちんぽが気持ちいい。", "continues_from_previous": False, "continues_into_next": False},
    ]
    ctx = SourceContext(cues)
    msgs = build_batch_messages(ctx, [1], target_lang="简体中文", glossary="ちんぽ-肉棒")
    assert len(msgs) == 2
    assert "semantic_units" in msgs[1]["content"]
    assert '"role":"context_only"' in msgs[1]["content"]

    parsed = parse_translation_json(
        '<think>reasoning...</think>{"translations":[{"id":1,"text":"“男：今天放晴真好呢”"},{"id":2,"text":"肉棒好舒服"}]}',
        [1, 2],
    )
    assert parsed[1] == "今天放晴真好呢"
    assert parsed[2] == "肉棒好舒服"

    # Without response_format, models may wrap JSON in prose or fenced blocks.
    parsed_prose_fence = parse_translation_json(
        '以下是翻译结果：\n```json\n{"translations":[{"id":1,"text":"今天放晴了"}]}\n```\n已完成。',
        [1],
    )
    assert parsed_prose_fence == {1: "今天放晴了"}

    parsed_prose_inline = parse_translation_json(
        '说明 {保留原意}：{"translations":[{"id":1,"text":"今天放晴了"},{"id":2,"text":"好舒服"}]}（共2条）',
        [1, 2],
    )
    assert parsed_prose_inline == {1: "今天放晴了", 2: "好舒服"}

    with pytest.raises(FormatRetryError):
        parse_translation_json('{"translations":[{"id":99,"text":"越界"}]}', [1, 2])
    with pytest.raises(FormatRetryError):
        parse_translation_json('{"translations":[{"id":1,"text":"a"},{"id":1,"text":"b"}]}', [1, 2])
    with pytest.raises(FormatRetryError):
        parse_translation_json("not valid json at all", [1])
    # Multiple candidate JSON objects (e.g. example + real output) must trigger retry, not silently pick first.
    with pytest.raises(FormatRetryError, match="多个 JSON 译文候选"):
        parse_translation_json(
            '格式示例：{"translations":[{"id":1,"text":"示例"}]}\n\n'
            '```json\n{"translations":[{"id":1,"text":"真实译文"}]}\n```',
            [1],
        )
    # Non-string text values or non-object entries must be rejected instead of coerced via str().
    for bad_payload in (
        '{"translations":[{"id":1,"text":false}]}',
        '{"translations":[{"id":1,"text":123}]}',
        '{"translations":[{"id":1,"text":["a"]}]}',
        '{"translations":[{"id":1,"text":{"a":1}}]}',
        '{"translations":["oops"]}',
    ):
        with pytest.raises(FormatRetryError):
            parse_translation_json(bad_payload, [1])

    glossary = parse_glossary("ちんぽ-肉棒")
    assert check_cue_issues("ちんぽ", "阴茎", target_lang="简体中文", glossary_entries=glossary) == ["glossary"]
    assert check_cue_issues("ありがとう", "ありがとう", target_lang="简体中文", glossary_entries=glossary) == ["echo", "kana"]


def test_prompt_style_dynamic_terms_slash_glossary_and_cache_key() -> None:
    cues = [{"id": 0, "text": "おちんちんとマンコが気持ちいい。"}]
    ctx = SourceContext(cues)

    # Slash shorthand expands multiple Japanese sources to one target term.
    multi = parse_glossary("田中/タナカ-Tanaka\nちんぽ／チンポ -> 大雕")
    assert [(e.source, e.target) for e in multi] == [
        ("田中", "Tanaka"),
        ("タナカ", "Tanaka"),
        ("ちんぽ", "大雕"),
        ("チンポ", "大雕"),
    ]

    # Auto body-term roots expand only for Chinese targets, and explicit overrides mask shorter roots.
    zh_entries = resolve_glossary_entries(
        "おちんちん-小鸡鸡",
        target_lang="简体中文",
        term_male="肉棒",
        term_female="小穴",
    )
    assert any(e.source == "マンコ" and e.target == "小穴" and e.is_auto for e in zh_entries)
    assert any(e.source == "ちんこ" and e.target == "肉棒" and e.is_auto for e in zh_entries)
    assert any(e.source == "チンコ" and e.target == "肉棒" and e.is_auto for e in zh_entries)
    assert check_cue_issues(
        "俺のちんこすごい", "我的那里好厉害", target_lang="简体中文", glossary_entries=zh_entries
    ) == ["glossary"]
    assert check_cue_issues(
        "俺のちんこすごい", "我的肉棒好厉害", target_lang="简体中文", glossary_entries=zh_entries
    ) == []
    # Common non-sexual words containing ちんこ/チンコ must not false-match auto body terms.
    from llm.prompt import _filter_glossary_for_text

    for normal_ja, normal_zh in (
        ("パチンコ店に行く", "去弹珠店"),
        ("ガチンコ勝負", "认真较量"),
        ("ぱちんこ", "弹珠机"),
        ("がちんこ", "来真的"),
    ):
        assert _filter_glossary_for_text(normal_ja, zh_entries) == []
        assert check_cue_issues(normal_ja, normal_zh, target_lang="简体中文", glossary_entries=zh_entries) == []
    assert check_cue_issues(
        "パチンコ帰りにチンコ出す", "从弹珠店回来掏出那里", target_lang="简体中文", glossary_entries=zh_entries
    ) == ["glossary"]
    custom_pachinko = resolve_glossary_entries("パチンコ-弹珠机", target_lang="简体中文", term_male="肉棒")
    assert check_cue_issues(
        "パチンコ店に行く", "去游戏厅", target_lang="简体中文", glossary_entries=custom_pachinko
    ) == ["glossary"]
    assert check_cue_issues(
        "おちんちんが気持ちいい", "小鸡鸡好舒服", target_lang="简体中文", glossary_entries=zh_entries
    ) == []
    assert check_cue_issues(
        "おちんちんとマンコ", "小鸡鸡和阴道", target_lang="简体中文", glossary_entries=zh_entries
    ) == ["glossary"]
    assert check_cue_issues(
        "おちんちんとマンコ", "小鸡鸡和小穴", target_lang="简体中文", glossary_entries=zh_entries
    ) == []

    en_entries = resolve_glossary_entries(
        "田中-Tanaka", target_lang="English", term_male="肉棒", term_female="小穴"
    )
    assert [(e.source, e.target) for e in en_entries] == [("田中", "Tanaka")]

    # Empty body terms omit the hardcoded Chinese wording note entirely.
    msgs_bare = build_batch_messages(
        ctx, [0], target_lang="简体中文", term_male="", term_female=""
    )
    assert "性器官" not in msgs_bare[0]["content"]
    assert "如实表达" in msgs_bare[0]["content"]

    # Non-empty style relaxes tone lock in system prompt and appends gentle user instruction.
    msgs_styled = build_batch_messages(
        ctx,
        [0],
        target_lang="简体中文",
        style="亲密对白直白撩人",
        term_male="肉棒",
        term_female="",
    )
    assert "如实表达" not in msgs_styled[0]["content"]
    assert "中文默认用词为「肉棒」" in msgs_styled[0]["content"]
    assert "小穴" not in msgs_styled[0]["content"]
    assert "注意翻译的风格符合【亲密对白直白撩人】，日常普通对白保持自然通顺。" in msgs_styled[1]["content"]

    # Cache keys isolate style & Chinese body terms, while ignoring hidden Chinese terms for English.
    base_kw = dict(backend="llamacpp", model_id="m", glossary="")
    k_zh_a = build_film_cache_key(cues, target_lang="简体中文", style="", term_male="肉棒", term_female="小穴", **base_kw)
    k_zh_b = build_film_cache_key(cues, target_lang="简体中文", style="色气", term_male="肉棒", term_female="小穴", **base_kw)
    k_zh_c = build_film_cache_key(cues, target_lang="简体中文", style="", term_male="", term_female="小穴", **base_kw)
    assert len({k_zh_a, k_zh_b, k_zh_c}) == 3

    k_en_a = build_film_cache_key(cues, target_lang="English", style="", term_male="肉棒", term_female="小穴", **base_kw)
    k_en_b = build_film_cache_key(cues, target_lang="English", style="", term_male="别的", term_female="", **base_kw)
    assert k_en_a == k_en_b


def test_translator_narrows_truncated_batches_and_repairs_kana(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ws = WorkspacePaths(tmp_path / "llm_ws")
    ws.ensure_runtime_dirs()
    mgr = SettingsManager(ws)
    snap = mgr.save(
        {
            "TRANSLATION_BACKEND": "openai",
            "API_KEY": "sk-test-key",
            "LLM_MODEL_NAME": "deepseek/deepseek-v4-flash",
        }
    )

    def _extract_req_ids(messages: list[dict[str, str]]) -> list[int]:
        m = re.search(r"requested_ids\s*=\s*(\[[^\]]*\])", messages[1]["content"])
        assert m is not None
        return [int(x) for x in json.loads(m.group(1))]

    cues = [{"id": i, "text": f"台詞テスト{i}です。"} for i in range(4)]
    calls: list[list[int]] = []

    def _fake_openai(messages: list[dict[str, str]], **_kw: Any) -> str:
        ids = _extract_req_ids(messages)
        calls.append(list(ids))
        if len(ids) > 2:
            raise translator_mod.ResponseTruncatedError("truncated")
        items = []
        for idx in ids:
            # Inject residual kana on cue 1 during first pass; fix it on repair pass.
            if idx == 1 and len([c for c in calls if 1 in c]) == 1:
                items.append({"id": idx, "text": "これは残留かな"})
            else:
                items.append({"id": idx, "text": f"测试台词 {idx}"})
        return json.dumps({"translations": items}, ensure_ascii=False)

    monkeypatch.setattr(translator_mod, "call_openai_chat", _fake_openai)
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    out = translator.translate_cues(cues, snap)
    assert out == ["测试台词 0", "测试台词 1", "测试台词 2", "测试台词 3"]
    # Truncated multi-cue batch bisects immediately without repeating the same batch.
    assert calls[:3] == [[0, 1, 2, 3], [0, 1], [2, 3]]

    # HTTPStatusError (e.g., 401 auth failure) must propagate immediately without bisecting into TRANSLATION_FAILED.
    import httpx
    from core.errors import classify_job_error

    auth_calls = 0

    def _fail_401(*_a: Any, **_kw: Any) -> str:
        nonlocal auth_calls
        auth_calls += 1
        req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        resp = httpx.Response(401, request=req, text="invalid key")
        raise httpx.HTTPStatusError("401", request=req, response=resp)

    monkeypatch.setattr(translator_mod, "call_openai_chat", _fail_401)
    fresh_cues = [{"id": i, "text": f"新しい台詞{i}"} for i in range(4)]
    with pytest.raises(httpx.HTTPStatusError) as exc_401:
        translator.translate_cues(fresh_cues, snap)
    assert auth_calls == 1
    assert classify_job_error(exc_401.value)[0] == "API_AUTH_ERROR"

    # Stage 1 repair TRANSLATION_FAILED on 1 suspect cue must soft-skip to Stage 2 instead of aborting.
    def _stage1_fails_stage2_recovers(messages: list[dict[str, str]], **_kw: Any) -> str:
        ids = _extract_req_ids(messages)
        user_msg = messages[1]["content"]
        if "严禁输出任何日文" in user_msg:
            return json.dumps({"translations": [{"id": i, "text": "修复成功"} for i in ids]}, ensure_ascii=False)
        if "复译要求" in user_msg:
            return '{"translations":[]}'
        return json.dumps(
            {"translations": [{"id": i, "text": "これは残留かな" if i == 0 else "正常译文"} for i in ids]},
            ensure_ascii=False,
        )

    monkeypatch.setattr(translator_mod, "call_openai_chat", _stage1_fails_stage2_recovers)
    repair_cues = [{"id": 0, "text": "修復テスト0"}, {"id": 1, "text": "修復テスト1"}]
    repaired_out = translator.translate_cues(repair_cues, snap)
    assert repaired_out == ["修复成功", "正常译文"]

    # Single-cue truncation shrinks context across retries until bare cue succeeds on attempt 2.
    single_has_prefix: list[bool] = []

    def _single_shrinks_context(messages: list[dict[str, str]], **_kw: Any) -> str:
        ids = _extract_req_ids(messages)
        has_prefix = "【全片字幕 JSON】" in messages[1]["content"]
        single_has_prefix.append(has_prefix)
        if has_prefix:
            raise translator_mod.ResponseTruncatedError("truncated")
        return json.dumps({"translations": [{"id": ids[0], "text": "单句缩减上下文成功"}]}, ensure_ascii=False)

    monkeypatch.setattr(translator_mod, "call_openai_chat", _single_shrinks_context)
    out_single = translator.translate_cues([{"id": 0, "text": "単文テスト"}], snap)
    assert out_single == ["单句缩减上下文成功"]
    assert single_has_prefix == [True, True, False]


def test_openai_chat_transport_endpoints_payload_and_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import httpx
    from core.errors import AppError
    import llm.transport as transport_mod

    assert (
        transport_mod._resolve_openai_endpoint("https://openrouter.ai/api/v1", "chat/completions")
        == "https://openrouter.ai/api/v1/chat/completions"
    )
    assert (
        transport_mod._resolve_openai_endpoint("https://api.deepseek.com", "chat/completions")
        == "https://api.deepseek.com/v1/chat/completions"
    )
    assert (
        transport_mod._resolve_openai_endpoint("https://ark.cn-beijing.volces.com/api/v3", "chat/completions")
        == "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
    )
    assert (
        transport_mod._resolve_openai_endpoint("https://open.bigmodel.cn/api/paas/v4", "models")
        == "https://open.bigmodel.cn/api/paas/v4/models"
    )
    assert (
        transport_mod._resolve_openai_endpoint("https://proxy.example/v1/chat/completions", "chat/completions")
        == "https://proxy.example/v1/chat/completions"
    )

    with pytest.raises(transport_mod.ResponseTruncatedError, match="API 输出达到长度上限被截断"):
        transport_mod._extract_chat_completion_text(
            {"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]}
        )
    with pytest.raises(transport_mod.ResponseTruncatedError, match="思考与输出总长度达到上限被截断"):
        transport_mod._extract_chat_completion_text(
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"reasoning_content": "thinking...", "content": ""},
                    }
                ]
            }
        )
    with pytest.raises(AppError) as refusal_exc:
        transport_mod._extract_chat_completion_text(
            {"choices": [{"finish_reason": "stop", "message": {"refusal": "policy blocked"}}]}
        )
    assert refusal_exc.value.code == "CONTENT_POLICY_BLOCKED"
    with pytest.raises(AppError) as filter_exc:
        transport_mod._extract_chat_completion_text(
            {"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}
        )
    assert filter_exc.value.code == "CONTENT_POLICY_BLOCKED"
    with pytest.raises(httpx.RemoteProtocolError):
        transport_mod._extract_chat_completion_text({"error": {"code": 502, "message": "upstream bad gateway"}})
    with pytest.raises(AppError) as embedded_policy_exc:
        transport_mod._extract_chat_completion_text({"error": {"code": 400, "message": "blocked by content_policy"}})
    assert embedded_policy_exc.value.code == "CONTENT_POLICY_BLOCKED"
    with pytest.raises(AppError) as embedded_secret_exc:
        transport_mod._extract_chat_completion_text(
            {
                "error": {
                    "code": 401,
                    "message": "Invalid key sk-proj-9999888877776666 / custom-embedded-secret",
                }
            },
            extra_secrets=("custom-embedded-secret",),
        )
    assert "9999888877776666" not in embedded_secret_exc.value.user_message
    assert "custom-embedded-secret" not in embedded_secret_exc.value.user_message

    # Retired API parameter keys are silently pruned from existing config.json on reload.
    ws = WorkspacePaths(tmp_path / "chat_transport_ws")
    ws.ensure_runtime_dirs()
    ws.config_file.write_text(
        json.dumps(
            {
                "TRANSLATION_BACKEND": "openai",
                "API_KEY": "sk-test-key",
                "OPENAI_COMPATIBILITY_BASE_URL": "https://api.openai.com/v1",
                "LLM_MODEL_NAME": "gpt-6-luna",
                "LLM_TEMPERATURE": "0.6",
                "TRANSLATION_MAX_TOKENS": "32768",
                "LLM_STRUCTURED_OUTPUT": "json_object",
            }
        ),
        encoding="utf-8",
    )
    snap = SettingsManager(ws).current()
    pruned_disk = json.loads(ws.config_file.read_text(encoding="utf-8"))
    for retired in ("LLM_TEMPERATURE", "TRANSLATION_MAX_TOKENS", "LLM_STRUCTURED_OUTPUT"):
        assert retired not in pruned_disk

    seen_reqs: list[tuple[str, dict[str, Any]]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_reqs.append((str(req.url), body))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"translations":[{"id":0,"text":"你好"}]}'},
                    }
                ]
            },
        )

    monkeypatch.setattr(
        transport_mod,
        "build_async_http_client",
        lambda *_a, **_kw: httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    out = transport_mod.call_openai_chat(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        snapshot=snap,
    )
    assert out == '{"translations":[{"id":0,"text":"你好"}]}'
    assert len(seen_reqs) == 1
    url, first_body = seen_reqs[0]
    assert url == "https://api.openai.com/v1/chat/completions"
    assert set(first_body.keys()) == {"model", "messages"}
    assert first_body["model"] == "gpt-6-luna"

    # classify_job_error surfaces upstream JSON error.message / redacted plain text instead of MDN URL.
    from core.errors import classify_job_error

    req_400 = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp_json_400 = httpx.Response(
        400,
        request=req_400,
        json={"error": {"message": "Unsupported model configuration for gpt-6-luna", "type": "invalid_request_error"}},
    )
    err_json_400 = httpx.HTTPStatusError(
        "Client error '400 Bad Request' for url 'https://api.openai.com/v1/chat/completions' "
        "For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/400",
        request=req_400,
        response=resp_json_400,
    )
    code_400, msg_400 = classify_job_error(err_json_400)
    assert code_400 == "API_HTTP_ERROR"
    assert "Unsupported model configuration for gpt-6-luna" in msg_400
    assert "developer.mozilla.org" not in msg_400

    resp_cred_400 = httpx.Response(
        400,
        request=httpx.Request(
            "POST",
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": "Bearer custom-secret-token-99"},
        ),
        text=(
            "upstream via http://alice:secret123@proxy.local:8080/v1?api_key=qsec456 "
            "rejected Bearer bear789 / sk-proj-1234567890abcdef / custom-secret-token-99"
        ),
    )
    _, msg_cred = classify_job_error(
        httpx.HTTPStatusError("400", request=resp_cred_400.request, response=resp_cred_400)
    )
    for leaked in ("secret123", "qsec456", "bear789", "1234567890abcdef", "custom-secret-token-99"):
        assert leaked not in msg_cred
    assert "http://***@proxy.local:8080/v1?api_key=***" in msg_cred

    # Unknown JSON bodies (e.g. echoed request payloads) or truncated/malformed JSON must not be dumped raw.
    resp_echo_json = httpx.Response(
        400,
        request=req_400,
        json={"echo": {"authorization": "Bearer leaked-echo-key", "body": {"messages": []}}},
    )
    _, msg_echo = classify_job_error(httpx.HTTPStatusError("400", request=req_400, response=resp_echo_json))
    assert "leaked-echo-key" not in msg_echo
    assert "400 Bad Request" in msg_echo

    resp_broken_json = httpx.Response(
        400,
        request=req_400,
        text='{"echo": "private subtitle cue text truncated...',
    )
    _, msg_broken_json = classify_job_error(
        httpx.HTTPStatusError("400", request=req_400, response=resp_broken_json)
    )
    assert "private subtitle cue" not in msg_broken_json
    assert "400 Bad Request" in msg_broken_json

    resp_html_502 = httpx.Response(
        502,
        request=req_400,
        text="<html><head><title>502 Bad Gateway</title></head><body>nginx</body></html>",
    )
    _, msg_html = classify_job_error(httpx.HTTPStatusError("502", request=req_400, response=resp_html_502))
    assert "502 Bad Gateway" in msg_html
    assert "<html>" not in msg_html

    # fetch_available_models also surfaces upstream JSON error details, while redacting 401 bodies.
    monkeypatch.setattr(
        transport_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    400,
                    request=r,
                    json={"error": {"message": "Invalid organization header"}},
                )
            )
        ),
    )
    with pytest.raises(AppError) as fetch_err:
        transport_mod.fetch_available_models(snap)
    assert fetch_err.value.code == "MODELS_FETCH_FAILED"
    assert "Invalid organization header" in fetch_err.value.user_message
    assert "developer.mozilla.org" not in fetch_err.value.user_message

    monkeypatch.setattr(
        transport_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    401,
                    request=r,
                    json={"error": {"message": "Incorrect API key provided: sk-test-key"}},
                )
            )
        ),
    )
    with pytest.raises(AppError) as fetch_401:
        transport_mod.fetch_available_models(snap)
    assert fetch_401.value.code == "MODELS_FETCH_FAILED"
    assert "sk-test-key" not in fetch_401.value.user_message
    assert "鉴权失败" in fetch_401.value.user_message


def test_vram_planner_adapts_slots_to_8gb_and_16gb_cards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.gpu import GpuDeviceInfo
    import llm.vram as vram_mod

    ws = WorkspacePaths(tmp_path / "vram_ws")
    mgr = SettingsManager(ws)
    snap = mgr.current()
    est_4_slot = estimate_vram_mib(DEFAULT_HYMT3_GEOMETRY, 4, 2048)
    assert 5600 < est_4_slot < 6000

    monkeypatch.setattr(
        vram_mod,
        "probe_nvidia_gpus",
        lambda: [GpuDeviceInfo(index=0, name="RTX 4060 Ti", total_mb=8188, free_mb=7600, used_mb=588)],
    )
    plan_8g = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_8g.ctx_per_slot == 2048 and 4 <= plan_8g.parallel <= 6

    # Pure single-cue mode (batch_size=1) uses 1024 ctx/slot and fits up to 8 slots on 8 GB.
    snap_single = snap.with_overrides(LOCAL_TRANSLATION_BATCH_SIZE=1)
    plan_8g_single = plan_llama_vram(tmp_path / "missing.gguf", snap_single)
    assert plan_8g_single.ctx_per_slot == 1024 and plan_8g_single.parallel == 8

    # Tight free VRAM smoothly scales down to fewer slots without OOM.
    monkeypatch.setattr(
        vram_mod,
        "probe_nvidia_gpus",
        lambda: [GpuDeviceInfo(index=0, name="RTX 4060 Ti", total_mb=8188, free_mb=6200, used_mb=1988)],
    )
    plan_8g_tight = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_8g_tight.ctx_per_slot == 2048 and 1 <= plan_8g_tight.parallel < plan_8g.parallel

    monkeypatch.setattr(
        vram_mod,
        "probe_nvidia_gpus",
        lambda: [GpuDeviceInfo(index=0, name="RTX 4080", total_mb=16376, free_mb=15200, used_mb=1176)],
    )
    plan_16g = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_16g.parallel == 8 and plan_16g.ctx_per_slot == 2048


def test_pipeline_runner_end_to_end_and_failed_audio_retention(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ws = WorkspacePaths(tmp_path / "pipe_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, settings, store)

    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"fake-mp4-data")

    def _fake_extract(_v: Path, out_wav: Path, **_kw: Any) -> Path:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(16000 * 3, dtype=np.int16).tobytes())
        return out_wav

    import pipeline.runner as runner_mod

    from core.media import MediaProbeInfo

    monkeypatch.setattr(runner_mod, "probe_media_info", lambda *_a, **_kw: MediaProbeInfo(duration_s=3.0))
    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract)

    # 1. Simulate ASR failure: extracted WAV must remain in tmp/jobs/<id>/audio/
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
    )
    ids, _, _ = store.submit_batch(
        [NewJobRequest(video_path=video, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
    )
    jid = ids[0]
    res_fail = runner.execute_job(jid)
    assert res_fail is not None and res_fail.status == "failed"
    assert res_fail.error_code == "OUT_OF_MEMORY"
    assert any((ws.jobs_tmp_dir / jid / "audio").glob("*.wav"))

    # 2. Retry with mocked ASR + translation: succeeds, writes SRT & outputs/, cleans tmp/jobs/<id>/
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: [{"start": 0.2, "end": 2.2, "speaker": "S01", "text": "こんにちは。"}],
    )
    monkeypatch.setattr(
        runner.translator,
        "translate_cues",
        lambda *_a, **_kw: ["你好。"],
    )
    store.prepare_retry(jid, backend="llamacpp", target_lang="简体中文", max_workers=2)
    res_ok = runner.execute_job(jid)
    assert res_ok is not None and res_ok.status == "done" and res_ok.cue_count == 1
    rec_after, _, _, _ = store.get_job(jid)
    assert rec_after is not None and isinstance(rec_after["duration_s"], float) and rec_after["duration_s"] >= 0.0
    assert (tmp_path / "sample-a.srt").is_file()
    assert "你好" in (tmp_path / "sample-a.srt").read_text(encoding="utf-8")
    assert not (ws.jobs_tmp_dir / jid).exists()
    assert (ws.outputs_dir / jid / "latest.json").is_file()
    store.close()


def test_headless_cli_config_and_doctor_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import io
    import sys

    from core.events import AppEvent
    from pipeline.runner import JobRunResult, PipelineRunner

    ws = WorkspacePaths(tmp_path / "cli_ws")
    rc_set = run_cli(["config", "set", "TARGET_LANG=繁體中文", "--json"], paths=ws)
    assert rc_set == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["settings"]["TARGET_LANG"] == "繁體中文"

    run_cli(["doctor", "--json"], paths=ws)
    doc = json.loads(capsys.readouterr().out)
    assert "ffmpeg" in doc and "cuda" in doc and "models" in doc

    # Verify `run --json` flushes stdout on every streamed JSONL event (no `write() or flush()` short-circuit).
    sample_vid = tmp_path / "sample-flush.mp4"
    sample_vid.write_bytes(b"fake")

    class _TrackingStdout(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self.flush_count = 0

        def flush(self) -> None:
            self.flush_count += 1
            super().flush()

    def _fake_exec(self: PipelineRunner, job_id: str, **_kw: Any) -> JobRunResult:
        self.event_bus.publish(AppEvent(kind="log", job_id=job_id, message="progress 1"))
        self.event_bus.publish(AppEvent(kind="job", job_id=job_id, stage="done", percent=100.0))
        return JobRunResult(
            job_id=job_id,
            run_id="r1",
            status="done",
            srt_path=str(tmp_path / "sample-flush.srt"),
            cue_count=1,
            duration_s=0.1,
        )

    tracker = _TrackingStdout()
    monkeypatch.setattr(PipelineRunner, "execute_job", _fake_exec)
    monkeypatch.setattr(sys, "stdout", tracker)
    rc_run = run_cli(["run", str(sample_vid), "--mode", "ja_only", "--json"], paths=ws)
    assert rc_run == 0
    lines = [json.loads(ln) for ln in tracker.getvalue().splitlines() if ln.strip()]
    assert [ev["kind"] for ev in lines] == ["log", "job", "summary"]
    assert tracker.flush_count >= 3


def test_local_translator_adapts_sampling_and_budget_on_single_cue_truncation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm.local_server import LocalServerEndpoint
    from llm.vram import LlamaVramPlan

    ws = WorkspacePaths(tmp_path / "local_retry_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save({"TRANSLATION_BACKEND": "llamacpp"})

    cues = [{"id": 0, "text": "とても長いテスト台詞です。" * 4}]
    seen_calls: list[dict[str, Any]] = []

    def _fake_llama(
        _base_url: str,
        messages: list[dict[str, str]],
        *,
        grammar: str = "",
        max_tokens: int,
        temperature: float = 0.7,
        repeat_penalty: float = 1.05,
        **_kw: Any,
    ) -> str:
        assert len(messages) == 1 and messages[0]["role"] == "user"
        seen_calls.append(
            {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "repeat_penalty": repeat_penalty,
                "grammar": grammar,
                "user_len": len(messages[0]["content"]),
            }
        )
        if len(seen_calls) == 1:
            raise translator_mod.ResponseTruncatedError("本地 llama-server 输出达到长度上限被截断")
        return "这是一句很长的测试台词。"

    fake_plan = LlamaVramPlan(
        ctx_per_slot=2048,
        parallel=1,
        total_ctx=2048,
        estimated_vram_mib=5500.0,
    )
    fake_ep = LocalServerEndpoint(
        base_url="http://127.0.0.1:19999",
        model_path=tmp_path / "fake.gguf",
        plan=fake_plan,
    )

    monkeypatch.setattr(translator_mod, "call_llamacpp_chat", _fake_llama)
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    shutdown_calls: list[bool] = []
    monkeypatch.setattr(translator.local_server, "ensure_running", lambda *_a, **_kw: fake_ep)
    monkeypatch.setattr(translator.local_server, "shutdown", lambda: shutdown_calls.append(True) or True)

    out = translator.translate_cues(cues, snap)
    assert out == ["这是一句很长的测试台词。"]
    assert len(shutdown_calls) == 1
    assert len(seen_calls) == 2
    assert seen_calls[0]["temperature"] == pytest.approx(0.7)
    assert seen_calls[0]["repeat_penalty"] == pytest.approx(1.05)
    assert seen_calls[1]["temperature"] < seen_calls[0]["temperature"]
    assert seen_calls[1]["repeat_penalty"] > seen_calls[0]["repeat_penalty"]
    assert seen_calls[1]["max_tokens"] > seen_calls[0]["max_tokens"]
    assert seen_calls[1]["max_tokens"] <= 2048 - 256


def test_local_native_delimiters_fallback_and_stage2_plain_gbnf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm.local_server import LocalServerEndpoint
    from llm.vram import LlamaVramPlan

    assert map_hymt_target_lang("简体中文") == ("中文", True)
    assert map_hymt_target_lang("繁體中文") == ("繁体中文", True)
    assert map_hymt_target_lang("English") == ("English", False)

    cues = [
        {"id": 0, "start": 0.0, "end": 2.0, "text": "先輩、おはようございます。"},
        {"id": 1, "start": 2.1, "end": 4.0, "text": "こんにちは。"},
        {"id": 2, "start": 4.2, "end": 6.0, "text": "— 行こう！\n— 待って！"},
    ]
    gloss = resolve_glossary_entries("先輩-学长\n部長-部长", target_lang="简体中文")
    delim_msgs = build_local_delimiter_messages(
        cues, [0, 1, 2], target_lang="简体中文", glossary_entries=gloss, style="轻松自然"
    )
    assert len(delim_msgs) == 1 and delim_msgs[0]["role"] == "user"
    assert "先輩 翻译成 学长" in delim_msgs[0]["content"]
    assert "部長 翻译成 部长" not in delim_msgs[0]["content"]  # Per-batch filtered
    assert "严格符合【轻松自然】" in delim_msgs[0]["content"]
    assert "两行 `— `" in delim_msgs[0]["content"]
    assert parse_local_delimiter_reply(
        f"学长，早上好。\n{LOCAL_BATCH_DELIMITER}\n你好。\n{LOCAL_BATCH_DELIMITER}\n— 走吧！\n— 等等！",
        [0, 1, 2],
    ) == {0: "学长，早上好。", 1: "你好。", 2: "— 走吧！\n— 等等！"}

    single_msgs = build_local_single_messages(cues, 1, target_lang="简体中文", glossary_entries=gloss)
    assert len(single_msgs) == 1 and "【上下文对白】" in single_msgs[0]["content"]
    assert parse_local_single_reply("<think>x</think>【待翻译台词】\n你好。") == "你好。"

    # End-to-end local native flow: delimiter count mismatch falls back to single-cue,
    # and residual kana triggers Stage 1 -> Stage 2 plain-text no-kana GBNF.
    ws = WorkspacePaths(tmp_path / "local_delim_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save({"TRANSLATION_BACKEND": "llamacpp", "TRANSLATION_CUSTOM_GLOSSARY": "先輩-学长"})

    fake_ep = LocalServerEndpoint(
        base_url="http://127.0.0.1:19997",
        model_path=tmp_path / "fake.gguf",
        plan=LlamaVramPlan(2048, 2, 4096, 5600.0),
    )
    seen_grammars: list[str] = []

    def _fake_llama(
        _base_url: str,
        messages: list[dict[str, str]],
        *,
        grammar: str = "",
        **_kw: Any,
    ) -> str:
        seen_grammars.append(grammar)
        content = messages[0]["content"]
        # First call is Delimiters batch: simulate a 2-segment mismatch instead of 3.
        if LOCAL_BATCH_DELIMITER in content:
            return f"学长，早上好。\n{LOCAL_BATCH_DELIMITER}\n你好。"
        if "【待翻译台词】\n先輩、おはようございます。" in content:
            return "学长，早上好。"
        if "【待翻译台词】\nこんにちは。" in content:
            # Stage 2 GBNF fixes the stubborn kana echo.
            return "你好。" if grammar == NO_KANA_PLAIN_GBNF else "こんにちは。"
        return "— 走吧！\n— 等等！"

    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    monkeypatch.setattr(translator_mod, "call_llamacpp_chat", _fake_llama)
    monkeypatch.setattr(translator.local_server, "ensure_running", lambda *_a, **_kw: fake_ep)
    monkeypatch.setattr(translator.local_server, "shutdown", lambda: True)

    out = translator.translate_cues(cues, snap)
    assert out == ["学长，早上好。", "你好。", "— 走吧！\n— 等等！"]
    assert NO_KANA_PLAIN_GBNF in seen_grammars

    # Local and OpenAI cache keys stay isolated by their respective prompt versions.
    k_local = build_film_cache_key(cues, backend="llamacpp", model_id="m", target_lang="简体中文", glossary="")
    k_api = build_film_cache_key(cues, backend="openai", model_id="m", target_lang="简体中文", glossary="")
    assert k_local != k_api

    # Scene-gap batching splits across long pauses (e.g. >15s) while keeping API batches unsplit.
    gap_cues = [
        {"id": 0, "start": 0.0, "end": 2.0, "text": "scene1-a"},
        {"id": 1, "start": 3.0, "end": 5.0, "text": "scene1-b"},
        {"id": 2, "start": 65.0, "end": 67.0, "text": "scene2-a"},
        {"id": 3, "start": 68.0, "end": 70.0, "text": "scene2-b"},
    ]
    assert translator_mod.plan_translation_batches(
        gap_cues, [0, 1, 2, 3], max_items=12, max_source_chars=1200, max_gap_s=15.0
    ) == [[0, 1], [2, 3]]
    assert translator_mod.plan_translation_batches(
        gap_cues, [0, 1, 2, 3], max_items=12, max_source_chars=1200
    ) == [[0, 1, 2, 3]]


def test_local_translator_unloads_llama_server_even_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm.local_server import LocalServerEndpoint
    from llm.vram import LlamaVramPlan

    ws = WorkspacePaths(tmp_path / "local_unload_err_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save({"TRANSLATION_BACKEND": "llamacpp"})
    cues = [{"id": 0, "text": "テストです。"}]

    fake_ep = LocalServerEndpoint(
        base_url="http://127.0.0.1:19998",
        model_path=tmp_path / "fake.gguf",
        plan=LlamaVramPlan(4096, 1, 4096, 5500.0),
    )
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    shutdown_calls: list[bool] = []
    monkeypatch.setattr(translator.local_server, "ensure_running", lambda *_a, **_kw: fake_ep)
    monkeypatch.setattr(translator.local_server, "shutdown", lambda: shutdown_calls.append(True) or True)
    monkeypatch.setattr(
        translator_mod,
        "call_llamacpp_chat",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    with pytest.raises(RuntimeError, match="boom"):
        translator.translate_cues(cues, snap)
    assert len(shutdown_calls) == 1


def test_empty_translation_reply_terminates_without_unbounded_recursion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.errors import AppError

    ws = WorkspacePaths(tmp_path / "empty_reply_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save(
        {
            "TRANSLATION_BACKEND": "openai",
            "API_KEY": "sk-test-key",
            "LLM_MODEL_NAME": "deepseek/deepseek-v4-flash",
        }
    )
    cues = [{"id": 0, "text": "こんにちは"}, {"id": 1, "text": "ありがとう"}]
    call_count = 0

    def _always_empty(*_a: Any, **_kw: Any) -> str:
        nonlocal call_count
        call_count += 1
        assert call_count <= 20, "unbounded empty translation retry loop"
        return '{"translations":[]}'

    monkeypatch.setattr(translator_mod, "call_openai_chat", _always_empty)
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    with pytest.raises(AppError) as exc_info:
        translator.translate_cues(cues, snap)
    assert exc_info.value.code == "TRANSLATION_FAILED"
    assert call_count <= 10


def test_cache_model_identity_and_continuation_digest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.hub import repo_dir_slug

    ws = WorkspacePaths(tmp_path / "id_ws")
    ws.ensure_runtime_dirs()
    mgr = SettingsManager(ws)

    gguf_a = tmp_path / "model-a.gguf"
    gguf_b = tmp_path / "model-b.gguf"
    gguf_a.write_bytes(b"aaa")
    gguf_b.write_bytes(b"bbbbbb")
    snap_a = mgr.save({"TRANSLATION_BACKEND": "llamacpp", "LOCAL_TRANSLATION_GGUF_PATH": str(gguf_a)})
    snap_b = mgr.save({"TRANSLATION_BACKEND": "llamacpp", "LOCAL_TRANSLATION_GGUF_PATH": str(gguf_b)})
    assert translator_mod._cache_model_identity(ws, "llamacpp", snap_a) != translator_mod._cache_model_identity(ws, "llamacpp", snap_b)

    # Default-location GGUF replacement (even identical byte length) invalidates cache identity.
    snap_def = mgr.save({"TRANSLATION_BACKEND": "llamacpp", "LOCAL_TRANSLATION_GGUF_PATH": ""})
    def_dir = ws.models_dir / repo_dir_slug(str(snap_def.get("LOCAL_TRANSLATION_MODEL_REPO")))
    def_dir.mkdir(parents=True, exist_ok=True)
    def_file = def_dir / str(snap_def.get("LOCAL_TRANSLATION_MODEL_FILE"))
    def_file.write_bytes(b"weights-v1")
    id_def1 = translator_mod._cache_model_identity(ws, "llamacpp", snap_def)
    def_file.write_bytes(b"weights-v2")
    id_def2 = translator_mod._cache_model_identity(ws, "llamacpp", snap_def)
    assert id_def1 != id_def2

    # Relative explicit path resolves against workspace root regardless of current working directory.
    rel_file = ws.root / "custom.gguf"
    rel_file.write_bytes(b"rel-v1")
    snap_rel = mgr.save({"TRANSLATION_BACKEND": "llamacpp", "LOCAL_TRANSLATION_GGUF_PATH": "custom.gguf"})
    id_rel_root = translator_mod._cache_model_identity(ws, "llamacpp", snap_rel)
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    assert translator_mod._cache_model_identity(ws, "llamacpp", snap_rel) == id_rel_root
    rel_file.write_bytes(b"rel-v2")
    assert translator_mod._cache_model_identity(ws, "llamacpp", snap_rel) != id_rel_root

    snap_api1 = mgr.save(
        {
            "TRANSLATION_BACKEND": "openai",
            "OPENAI_COMPATIBILITY_BASE_URL": "https://user:secret@a.example/v1?token=xyz",
            "LLM_MODEL_NAME": "same-model",
        }
    )
    snap_api2 = mgr.save(
        {
            "TRANSLATION_BACKEND": "openai",
            "OPENAI_COMPATIBILITY_BASE_URL": "https://b.example/v1",
            "LLM_MODEL_NAME": "same-model",
        }
    )
    id_api1 = translator_mod._cache_model_identity(ws, "openai", snap_api1)
    id_api2 = translator_mod._cache_model_identity(ws, "openai", snap_api2)
    assert id_api1 != id_api2
    assert "secret" not in id_api1 and "xyz" not in id_api1

    base_kw = dict(backend="llamacpp", model_id="m", target_lang="简体中文", glossary="")
    k1 = build_film_cache_key([{"text": "今日は"}], **base_kw)
    k2 = build_film_cache_key([{"text": "今日は", "continues_into_next": True}], **base_kw)
    assert k1 != k2


def test_runner_marks_job_failed_when_log_init_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from pipeline import runner as runner_mod

    ws = WorkspacePaths(tmp_path / "log_err_ws")
    ws.ensure_runtime_dirs()
    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"v")
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    try:
        ids, _, _ = store.submit_batch(
            [NewJobRequest(video_path=video, output_dir=str(tmp_path), mode="ja_only", target_lang="简体中文", backend="llamacpp")]
        )
        monkeypatch.setattr(
            runner_mod,
            "_create_job_logger",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("cannot open log")),
        )
        runner = PipelineRunner(ws, settings, store)
        res = runner.execute_job(ids[0])
        assert res is not None and res.status == "failed"
        rec, _, _, _ = store.get_job(ids[0])
        assert rec is not None and rec["status"] == "failed"
    finally:
        store.close()


def test_asr_worker_retries_failed_chunk_once_then_aborts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from asr import worker as worker_mod
    from asr.chunking import AudioChunkSpec
    from core.errors import AppError

    ws = WorkspacePaths(tmp_path / "asr_retry_ws")
    ws.ensure_runtime_dirs()
    wav0 = tmp_path / "c0.wav"
    wav1 = tmp_path / "c1.wav"
    wav0.write_bytes(b"RIFF0")
    wav1.write_bytes(b"RIFF1")
    chunks = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="sha0"),
        AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav1, pcm_sha256="sha1"),
    ]
    snap = SettingsManager(ws).current()
    mgr = worker_mod.AsrWorkerManager(ws, gpu=translator_mod.GpuCoordinator())
    from types import SimpleNamespace

    monkeypatch.setattr(worker_mod, "require_cuda_gpu", lambda **_kw: None)
    monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(
        worker_mod,
        "ensure_asr_model_pair",
        lambda *_a, **_kw: SimpleNamespace(
            model_path=wav0, mmproj_path=wav1, model_sha256="msha", mmproj_sha256="psha"
        ),
    )
    monkeypatch.setattr(mgr, "_ensure_worker_loaded", lambda *_a, **_kw: object())
    monkeypatch.setattr(mgr, "_schedule_idle_shutdown", lambda *_a, **_kw: None)

    attempts: dict[str, int] = {}

    def _fake_send(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        wp = payload["wav_path"]
        attempts[wp] = attempts.get(wp, 0) + 1
        if wp == str(wav0) and attempts[wp] == 1:
            return {"ok": False, "error": "transient decode err"}
        if wp == str(wav0):
            return {"ok": True, "segments": [{"start": 1.0, "end": 2.0, "text": "テスト", "speaker": "S01"}]}
        return {"ok": False, "error": "persistent decode err"}

    monkeypatch.setattr(mgr, "_send_command", _fake_send)
    with pytest.raises(AppError) as exc_info:
        mgr.transcribe_chunks(chunks, snap)
    assert exc_info.value.code == "ASR_CHUNK_FAILED"
    assert attempts[str(wav0)] == 2
    assert attempts[str(wav1)] == 2


def test_asr_worker_rejects_truncated_empty_chunk_and_skips_degraded_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from asr import worker as worker_mod
    from asr.chunking import AudioChunkSpec
    from core.errors import AppError

    ws = WorkspacePaths(tmp_path / "asr_trunc_ws")
    ws.ensure_runtime_dirs()
    wav_silent = tmp_path / "silent.wav"
    wav_trunc = tmp_path / "trunc.wav"
    wav_partial = tmp_path / "partial.wav"
    for p in (wav_silent, wav_trunc, wav_partial):
        p.write_bytes(b"RIFF")

    snap = SettingsManager(ws).current()
    mgr = worker_mod.AsrWorkerManager(ws, gpu=translator_mod.GpuCoordinator())
    monkeypatch.setattr(worker_mod, "require_cuda_gpu", lambda **_kw: None)
    monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path)
    pair = SimpleNamespace(model_path=wav_silent, mmproj_path=wav_trunc, model_sha256="msha", mmproj_sha256="psha")
    monkeypatch.setattr(worker_mod, "inspect_local_asr_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(worker_mod, "ensure_asr_model_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(mgr, "_ensure_worker_loaded", lambda *_a, **_kw: object())
    monkeypatch.setattr(mgr, "_schedule_idle_shutdown", lambda *_a, **_kw: None)

    calls: dict[str, int] = {}

    def _fake_send(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        wp = payload["wav_path"]
        calls[wp] = calls.get(wp, 0) + 1
        if wp == str(wav_silent):
            return {"ok": True, "segments": [], "truncated_at_cap": False, "loop_detected": False}
        if wp == str(wav_partial):
            return {
                "ok": True,
                "segments": [{"start": 0.5, "end": 1.5, "text": "部分", "speaker": "S01"}],
                "truncated_at_cap": False,
                "loop_detected": True,
            }
        return {"ok": True, "segments": [], "truncated_at_cap": True, "loop_detected": False}

    monkeypatch.setattr(mgr, "_send_command", _fake_send)
    c_silent = AudioChunkSpec(index=0, start_s=0.0, end_s=5.0, duration_s=5.0, wav_path=wav_silent, pcm_sha256="sil")
    c_trunc = AudioChunkSpec(index=1, start_s=5.0, end_s=10.0, duration_s=5.0, wav_path=wav_trunc, pcm_sha256="trn")
    c_partial = AudioChunkSpec(index=0, start_s=0.0, end_s=5.0, duration_s=5.0, wav_path=wav_partial, pcm_sha256="prt")

    with pytest.raises(AppError) as exc_info:
        mgr.transcribe_chunks([c_silent, c_trunc], snap)
    assert exc_info.value.code == "ASR_CHUNK_FAILED"
    assert calls[str(wav_silent)] == 1
    assert calls[str(wav_trunc)] == 1

    # Clean silence stays cached (no second RPC), while the truncated empty chunk is not cached and runs again.
    with pytest.raises(AppError):
        mgr.transcribe_chunks([c_silent, c_trunc], snap)
    assert calls[str(wav_silent)] == 1
    assert calls[str(wav_trunc)] == 2

    # Degraded non-empty output returns segments once without persisting to cache.
    assert len(mgr.transcribe_chunks([c_partial], snap)) == 1
    assert len(mgr.transcribe_chunks([c_partial], snap)) == 1
    assert calls[str(wav_partial)] == 2


def test_asr_worker_bounded_degradation_limits_cuda_fatal_seam_and_retranslate_inheritance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from asr import worker as worker_mod
    from asr.chunking import AudioChunkSpec
    from core.errors import AppError, FatalCudaError, classify_job_error
    from pipeline.publisher import load_verified_bilingual_archive

    ws = WorkspacePaths(tmp_path / "asr_deg_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()
    wav_base = tmp_path / "base.wav"
    wav_base.write_bytes(b"RIFF")
    pair = SimpleNamespace(model_path=wav_base, mmproj_path=wav_base, model_sha256="msha", mmproj_sha256="psha")

    def _make_mgr() -> worker_mod.AsrWorkerManager:
        mgr = worker_mod.AsrWorkerManager(ws, gpu=translator_mod.GpuCoordinator())
        monkeypatch.setattr(worker_mod, "require_cuda_gpu", lambda **_kw: None)
        monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path)
        monkeypatch.setattr(worker_mod, "inspect_local_asr_pair", lambda *_a, **_kw: pair)
        monkeypatch.setattr(worker_mod, "ensure_asr_model_pair", lambda *_a, **_kw: pair)
        monkeypatch.setattr(mgr, "_ensure_worker_loaded", lambda *_a, **_kw: object())
        monkeypatch.setattr(mgr, "_schedule_idle_shutdown", lambda *_a, **_kw: None)
        return mgr

    # 1. Issue #13 scenario: 44s empty looping chunk #1 + 19 normal chunks (total 3011.5s, 1.46% <= 5% and <= 60s).
    # Degrades with clear warning, preserves 19 chunks, skips caching chunk #1, caches remaining 19.
    mgr1 = _make_mgr()
    chunks_20: list[AudioChunkSpec] = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=44.0, duration_s=44.0, wav_path=wav_base, pcm_sha256="ch_bad_0")
    ]
    t_cur = 44.0
    for idx in range(1, 20):
        dur = 156.18 if idx < 19 else 3011.5 - t_cur
        chunks_20.append(
            AudioChunkSpec(
                index=idx,
                start_s=round(t_cur, 2),
                end_s=round(t_cur + dur, 2),
                duration_s=round(dur, 2),
                wav_path=wav_base,
                pcm_sha256=f"ch_ok_{idx}",
            )
        )
        t_cur += dur

    rpc_counts = {"bad": 0, "ok": 0}

    def _send_issue13(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if abs(float(payload["duration_s"]) - 44.0) < 0.2:
            rpc_counts["bad"] += 1
            return {
                "ok": True,
                "segments": [],
                "truncated_at_cap": False,
                "loop_detected": True,
                "degraded_ranges": [{"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}],
                "used_enhanced_retry": True,
            }
        rpc_counts["ok"] += 1
        return {
            "ok": True,
            "segments": [{"start": 1.0, "end": 3.0, "text": "正常台詞。", "speaker": "S01"}],
            "truncated_at_cap": False,
            "loop_detected": False,
            "degraded_ranges": [],
            "used_enhanced_retry": False,
        }

    monkeypatch.setattr(mgr1, "_send_command", _send_issue13)
    warns: list[str] = []
    degraded_out: list[dict[str, Any]] = []
    segs_20 = mgr1.transcribe_chunks(
        chunks_20,
        snap,
        on_warning=warns.append,
        out_degraded_ranges=degraded_out,
    )
    assert len(segs_20) == 19
    assert rpc_counts == {"bad": 1, "ok": 19}
    assert any("00:00:00–00:00:44" in w for w in warns)
    assert degraded_out == [{"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}]

    # Re-running hits cache for all 19 good chunks (0 RPCs) and only retries uncached chunk #1.
    segs_20_again = mgr1.transcribe_chunks(chunks_20, snap)
    assert len(segs_20_again) == 19
    assert rpc_counts == {"bad": 2, "ok": 19}

    # 2. Enhanced-retry clean recovery succeeds without degraded flag, and does NOT write to normal-params cache.
    enh_calls = 0

    def _send_enh(_proc: Any, _payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        nonlocal enh_calls
        enh_calls += 1
        return {
            "ok": True,
            "segments": [{"start": 1.0, "end": 3.0, "text": "強化回復。", "speaker": "S01"}],
            "truncated_at_cap": False,
            "loop_detected": False,
            "degraded_ranges": [],
            "used_enhanced_retry": True,
        }

    monkeypatch.setattr(mgr1, "_send_command", _send_enh)
    c_enh = AudioChunkSpec(index=0, start_s=0.0, end_s=44.0, duration_s=44.0, wav_path=wav_base, pcm_sha256="enh_only")
    enh_deg: list[dict[str, Any]] = []
    assert len(mgr1.transcribe_chunks([c_enh], snap, out_degraded_ranges=enh_deg)) == 1
    assert enh_deg == []
    assert len(mgr1.transcribe_chunks([c_enh], snap)) == 1
    assert enh_calls == 2  # Not cached under normal signature.

    # 3. Normal pure silent video (no loop/cap) succeeds and writes empty cache normally.
    sil_calls = 0

    def _send_silent(_proc: Any, _payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        nonlocal sil_calls
        sil_calls += 1
        return {
            "ok": True,
            "segments": [],
            "truncated_at_cap": False,
            "loop_detected": False,
            "degraded_ranges": [],
            "used_enhanced_retry": False,
        }

    monkeypatch.setattr(mgr1, "_send_command", _send_silent)
    c_sil = AudioChunkSpec(index=0, start_s=0.0, end_s=60.0, duration_s=60.0, wav_path=wav_base, pcm_sha256="pure_sil")
    assert mgr1.transcribe_chunks([c_sil], snap) == []
    assert mgr1.transcribe_chunks([c_sil], snap) == []
    assert sil_calls == 1

    # 4. Empty degraded duration > 5% (10s / 120s = 8.3%) -> raises ASR_CHUNK_FAILED.
    def _send_over_ratio(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if abs(float(payload["duration_s"]) - 10.0) < 0.2:
            return {
                "ok": True,
                "segments": [],
                "loop_detected": True,
                "truncated_at_cap": False,
                "degraded_ranges": [{"start": 0.0, "end": 10.0, "reason": "loop_detected", "empty": True}],
                "used_enhanced_retry": True,
            }
        return {"ok": True, "segments": [{"start": 1.0, "end": 2.0, "text": "台詞", "speaker": "S01"}]}

    monkeypatch.setattr(mgr1, "_send_command", _send_over_ratio)
    with pytest.raises(AppError) as e_ratio:
        mgr1.transcribe_chunks(
            [
                AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav_base, pcm_sha256="r0"),
                AudioChunkSpec(index=1, start_s=10.0, end_s=120.0, duration_s=110.0, wav_path=wav_base, pcm_sha256="r1"),
            ],
            snap,
        )
    assert e_ratio.value.code == "ASR_CHUNK_FAILED"

    # 5. Empty degraded duration > 60s (65s / 3600s = 1.8% <= 5% but > 60s) -> raises ASR_CHUNK_FAILED.
    def _send_over_60(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if abs(float(payload["duration_s"]) - 65.0) < 0.2:
            return {
                "ok": True,
                "segments": [],
                "loop_detected": True,
                "truncated_at_cap": False,
                "degraded_ranges": [{"start": 0.0, "end": 65.0, "reason": "loop_detected", "empty": True}],
                "used_enhanced_retry": True,
            }
        return {"ok": True, "segments": [{"start": 1.0, "end": 2.0, "text": "台詞", "speaker": "S01"}]}

    monkeypatch.setattr(mgr1, "_send_command", _send_over_60)
    with pytest.raises(AppError) as e_cap:
        mgr1.transcribe_chunks(
            [
                AudioChunkSpec(index=0, start_s=0.0, end_s=65.0, duration_s=65.0, wav_path=wav_base, pcm_sha256="c65"),
                AudioChunkSpec(index=1, start_s=65.0, end_s=3600.0, duration_s=3535.0, wav_path=wav_base, pcm_sha256="c3535"),
            ],
            snap,
        )
    assert e_cap.value.code == "ASR_CHUNK_FAILED"

    # 6. Empty degraded range within 5%/60s, but entire video has 0 valid segments -> raises ASR_CHUNK_FAILED.
    def _send_all_empty_with_deg(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if abs(float(payload["duration_s"]) - 10.0) < 0.2:
            return {
                "ok": True,
                "segments": [],
                "loop_detected": True,
                "truncated_at_cap": False,
                "degraded_ranges": [{"start": 0.0, "end": 10.0, "reason": "loop_detected", "empty": True}],
                "used_enhanced_retry": True,
            }
        return {"ok": True, "segments": [], "loop_detected": False, "truncated_at_cap": False}

    monkeypatch.setattr(mgr1, "_send_command", _send_all_empty_with_deg)
    with pytest.raises(AppError) as e_zero:
        mgr1.transcribe_chunks(
            [
                AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav_base, pcm_sha256="z0"),
                AudioChunkSpec(index=1, start_s=10.0, end_s=1000.0, duration_s=990.0, wav_path=wav_base, pcm_sha256="z1"),
            ],
            snap,
        )
    assert e_zero.value.code == "ASR_CHUNK_FAILED"

    # 7. Fatal CUDA error stays FatalCudaError -> CUDA_FATAL (never downgraded to ASR_CHUNK_FAILED or skipped).
    monkeypatch.setattr(
        mgr1,
        "_send_command",
        lambda *_a, **_kw: {"ok": False, "fatal_cuda": True, "error": "CUDA error: illegal memory access"},
    )
    with pytest.raises(FatalCudaError) as e_cuda:
        mgr1.transcribe_chunks(
            [AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav_base, pcm_sha256="cuda0")],
            snap,
        )
    assert classify_job_error(e_cuda.value)[0] == "CUDA_FATAL"

    # 8. Seam repair using enhanced retry applies cleanly without caching, and seam failure never pollutes degraded_ranges.
    wav_s0, wav_s1 = tmp_path / "seam_a.wav", tmp_path / "seam_b.wav"
    wav_s0.write_bytes(b"RIFF0")
    wav_s1.write_bytes(b"RIFF1")
    monkeypatch.setattr(worker_mod, "has_boundary_speech", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        worker_mod,
        "slice_seam_window_wav",
        lambda _l, _r, out, **_kw: (out.write_bytes(b"S"), (2.0, 2.0, "seam_enh_sha"))[1],
    )
    seam_enh_calls = 0

    def _send_seam_enh(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        nonlocal seam_enh_calls
        wp = payload["wav_path"]
        if wp == str(wav_s0):
            return {"ok": True, "segments": [{"start": 8.5, "end": 10.0, "text": "前半", "speaker": "S01"}]}
        if wp == str(wav_s1):
            return {"ok": True, "segments": [{"start": 0.0, "end": 1.5, "text": "后半", "speaker": "S01"}]}
        seam_enh_calls += 1
        return {
            "ok": True,
            "segments": [{"start": 0.8, "end": 3.2, "text": "结合句", "speaker": "S01"}],
            "truncated_at_cap": False,
            "loop_detected": False,
            "degraded_ranges": [],
            "used_enhanced_retry": True,
        }

    monkeypatch.setattr(mgr1, "_send_command", _send_seam_enh)
    seam_chunks = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav_s0, pcm_sha256="se0", cut_kind="valley"),
        AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav_s1, pcm_sha256="se1", cut_kind="end"),
    ]
    seam_deg: list[dict[str, Any]] = []
    assert [s["text"] for s in mgr1.transcribe_chunks(seam_chunks, snap, out_degraded_ranges=seam_deg)] == ["结合句"]
    assert [s["text"] for s in mgr1.transcribe_chunks(seam_chunks, snap, out_degraded_ranges=seam_deg)] == ["结合句"]
    assert seam_enh_calls == 2  # Enhanced-retry seam result was NOT written to normal-signature cache.
    assert seam_deg == []

    # 9. End-to-end PipelineRunner writes asr_degraded_ranges + run.log warning, and retranslate inherits it.
    import wave

    import numpy as np

    import pipeline.runner as runner_mod

    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, SettingsManager(ws), store)
    vid = tmp_path / "sample-deg.mp4"
    vid.write_bytes(b"fake-video")

    def _fake_extract(_video: Path, out_wav: Path, **_kw: Any) -> Path:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(16000 * 3, dtype=np.int16).tobytes())
        return out_wav

    from core.media import MediaProbeInfo

    monkeypatch.setattr(runner_mod, "probe_media_info", lambda *_a, **_kw: MediaProbeInfo(duration_s=3.0))
    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract)

    def _fake_transcribe_with_deg(
        _chunks: Any,
        _snap: Any,
        *,
        on_warning: Any = None,
        out_degraded_ranges: Any = None,
        **_kw: Any,
    ) -> list[dict[str, Any]]:
        if on_warning is not None:
            on_warning("语音识别存在未恢复区间：00:00:00–00:00:44 已跳过。")
        if out_degraded_ranges is not None:
            out_degraded_ranges.append(
                {"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}
            )
        return [{"start": 45.0, "end": 47.0, "speaker": "S01", "text": "おはよう。"}]

    monkeypatch.setattr(runner.asr_worker, "transcribe_chunks", _fake_transcribe_with_deg)
    monkeypatch.setattr(runner.translator, "translate_cues", lambda cues, *_a, **_kw: [f"译:{c['text']}" for c in cues])

    ids_orig, _, _ = store.submit_batch(
        [NewJobRequest(video_path=vid, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
    )
    res_orig = runner.execute_job(ids_orig[0])
    assert res_orig is not None and res_orig.status == "done"
    rec_orig, _, _, _ = store.get_job(ids_orig[0])
    assert rec_orig is not None
    _man1, arch1 = load_verified_bilingual_archive(Path(rec_orig["generation_dir"]))
    assert arch1["metadata"]["asr_degraded_ranges"] == [
        {"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}
    ]
    run_log_txt = (ws.job_logs_dir / ids_orig[0] / "sample-deg.run.log").read_text(encoding="utf-8")
    assert "00:00:00–00:00:44" in run_log_txt

    # Retranslate inherits `asr_degraded_ranges` into the new generation archive.
    ids_rt, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=vid,
                output_dir="",
                mode="bilingual",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="retranslate",
                source_generation_dir=str(rec_orig["generation_dir"]),
            )
        ]
    )
    res_rt = runner.execute_job(ids_rt[0])
    assert res_rt is not None and res_rt.status == "done"
    rec_rt, _, _, _ = store.get_job(ids_rt[0])
    assert rec_rt is not None
    _man2, arch2 = load_verified_bilingual_archive(Path(rec_rt["generation_dir"]))
    assert arch2["metadata"]["asr_degraded_ranges"] == [
        {"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}
    ]

    # 10. Degraded job whose remaining cues filter/export down to 0 aborts BEFORE overwriting existing SRT.
    vid_zero = tmp_path / "sample-deg-zero.mp4"
    vid_zero.write_bytes(b"fake-video-zero")
    existing_zero_srt = tmp_path / "sample-deg-zero.ja.srt"
    existing_zero_srt.write_text("1\n00:00:00,000 --> 00:00:02,000\n既存の手動字幕\n", encoding="utf-8")

    def _fake_transcribe_only_vocalisations(
        _chunks: Any,
        _snap: Any,
        *,
        out_degraded_ranges: Any = None,
        **_kw: Any,
    ) -> list[dict[str, Any]]:
        if out_degraded_ranges is not None:
            out_degraded_ranges.append(
                {"start": 0.0, "end": 4.0, "reason": "loop_detected", "empty": True}
            )
        return [
            {"start": 10.0, "end": 11.0, "speaker": "S01", "text": "あっ"},
            {"start": 11.2, "end": 12.2, "speaker": "S01", "text": "あっ"},
            {"start": 12.4, "end": 13.4, "speaker": "S01", "text": "んっ"},
            {"start": 13.6, "end": 14.6, "speaker": "S01", "text": "ふっ"},
        ]

    runner.settings.save({"SUBTITLE_FILTER_VOCALISATIONS": "1"})
    monkeypatch.setattr(runner.asr_worker, "transcribe_chunks", _fake_transcribe_only_vocalisations)
    ids_zero, _, _ = store.submit_batch(
        [NewJobRequest(video_path=vid_zero, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    res_zero = runner.execute_job(ids_zero[0])
    assert res_zero is not None and res_zero.status == "failed" and res_zero.error_code == "ASR_CHUNK_FAILED"
    assert existing_zero_srt.read_text(encoding="utf-8") == "1\n00:00:00,000 --> 00:00:02,000\n既存の手動字幕\n"
    store.close()


def test_cli_run_holds_workspace_instance_lock_during_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from core.paths import WorkspaceInstanceLock

    ws = WorkspacePaths(tmp_path / "cli_lock_ws")
    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"v")
    observed_peers: list[int] = []

    def _fake_execute(self: PipelineRunner, jid: str, **_kw: Any) -> Any:
        observed_peers.append(WorkspaceInstanceLock(ws).active_peer_count())
        return SimpleNamespace(job_id=jid, status="done")

    monkeypatch.setattr(PipelineRunner, "execute_job", _fake_execute)
    rc = run_cli(["run", str(video), "--json"], paths=ws)
    assert rc == 0
    assert observed_peers == [1]
    assert WorkspaceInstanceLock(ws).active_peer_count() == 0

    # When failed_job_ids cannot be read (e.g., locked DB), CLI releases its slot without sweeping tmp/jobs/.
    retained = ws.jobs_tmp_dir / "failed-job" / "audio" / "keep.wav"
    retained.parent.mkdir(parents=True, exist_ok=True)
    retained.write_bytes(b"keep")
    monkeypatch.setattr(JobStore, "failed_job_ids", lambda self: (_ for _ in ()).throw(OSError("db locked")))
    assert run_cli(["run", str(video), "--json"], paths=ws) == 0
    assert retained.is_file()
    assert WorkspaceInstanceLock(ws).active_peer_count() == 0


def test_asr_worker_skips_truncated_seam_repair_without_caching(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from asr import worker as worker_mod
    from asr.chunking import AudioChunkSpec

    ws = WorkspacePaths(tmp_path / "asr_seam_ws")
    ws.ensure_runtime_dirs()
    wav0, wav1 = tmp_path / "s0.wav", tmp_path / "s1.wav"
    wav0.write_bytes(b"RIFF0")
    wav1.write_bytes(b"RIFF1")
    pair = SimpleNamespace(model_path=wav0, mmproj_path=wav1, model_sha256="msha", mmproj_sha256="psha")
    mgr = worker_mod.AsrWorkerManager(ws, gpu=translator_mod.GpuCoordinator())
    monkeypatch.setattr(worker_mod, "require_cuda_gpu", lambda **_kw: None)
    monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(worker_mod, "inspect_local_asr_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(worker_mod, "ensure_asr_model_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(worker_mod, "has_boundary_speech", lambda *_a, **_kw: True)
    monkeypatch.setattr(worker_mod, "slice_seam_window_wav", lambda _l, _r, out, **_kw: (out.write_bytes(b"S"), (2.0, 2.0, "seamsha"))[1])
    monkeypatch.setattr(mgr, "_ensure_worker_loaded", lambda *_a, **_kw: object())
    monkeypatch.setattr(mgr, "_schedule_idle_shutdown", lambda *_a, **_kw: None)

    seam_calls = 0

    def _fake_send(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        nonlocal seam_calls
        wp = payload["wav_path"]
        if wp == str(wav0):
            return {"ok": True, "segments": [{"start": 8.5, "end": 10.0, "text": "前半", "speaker": "S01"}]}
        if wp == str(wav1):
            return {"ok": True, "segments": [{"start": 0.0, "end": 1.5, "text": "后半", "speaker": "S01"}]}
        seam_calls += 1
        return {
            "ok": True,
            "segments": [{"start": 0.5, "end": 3.5, "text": "截断错句", "speaker": "S01"}],
            "truncated_at_cap": True,
            "loop_detected": False,
        }

    monkeypatch.setattr(mgr, "_send_command", _fake_send)
    chunks = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="c0", cut_kind="valley"),
        AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav1, pcm_sha256="c1", cut_kind="end"),
    ]
    snap = SettingsManager(ws).current()
    texts1 = [seg["text"] for seg in mgr.transcribe_chunks(chunks, snap)]
    texts2 = [seg["text"] for seg in mgr.transcribe_chunks(chunks, snap)]
    assert texts1 == ["前半", "后半"]
    assert texts2 == ["前半", "后半"]
    assert seam_calls == 2


def test_reexport_retranslate_srt_import_and_cli_on_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.errors import AppError
    from pipeline.publisher import publish_job_outputs, reexport_from_generation

    ws = WorkspacePaths(tmp_path / "reuse_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, settings, store)

    # 1. Publish a `ja_only` generation and verify re-export rules + retranslate skipping ASR.
    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"fake-mp4")
    ja_pub = publish_job_outputs(
        ws,
        job_id="orig-ja",
        run_id="r1",
        video_path=video,
        target_srt_path=tmp_path / "sample-a.ja.srt",
        mode="ja_only",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.5, "speaker": "S01", "text": "おはよう。"}],
        translations=None,
        run_log_path=None,
    )
    with pytest.raises(AppError) as ei:
        reexport_from_generation(ja_pub.generation_dir, mode="zh", target_srt_path=tmp_path / "sample-a.srt")
    assert ei.value.code == "NO_TRANSLATION_IN_ARCHIVE"

    # Retranslate skips ASR completely (assert ASR fails if touched!) and produces a new generation.
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ASR must not run for retranslate/srt")),
    )
    monkeypatch.setattr(runner.translator, "translate_cues", lambda cues, *_a, **_kw: [f"译:{c['text']}" for c in cues])

    ids_rt, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=video,
                output_dir="",
                mode="bilingual",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="retranslate",
                source_generation_dir=str(ja_pub.generation_dir),
            )
        ]
    )
    res_rt = runner.execute_job(ids_rt[0])
    assert res_rt is not None and res_rt.status == "done" and res_rt.cue_count == 1
    out_bi = (tmp_path / "sample-a.srt").read_text(encoding="utf-8")
    assert "おはよう\n译:おはよう" in out_bi
    # Original ja_only generation remains untouched on disk.
    assert (ja_pub.generation_dir / "manifest.json").is_file()

    # Re-export from the new bilingual generation to zh-only in another folder without GPU.
    rec_rt, _, _, _ = store.get_job(ids_rt[0])
    assert rec_rt is not None and rec_rt["archive_available"] is True and rec_rt["archive_has_translation"] is True
    alt_zh = tmp_path / "other" / "sample-a.srt"
    exported_p, cnt = reexport_from_generation(Path(rec_rt["generation_dir"]), mode="zh", target_srt_path=alt_zh)
    assert exported_p == alt_zh.resolve() and cnt == 1
    alt_txt = alt_zh.read_text(encoding="utf-8")
    assert "译:おはよう" in alt_txt and "おはよう\n译:" not in alt_txt

    # 2. Import standalone Japanese SRT -> skips ASR, writes safe `sample-c.zh.srt` without overwriting source.
    src_srt = tmp_path / "sample-c.srt"
    src_srt_raw = "1\n00:00:01,000 --> 00:00:03,000\nただいま。\n"
    src_srt.write_text(src_srt_raw, encoding="utf-8")
    ids_srt, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=src_srt,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
            )
        ]
    )
    res_srt = runner.execute_job(ids_srt[0])
    assert res_srt is not None and res_srt.status == "done" and res_srt.cue_count == 1
    assert Path(res_srt.srt_path).name == "sample-c.zh.srt"
    assert src_srt.read_text(encoding="utf-8") == src_srt_raw
    assert "译:ただいま" in Path(res_srt.srt_path).read_text(encoding="utf-8")
    store.close()

    # 3. CLI `run --on-exists skip` and `--on-exists rename` with SRT input.
    cli_ws = WorkspacePaths(tmp_path / "cli_on_exists_ws")
    monkeypatch.setattr(
        PipelineRunner,
        "execute_job",
        lambda self, jid, **_kw: self.store.finish_run(
            jid,
            self.store.get_job(jid)[0]["run_id"],
            status="done",
            subtitle_cue_count=1,
        )
        and None,
    )
    # `sample-c.zh.srt` already exists -> `--on-exists skip` skips cleanly.
    assert run_cli(["run", str(src_srt), "--mode", "zh", "--on-exists", "skip"], paths=cli_ws) == 0
    # `--on-exists rename` submits with numbered output `sample-c.zh.1.srt`.
    assert run_cli(["run", str(src_srt), "--mode", "zh", "--on-exists", "rename"], paths=cli_ws) == 0
    st_cli = JobStore(cli_ws.web_db_path)
    try:
        jobs_cli, _, _ = st_cli.list_jobs()
        assert len(jobs_cli) == 1
        assert Path(jobs_cli[0]["output_path"]).name == "sample-c.zh.1.srt"
        assert jobs_cli[0]["job_kind"] == "srt"
    finally:
        st_cli.close()


def test_publish_policy_protects_mid_queue_files_and_multitrack_a0_wav(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pipeline.runner as runner_mod
    from core.media import AudioStreamInfo, MediaProbeInfo

    ws = WorkspacePaths(tmp_path / "policy_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, settings, store)

    # 1. Mid-queue file creation with `on_exists=skip` preserves disk file + archive and marks export_failed.
    src_a = tmp_path / "sample-a.srt"
    src_a.write_text("1\n00:00:00,500 --> 00:00:02,000\nおはよう。\n", encoding="utf-8")
    monkeypatch.setattr(runner.translator, "translate_cues", lambda cues, *_a, **_kw: [f"译:{c['text']}" for c in cues])

    ids_skip, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=src_a,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                on_exists="skip",
            )
        ]
    )
    # User creates `sample-a.zh.srt` AFTER submission while job is still queued.
    user_mid = tmp_path / "sample-a.zh.srt"
    user_mid.write_text("用户手工修改版\n", encoding="utf-8")
    res_skip = runner.execute_job(ids_skip[0])
    assert res_skip is not None and res_skip.status == "export_failed"
    assert user_mid.read_text(encoding="utf-8") == "用户手工修改版\n"
    rec_skip, _, _, _ = store.get_job(ids_skip[0])
    assert rec_skip is not None and Path(rec_skip["generation_dir"]).is_dir()

    # 2. Mid-queue file creation with `on_exists=rename` bumps `.1.srt` -> `.2.srt` and updates DB output_path.
    ids_ren, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=src_a,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                explicit_output_srt=str(tmp_path / "sample-a.zh.1.srt"),
                on_exists="rename",
            )
        ]
    )
    user_mid_1 = tmp_path / "sample-a.zh.1.srt"
    user_mid_1.write_text("排队期间新增1\n", encoding="utf-8")
    res_ren = runner.execute_job(ids_ren[0])
    assert res_ren is not None and res_ren.status == "done"
    assert user_mid_1.read_text(encoding="utf-8") == "排队期间新增1\n"
    assert Path(res_ren.srt_path).name == "sample-a.zh.2.srt"
    assert (tmp_path / "sample-a.zh.2.srt").is_file()
    rec_ren, _, _, _ = store.get_job(ids_ren[0])
    assert rec_ren is not None and Path(rec_ren["output_path"]).name == "sample-a.zh.2.srt"

    # 3. Multi-track video selecting ordinal 0 uses `.a0.wav`, never reusing legacy `{media_fp}.wav`.
    video = tmp_path / "sample-multi.mkv"
    video.write_bytes(b"fake-multitrack")
    extracted_wavs: list[Path] = []

    s0 = AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", is_default=False)
    s1 = AudioStreamInfo(stream_index=2, audio_ordinal=1, language="eng", is_default=True)
    monkeypatch.setattr(runner_mod, "probe_media_info", lambda *_a, **_kw: MediaProbeInfo(3.0, (s0, s1), s0))

    def _fake_extract_multi(_v: Path, out_wav: Path, **kw: Any) -> Path:
        extracted_wavs.append(out_wav)
        assert kw.get("audio_stream_ordinal") == 0
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(16000 * 3, dtype=np.int16).tobytes())
        return out_wav

    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract_multi)
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: [{"start": 0.2, "end": 2.0, "speaker": "S01", "text": "テスト"}],
    )
    ids_m, _, _ = store.submit_batch(
        [NewJobRequest(video_path=video, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    # Pre-seed legacy un-indexed WAV in job audio dir to prove it is NOT reused for multitrack ordinal 0.
    legacy_wav = ws.jobs_tmp_dir / ids_m[0] / "audio" / f"{runner_mod.compute_media_fingerprint(video)}.wav"
    legacy_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(legacy_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.ones(16000 * 3, dtype=np.int16).tobytes())
    res_m = runner.execute_job(ids_m[0])
    assert res_m is not None and res_m.status == "done"
    assert len(extracted_wavs) == 1 and extracted_wavs[0].name.endswith(".a0.wav")
    store.close()

    # 4. CLI batch input protection: `sample-x.ja.srt` + `sample-x.srt` never overwrites `sample-x.srt`.
    cli_ws = WorkspacePaths(tmp_path / "cli_protect_ws")
    ja_in = tmp_path / "sample-x.ja.srt"
    plain_in = tmp_path / "sample-x.srt"
    ja_in.write_text("1\n00:00:00,500 --> 00:00:02,000\n一番。\n", encoding="utf-8")
    plain_in.write_text("1\n00:00:00,500 --> 00:00:02,000\n二番。\n", encoding="utf-8")
    # Under overwrite, batch output collision (both resolve to sample-x.zh.srt) aborts cleanly without touching sample-x.srt.
    assert run_cli(["run", str(ja_in), str(plain_in), "--mode", "zh", "--on-exists", "overwrite"], paths=cli_ws) == 2
    assert plain_in.read_text(encoding="utf-8").endswith("二番。\n")


def test_audit_round2_reserved_rename_retry_conflict_concurrent_reexport_and_sticky_export_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import concurrent.futures

    from core.errors import OutputConflictError
    from pipeline.publisher import publish_job_outputs, reexport_from_generation

    ws = WorkspacePaths(tmp_path / "audit2_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, settings, store)

    # P0-1: Mid-queue rename skips another active job's reserved output path (`sample-r.zh.1.srt` -> `.2.srt`).
    srt_a = tmp_path / "sample-r.srt"
    srt_a.write_text("1\n00:00:00,500 --> 00:00:02,000\n原文A\n", encoding="utf-8")
    srt_b = tmp_path / "sample-r2.srt"
    srt_b.write_text("1\n00:00:00,500 --> 00:00:02,000\n原文B\n", encoding="utf-8")
    monkeypatch.setattr(runner.translator, "translate_cues", lambda cues, *_a, **_kw: [f"译:{c['text']}" for c in cues])

    ids_ab, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=srt_a,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                on_exists="rename",
            ),
            NewJobRequest(
                video_path=srt_b,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                explicit_output_srt=str(tmp_path / "sample-r.zh.1.srt"),
                on_exists="overwrite",
            ),
        ]
    )
    # User creates `sample-r.zh.srt` mid-queue before task A runs.
    (tmp_path / "sample-r.zh.srt").write_text("用户新增\n", encoding="utf-8")
    res_a = runner.execute_job(ids_ab[0])
    assert res_a is not None and res_a.status == "done"
    assert Path(res_a.srt_path).name == "sample-r.zh.2.srt"
    res_b = runner.execute_job(ids_ab[1])
    assert res_b is not None and res_b.status == "done"
    assert Path(res_b.srt_path).name == "sample-r.zh.1.srt"
    assert "译:原文A" in (tmp_path / "sample-r.zh.2.srt").read_text(encoding="utf-8")
    assert "译:原文B" in (tmp_path / "sample-r.zh.1.srt").read_text(encoding="utf-8")

    # P0-2: prepare_retry validates the newly computed output path after target_lang changes.
    srt_lang = tmp_path / "sample-lang.srt"
    srt_lang.write_text("1\n00:00:00,500 --> 00:00:02,000\nテスト\n", encoding="utf-8")
    ids_l1, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=srt_lang,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
            )
        ]
    )
    started_l1 = store.start_run(ids_l1[0])
    assert started_l1 is not None
    store.finish_run(ids_l1[0], str(started_l1["run_id"]), status="failed", error_code="ERR", error_message="fail")
    # Active job B reserves `sample-lang.en.srt`.
    store.submit_batch(
        [
            NewJobRequest(
                video_path=srt_b,
                output_dir="",
                mode="zh",
                target_lang="English",
                backend="llamacpp",
                job_kind="srt",
                explicit_output_srt=str(tmp_path / "sample-lang.en.srt"),
            )
        ]
    )
    with pytest.raises(OutputConflictError):
        store.prepare_retry(ids_l1[0], backend="llamacpp", target_lang="English", max_workers=2)

    # P1-1: Repeated export recovery failures keep `export_failed`, archive protection, and zero duplicate translation.
    translate_calls = 0

    def _counting_translate(cues: list[dict[str, Any]], *_a: Any, **_kw: Any) -> list[str]:
        nonlocal translate_calls
        translate_calls += 1
        return [f"译:{c['text']}" for c in cues]

    monkeypatch.setattr(runner.translator, "translate_cues", _counting_translate)
    srt_stick = tmp_path / "sample-stick.srt"
    srt_stick.write_text("1\n00:00:00,500 --> 00:00:02,000\nこんにちは\n", encoding="utf-8")
    ids_st, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=srt_stick,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                on_exists="skip",
            )
        ]
    )
    blocker = tmp_path / "sample-stick.zh.srt"
    blocker.write_text("阻塞文件\n", encoding="utf-8")
    r1 = runner.execute_job(ids_st[0])
    assert r1 is not None and r1.status == "export_failed" and translate_calls == 1
    assert ids_st[0] in store.protected_output_dir_names(ws.outputs_dir)

    # Retry #1 while blocker still exists -> stays `export_failed`, preserves archive, does NOT re-translate.
    store.prepare_retry(ids_st[0], backend="llamacpp", target_lang="简体中文", max_workers=2)
    r2 = runner.execute_job(ids_st[0])
    assert r2 is not None and r2.status == "export_failed" and translate_calls == 1
    assert ids_st[0] in store.protected_output_dir_names(ws.outputs_dir)

    # Remove blocker and retry #2 -> recovers cleanly from archive, still 1 total translation call!
    blocker.unlink()
    store.prepare_retry(ids_st[0], backend="llamacpp", target_lang="简体中文", max_workers=2)
    r3 = runner.execute_job(ids_st[0])
    assert r3 is not None and r3.status == "done" and translate_calls == 1
    assert "译:こんにちは" in blocker.read_text(encoding="utf-8")

    # P0-3: Concurrent re-exports to the same target filename use unique temp files and never cross-write.
    pub1 = publish_job_outputs(
        ws,
        job_id="conc-a",
        run_id="r1",
        video_path=tmp_path / "shared.mp4",
        target_srt_path=tmp_path / "unused-a.srt",
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "A"}],
        translations=["字幕内容ALPHA"],
        run_log_path=None,
    )
    pub2 = publish_job_outputs(
        ws,
        job_id="conc-b",
        run_id="r2",
        video_path=tmp_path / "shared.mp4",
        target_srt_path=tmp_path / "unused-b.srt",
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "B"}],
        translations=["字幕内容BETA"],
        run_log_path=None,
    )
    conc_dir = tmp_path / "conc_out"
    conc_dir.mkdir()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(reexport_from_generation, pub1.generation_dir, mode="zh", target_srt_path=conc_dir / "shared.srt", on_exists="rename")
        f2 = pool.submit(reexport_from_generation, pub2.generation_dir, mode="zh", target_srt_path=conc_dir / "shared.srt", on_exists="rename")
        p_out1, _ = f1.result()
        p_out2, _ = f2.result()
    assert p_out1 != p_out2
    contents = {p_out1.read_text(encoding="utf-8").strip().splitlines()[-1], p_out2.read_text(encoding="utf-8").strip().splitlines()[-1]}
    assert contents == {"字幕内容ALPHA", "字幕内容BETA"}
    store.close()


def test_vulkan_vram_planner_server_flags_and_cli_doctor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import os
    import types

    import cli as cli_mod
    from core import gpu as gpu_mod
    from core import hub as hub_mod
    from core.errors import FatalCudaError
    from core.gpu import GpuCoordinator, GpuDeviceInfo
    import llm.local_server as ls_mod
    import llm.vram as vram_mod

    ws = WorkspacePaths(tmp_path / "vk_llm_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    snap = settings.current()

    # 1. VRAM planner on 8 GB and 16 GB AMD Vulkan GPUs does not double-tax WDDM Budget.
    amd_8g = GpuDeviceInfo(
        index=0,
        name="AMD Radeon RX 7600",
        total_mb=7949,
        free_mb=6200,
        used_mb=1749,
        backend="vulkan",
        vendor="amd",
    )
    monkeypatch.setattr(gpu_mod, "probe_nvidia_gpus", lambda: [])
    monkeypatch.setattr(vram_mod, "probe_nvidia_gpus", lambda: [])
    monkeypatch.setattr(vram_mod, "probe_amd_gpus", lambda: [amd_8g])
    plan_vk8 = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_vk8.ctx_per_slot == 2048 and 2 <= plan_vk8.parallel <= 5

    amd_16g = GpuDeviceInfo(
        index=0,
        name="AMD Radeon RX 7800 XT",
        total_mb=16368,
        free_mb=14500,
        used_mb=1868,
        backend="vulkan",
        vendor="amd",
    )
    monkeypatch.setattr(vram_mod, "probe_amd_gpus", lambda: [amd_16g])
    plan_vk16 = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_vk16.parallel == 8 and plan_vk16.ctx_per_slot == 2048
    plan_vk16_manual = plan_llama_vram(tmp_path / "missing.gguf", snap.with_overrides(LOCAL_TRANSLATION_PARALLEL=16))
    assert plan_vk16_manual.parallel == 16 and plan_vk16_manual.ctx_per_slot == 2048
    assert snap.with_overrides(LOCAL_TRANSLATION_PARALLEL=17).get("LOCAL_TRANSLATION_PARALLEL") == 16

    amd_tight = GpuDeviceInfo(
        index=0,
        name="AMD Radeon RX 7600",
        total_mb=8192,
        free_mb=4600,
        used_mb=3592,
        backend="vulkan",
        vendor="amd",
    )
    monkeypatch.setattr(vram_mod, "probe_amd_gpus", lambda: [amd_tight])
    with pytest.raises(FatalCudaError, match="可用显存不足"):
        plan_llama_vram(tmp_path / "missing.gguf", snap)

    # Explicit `device=` bypasses redundant DXGI/nvidia-smi probing and uses the passed GPU directly.
    monkeypatch.setattr(vram_mod, "probe_nvidia_gpus", lambda: [])
    monkeypatch.setattr(vram_mod, "probe_amd_gpus", lambda: [])
    plan_direct = plan_llama_vram(tmp_path / "missing.gguf", snap, device=amd_16g)
    assert plan_direct.parallel == 8 and plan_direct.ctx_per_slot == 2048

    # 2. LlamaServerManager uses live discrete GPU probing (ignoring stale meta indices):
    #    - 1 eligible AMD dGPU (even when another non-AMD dGPU like Intel Arc occupies Vulkan0)
    #      -> ALWAYS passes `-fa on -sm none -dev Vulkan1` AND passes that live device to `plan_llama_vram`
    #    - >1 discrete GPUs -> `-fa on -sm none -dev <live_primary>`
    #    - 0 discrete GPUs (iGPU-only) -> raises FatalCudaError
    rt_dir = ws.runtime_llama_dir
    rt_dir.mkdir(parents=True, exist_ok=True)
    server_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    srv_exe = rt_dir / server_name
    srv_exe.write_bytes(b"srv")
    for dll in ("ggml.dll", "ggml-base.dll", "ggml-vulkan.dll", "llama.dll"):
        (rt_dir / dll).write_bytes(b"vk")
    (rt_dir / "install-meta.json").write_text(
        json.dumps(
            {
                "version": hub_mod.PINNED_LLAMACPP_VERSION,
                "tag": hub_mod.PINNED_LLAMACPP_ABI_TAG,
                "backend": "vulkan",
                "devices": [
                    "Vulkan1: AMD Radeon RX 7800 XT (16368 MiB, 14500 MiB free)",
                ],
            }
        ),
        encoding="utf-8",
    )
    fake_gguf = ws.models_dir / "fake-hymt3.gguf"
    fake_gguf.write_bytes(b"GGUF")

    # Keep DXGI probe empty during server launch to prove VRAM planning consumes the live selected ggml device.
    monkeypatch.setattr(vram_mod, "probe_amd_gpus", lambda: [])
    monkeypatch.setattr(ls_mod, "ensure_llama_runtime", lambda *_a, **_kw: rt_dir)
    monkeypatch.setattr(ls_mod, "resolve_gguf_files", lambda *_a, **_kw: [fake_gguf])

    captured_cmds: list[list[str]] = []

    class _FakeProc:
        pid = 42424

        def poll(self) -> int | None:
            return None

        def kill(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def _fake_popen(cmd: list[str], **_kw: Any) -> _FakeProc:
        captured_cmds.append(list(cmd))
        return _FakeProc()

    class _FakeHttpClient:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> "_FakeHttpClient":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def get(self, _url: str) -> Any:
            return types.SimpleNamespace(status_code=200)

    monkeypatch.setattr(ls_mod.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(ls_mod.httpx, "Client", _FakeHttpClient)
    monkeypatch.setattr(ls_mod, "terminate_process_tree", lambda *_a, **_kw: True)

    single_dgpu = [
        {
            "name": "Vulkan1",
            "description": "AMD Radeon RX 7800 XT",
            "type": 1,
            "backend": "vulkan",
            "total_mb": 16368,
            "free_mb": 14500,
        }
    ]
    monkeypatch.setattr(ls_mod, "probe_ggml_discrete_gpus", lambda *_a, **_kw: (single_dgpu, "Vulkan1"))

    mgr = ls_mod.LlamaServerManager(ws, GpuCoordinator())
    server_status_logs: list[str] = []
    try:
        ep = mgr.ensure_running(snap, on_status=server_status_logs.append)
        assert ep.plan.parallel == 8
        assert captured_cmds
        cmd_single = captured_cmds[-1]
        assert "-fa" in cmd_single and cmd_single[cmd_single.index("-fa") + 1] == "on"
        assert "-sm" in cmd_single and cmd_single[cmd_single.index("-sm") + 1] == "none"
        assert "-dev" in cmd_single and cmd_single[cmd_single.index("-dev") + 1] == "Vulkan1"
        assert "正在加载本地翻译模型，请稍候..." in server_status_logs
        assert any(line.startswith("本地翻译服务已就绪") for line in server_status_logs)
    finally:
        mgr.shutdown()

    multi_dgpu = [
        {"name": "Vulkan2", "description": "AMD Radeon RX 7900 XTX", "type": 1, "total_mb": 24560, "free_mb": 22000},
        {"name": "Vulkan1", "description": "AMD Radeon RX 6600", "type": 1, "total_mb": 8176, "free_mb": 7200},
    ]
    monkeypatch.setattr(ls_mod, "probe_ggml_discrete_gpus", lambda *_a, **_kw: (multi_dgpu, "Vulkan2"))
    try:
        mgr.ensure_running(snap)
        cmd_multi = captured_cmds[-1]
        assert "-fa" in cmd_multi and cmd_multi[cmd_multi.index("-fa") + 1] == "on"
        assert "-sm" in cmd_multi and cmd_multi[cmd_multi.index("-sm") + 1] == "none"
        assert "-dev" in cmd_multi and cmd_multi[cmd_multi.index("-dev") + 1] == "Vulkan2"
    finally:
        mgr.shutdown()

    monkeypatch.setattr(ls_mod, "probe_ggml_discrete_gpus", lambda *_a, **_kw: ([], ""))
    with pytest.raises(FatalCudaError, match="独立显卡"):
        mgr.ensure_running(snap)

    # Missing ggml shared libraries in a Vulkan runtime must fail loudly rather than skipping GPU verification.
    (rt_dir / "ggml.dll").unlink()
    try:
        with pytest.raises(FatalCudaError, match="共享库"):
            mgr.ensure_running(snap)
    finally:
        (rt_dir / "ggml.dll").write_bytes(b"vk")

    # 3. CLI `doctor` (text + --json) surfaces AMD Vulkan backend and runtime cleanly.
    monkeypatch.setattr(cli_mod, "find_media_tool", lambda name, _p=None: Path(f"C:/bin/{name}.exe"))
    monkeypatch.setattr(hub_mod, "probe_gpus", lambda _s=None: [amd_8g])
    rc_json = run_cli(["doctor", "--json"], paths=ws)
    assert rc_json == 0
    doc_json = json.loads(capsys.readouterr().out)
    assert doc_json["ok"] is True
    assert doc_json["cuda"]["backend"] == "vulkan"
    assert doc_json["cuda"]["devices"][0]["vendor"] == "amd"

    rc_txt = run_cli(["doctor"], paths=ws)
    assert rc_txt == 0
    doc_txt = capsys.readouterr().out
    assert "AMD GPU (Vulkan)" in doc_txt
    assert "Vulkan 推理运行库" in doc_txt


def test_nas_safe_non_dot_temp_files_hidden_attr_clear_and_reexport_strip_punctuation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ctypes
    import os

    from core import paths as paths_mod
    from pipeline import publisher as pub_mod

    ws = WorkspacePaths(tmp_path / "nas_strip_ws")
    ws.ensure_runtime_dirs()

    # 1. Verify neither `write_bytes_atomic` nor `write_srt_with_policy` creates dot-prefixed temp files
    #    (which Linux/Samba NAS shares mark as Hidden and preserve across renames).
    seen_tmp_names: list[str] = []
    orig_replace = pub_mod.replace_atomically
    orig_paths_replace = paths_mod.replace_atomically

    def _track_replace(src: Path, dst: Path) -> None:
        seen_tmp_names.append(src.name)
        orig_replace(src, dst)

    def _track_paths_replace(src: Path, dst: Path) -> None:
        seen_tmp_names.append(src.name)
        orig_paths_replace(src, dst)

    monkeypatch.setattr(pub_mod, "replace_atomically", _track_replace)
    monkeypatch.setattr(paths_mod, "replace_atomically", _track_paths_replace)

    out_srt = tmp_path / "sample-nas.srt"
    if os.name == "nt":
        # Simulate an existing Hidden `.srt` left over from an older NAS export.
        out_srt.write_text("old", encoding="utf-8")
        ctypes.windll.kernel32.SetFileAttributesW(str(out_srt), 0x2)
        assert (int(ctypes.windll.kernel32.GetFileAttributesW(str(out_srt))) & 0x2) != 0

    pub_mod.write_srt_with_policy(b"1\n00:00:00,500 --> 00:00:02,000\nhello\n", out_srt, run_id="r1")
    assert seen_tmp_names and all(not name.startswith(".") for name in seen_tmp_names)
    if os.name == "nt":
        attrs = int(ctypes.windll.kernel32.GetFileAttributesW(str(out_srt)))
        assert attrs != 0xFFFFFFFF and (attrs & 0x2) == 0

    # 2. Publishing with strip_punctuation=False preserves raw archive, and reexport_from_generation
    #    respects strip_punctuation=True dynamically without re-running ASR/translation.
    video = tmp_path / "sample-punct.mp4"
    video.write_bytes(b"v")
    pub = pub_mod.publish_job_outputs(
        ws,
        job_id="punct-job",
        run_id="r1",
        video_path=video,
        target_srt_path=tmp_path / "sample-punct.srt",
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "本当に？"}],
        translations=["——真的吗？！---"],
        run_log_path=None,
        strip_punctuation=False,
    )
    assert "---" in pub.exported_srt_path.read_text(encoding="utf-8")
    reexp_path, cnt = pub_mod.reexport_from_generation(
        pub.generation_dir,
        mode="zh",
        target_srt_path=tmp_path / "sample-punct-clean.srt",
        strip_punctuation=True,
    )
    assert cnt == 1
    clean_txt = reexp_path.read_text(encoding="utf-8")
    assert "真的吗" in clean_txt and "---" not in clean_txt and "？" not in clean_txt and "！" not in clean_txt


def test_multilingual_source_lang_prompt_audio_cache_and_formatting(tmp_path: Path) -> None:
    from asr.cache import compute_asr_signature
    from asr.moss_spec import DEFAULT_MOSS_PROMPT, build_moss_prompt
    from core.media import AudioStreamInfo, select_preferred_audio_stream
    from llm.cache import build_film_cache_key
    from llm.prompt import build_system_prompt, resolve_glossary_entries
    from subtitles.ja_style import format_ja_cue

    ws = WorkspacePaths(tmp_path / "multilang_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    snap_default = settings.current()
    snap_en = snap_default.with_overrides(ASR_SOURCE_LANG="en")
    snap_auto = snap_default.with_overrides(ASR_SOURCE_LANG="auto")

    # 1. Default (`ASR_SOURCE_LANG=""`) stays byte-for-byte identical to existing Japanese prompts and caches.
    assert build_moss_prompt() == DEFAULT_MOSS_PROMPT
    assert build_moss_prompt(source_lang="auto") == DEFAULT_MOSS_PROMPT
    en_prompt = build_moss_prompt(source_lang="en")
    assert "英语" in en_prompt and "保留原语言转写" in en_prompt
    assert build_moss_prompt(prompt_override="Custom prompt", source_lang="en") == "Custom prompt"

    sig_default = compute_asr_signature(snap_default, model_sha256="aa", mmproj_sha256="bb")
    sig_en = compute_asr_signature(snap_en, model_sha256="aa", mmproj_sha256="bb")
    sig_auto = compute_asr_signature(snap_auto, model_sha256="aa", mmproj_sha256="bb")
    assert sig_default != sig_en and sig_default != sig_auto

    # 2. Multi-track audio selection respects `preferred_lang`.
    streams = (
        AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", title="Japanese", is_default=False),
        AudioStreamInfo(stream_index=2, audio_ordinal=1, language="eng", title="English", is_default=True),
        AudioStreamInfo(stream_index=3, audio_ordinal=2, language="rus", title="Russian", is_default=False),
    )
    assert select_preferred_audio_stream(streams, preferred_lang="").audio_ordinal == 0  # type: ignore[union-attr]
    assert select_preferred_audio_stream(streams, preferred_lang="en").audio_ordinal == 1  # type: ignore[union-attr]
    assert select_preferred_audio_stream(streams, preferred_lang="Russian").audio_ordinal == 2  # type: ignore[union-attr]
    assert select_preferred_audio_stream(streams, preferred_lang="auto").audio_ordinal == 1  # type: ignore[union-attr]

    # 3. Translation prompt & cache key adapt cleanly for non-Japanese sources without invalidating Japanese defaults.
    sys_ja = build_system_prompt(target_lang="简体中文", glossary="", term_male="肉棒", term_female="小穴")
    sys_en = build_system_prompt(
        target_lang="简体中文",
        glossary="Alice-爱丽丝",
        term_male="肉棒",
        term_female="小穴",
        source_lang="en",
    )
    assert "专业日语字幕译者" in sys_ja and "肉棒" in sys_ja
    assert "专业en字幕译者" in sys_en and "专业日语字幕译者" not in sys_en
    assert "肉棒" not in sys_en and "Alice -> 爱丽丝" in sys_en
    assert resolve_glossary_entries("", target_lang="简体中文", term_male="肉棒", source_lang="en") == []

    cues = [{"text": "Are you ready?", "continues_from_previous": False, "continues_into_next": False}]
    key_ja = build_film_cache_key(cues, backend="openai", model_id="m1", target_lang="简体中文", glossary="")
    key_en = build_film_cache_key(
        cues, backend="openai", model_id="m1", target_lang="简体中文", glossary="", source_lang="en"
    )
    assert key_ja != key_en

    # 4. Non-Japanese source subtitle formatting preserves ASCII punctuation instead of converting to fullwidth.
    assert format_ja_cue("Are you ready?", source_lang="en") == "Are you ready?"
    assert format_ja_cue("本当に?", source_lang="") == "本当に？"


def test_cli_agent_native_run_config_jobs_models_storage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import bootstrap
    import cli as cli_mod
    import launcher
    from core.model_updater import AsrModelPairInfo
    from pipeline import publisher as pub_mod
    from pipeline.runner import JobRunResult

    expected_subs = frozenset({"run", "doctor", "config", "jobs", "models", "storage"})
    assert bootstrap.CLI_PASSTHROUGH_SUBCOMMANDS == expected_subs
    assert launcher.CLI_SUBCOMMANDS == expected_subs

    ws = WorkspacePaths(tmp_path / "agent_cli_ws")
    ws.ensure_runtime_dirs()

    # 1. `config schema --json`, `config set`, `config reset`, and JSON error envelopes (including argparse errors).
    assert run_cli(["config", "schema", "--json"], paths=ws) == 0
    schema_out = json.loads(capsys.readouterr().out)
    assert schema_out["ok"] is True
    by_key = {item["key"]: item for item in schema_out["settings"]}
    assert "ASR_SOURCE_LANG" in by_key and "SUBTITLE_STRIP_PUNCTUATION" in by_key
    assert by_key["API_KEY"]["secret"] is True and by_key["API_KEY"]["default"] == ""

    assert run_cli(["config", "set", "ASR_SOURCE_LANG=en", "TARGET_LANG=English", "--json"], paths=ws) == 0
    set_out = json.loads(capsys.readouterr().out)
    assert set_out["settings"]["ASR_SOURCE_LANG"] == "en"
    assert set_out["settings"]["TARGET_LANG"] == "English"

    assert run_cli(["config", "reset", "ASR_SOURCE_LANG", "TARGET_LANG", "--json"], paths=ws) == 0
    rst_out = json.loads(capsys.readouterr().out)
    assert rst_out["settings"]["ASR_SOURCE_LANG"] == ""
    assert rst_out["settings"]["TARGET_LANG"] == "简体中文"
    assert rst_out["reset_keys"] == ["ASR_SOURCE_LANG", "TARGET_LANG"]

    assert run_cli(["config", "set", "UNKNOWN_KEY=1", "--json"], paths=ws) == 2
    err_cfg = json.loads(capsys.readouterr().out)
    assert err_cfg["ok"] is False and err_cfg["code"] == "UNKNOWN_SETTING"

    assert run_cli(["run", "--totally-invalid-flag", "--json"], paths=ws) == 2
    err_arg = json.loads(capsys.readouterr().out)
    assert err_arg["ok"] is False and err_arg["code"] == "INVALID_ARGS"

    # 2. `run`: directory expansion (non-recursive & --recursive), ignores sibling .srt, `--dry-run --json`.
    media_dir = tmp_path / "batch_media"
    sub_dir = media_dir / "nested"
    sub_dir.mkdir(parents=True)
    v1 = media_dir / "sample-a.mp4"
    v2 = sub_dir / "sample-b.mkv"
    sibling_srt = media_dir / "sample-a.srt"
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")
    sibling_srt.write_text("1\n00:00:00,500 --> 00:00:01,500\nexisting\n", encoding="utf-8")

    assert run_cli(["run", str(media_dir), "--on-exists", "skip", "--dry-run", "--json"], paths=ws) == 0
    dry_flat = json.loads(capsys.readouterr().out)
    assert dry_flat["ok"] is True and dry_flat["dry_run"] is True
    assert len(dry_flat["items"]) == 1
    assert Path(dry_flat["items"][0]["input_path"]) == v1.resolve()
    assert dry_flat["items"][0]["skipped"] is True

    assert run_cli(["run", str(media_dir), "--recursive", "--on-exists", "skip", "--dry-run", "--json"], paths=ws) == 0
    dry_rec = json.loads(capsys.readouterr().out)
    assert [Path(it["input_path"]).name for it in dry_rec["items"]] == ["sample-a.mp4", "sample-b.mkv"]

    # 3. `run` single-input `--output` + non-mutating per-run overrides (incl. ASR lang/model, glossary file, --set).
    glossary_file = tmp_path / "terms.txt"
    glossary_file.write_text("Alice-爱丽丝\n", encoding="utf-8")
    custom_out = tmp_path / "custom_out" / "sample-a.custom.srt"
    captured_overrides: list[dict[str, Any]] = []
    captured_jobs: list[dict[str, Any]] = []

    def _capture_exec(self: PipelineRunner, job_id: str, **kw: Any) -> JobRunResult:
        claimed = dict(kw.get("claimed_job") or {})
        captured_overrides.append(dict(kw.get("snapshot_overrides") or {}))
        captured_jobs.append(claimed)
        run_id = str(claimed.get("run_id") or "r-ov")
        self.store.finish_run(
            job_id,
            run_id,
            status="done",
            subtitle_cue_count=2,
            duration_s=0.2,
        )
        return JobRunResult(
            job_id=job_id,
            run_id=run_id,
            status="done",
            srt_path=str(custom_out),
            cue_count=2,
            duration_s=0.2,
        )

    monkeypatch.setattr(PipelineRunner, "execute_job", _capture_exec)
    cfg_before = ws.config_file.read_text(encoding="utf-8") if ws.config_file.is_file() else ""
    rc_ov = run_cli(
        [
            "run",
            str(v1),
            "--output",
            str(custom_out),
            "--source-lang",
            "en",
            "--asr-repo",
            "OpenMOSS-Team/MOSS-Transcribe-Diarize-GGUF",
            "--asr-model",
            "MOSS-Transcribe-Diarize-BF16.gguf",
            "--asr-mmproj",
            "mmproj-MOSS-Transcribe-Diarize-BF16.gguf",
            "--asr-prompt",
            "Transcribe English",
            "--hotwords",
            "Alice",
            "--model",
            "Hy-MT3-7B-Q8_0.gguf",
            "--style",
            "自然口语",
            "--glossary-file",
            str(glossary_file),
            "--filter-vocalisations",
            "--strip-punctuation",
            "--set",
            "SUBTITLE_MAX_SOURCE_CHARS=64",
            "--json",
        ],
        paths=ws,
    )
    assert rc_ov == 0
    _ = capsys.readouterr()
    assert len(captured_overrides) == 1
    ov = captured_overrides[0]
    assert ov["ASR_SOURCE_LANG"] == "en"
    assert ov["ASR_MODEL_REPO"] == "OpenMOSS-Team/MOSS-Transcribe-Diarize-GGUF"
    assert ov["ASR_MODEL_FILE"] == "MOSS-Transcribe-Diarize-BF16.gguf"
    assert ov["ASR_MMPROJ_FILE"] == "mmproj-MOSS-Transcribe-Diarize-BF16.gguf"
    assert ov["ASR_PROMPT"] == "Transcribe English"
    assert ov["ASR_HOTWORDS"] == "Alice"
    assert ov["LOCAL_TRANSLATION_MODEL_FILE"] == "Hy-MT3-7B-Q8_0.gguf"
    assert ov["TRANSLATION_STYLE"] == "自然口语"
    assert "Alice-爱丽丝" in ov["TRANSLATION_CUSTOM_GLOSSARY"]
    assert ov["SUBTITLE_FILTER_VOCALISATIONS"] == "1"
    assert ov["SUBTITLE_STRIP_PUNCTUATION"] == "1"
    assert ov["SUBTITLE_MAX_SOURCE_CHARS"] == "64"
    assert Path(captured_jobs[0]["output_path"]) == custom_out.resolve()
    # Config on disk must NOT have been mutated by per-run flags.
    assert (ws.config_file.read_text(encoding="utf-8") if ws.config_file.is_file() else "") == cfg_before

    # 4. `jobs list / show / subtitles / reexport / retranslate` against a real archived job.
    store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        ids, _, _ = store.submit_batch(
            [
                NewJobRequest(
                    video_path=v2,
                    output_dir=str(tmp_path),
                    mode="bilingual",
                    target_lang="简体中文",
                    backend="llamacpp",
                )
            ]
        )
        done_jid = ids[0]
        started = store.start_run(done_jid)
        assert started is not None
        pub = pub_mod.publish_job_outputs(
            ws,
            job_id=done_jid,
            run_id=str(started["run_id"]),
            video_path=v2,
            target_srt_path=Path(started["output_path"]),
            mode="bilingual",
            target_lang="简体中文",
            cues=[{"start": 1.0, "end": 3.0, "speaker": "S01", "text": "本当に？"}],
            translations=["真的吗？！"],
            run_log_path=None,
        )
        store.finish_run(
            done_jid,
            str(started["run_id"]),
            status="done",
            subtitle_cue_count=pub.cue_count,
            duration_s=1.2,
            generation_dir=str(pub.generation_dir),
        )
    finally:
        store.close()

    assert run_cli(["jobs", "list", "--status", "done", "--json"], paths=ws) == 0
    jlist = json.loads(capsys.readouterr().out)
    assert jlist["ok"] is True and any(j["job_id"] == done_jid for j in jlist["jobs"])

    assert run_cli(["jobs", "show", done_jid, "--json"], paths=ws) == 0
    jshow = json.loads(capsys.readouterr().out)
    assert jshow["ok"] is True and jshow["job"]["archive_available"] is True

    assert run_cli(["jobs", "subtitles", done_jid, "--json"], paths=ws) == 0
    jsub = json.loads(capsys.readouterr().out)
    assert jsub["schema_version"] == 1
    assert jsub["cue_count"] == 1 and jsub["cues"][0]["ja"] == "本当に？" and jsub["cues"][0]["translation"] == "真的吗？！"

    reexp_target = tmp_path / "reexported_clean.srt"
    assert (
        run_cli(
            [
                "jobs",
                "reexport",
                done_jid,
                "--mode",
                "zh",
                "--strip-punctuation",
                "--output",
                str(reexp_target),
                "--json",
            ],
            paths=ws,
        )
        == 0
    )
    jrex = json.loads(capsys.readouterr().out)
    assert jrex["ok"] is True and jrex["cue_count"] == 1
    reexp_txt = reexp_target.read_text(encoding="utf-8")
    assert "真的吗" in reexp_txt and "？" not in reexp_txt and "！" not in reexp_txt

    assert (
        run_cli(
            ["jobs", "retranslate", done_jid, "--mode", "zh", "--target-lang", "English", "--dry-run", "--json"],
            paths=ws,
        )
        == 0
    )
    jrt_dry = json.loads(capsys.readouterr().out)
    assert jrt_dry["ok"] is True and jrt_dry["dry_run"] is True and jrt_dry["source_job_id"] == done_jid

    captured_overrides.clear()
    captured_jobs.clear()
    assert (
        run_cli(
            [
                "jobs",
                "retranslate",
                done_jid,
                "--mode",
                "zh",
                "--target-lang",
                "English",
                "--style",
                "concise",
                "--json",
            ],
            paths=ws,
        )
        == 0
    )
    _ = capsys.readouterr()
    assert captured_jobs and captured_jobs[0]["job_kind"] == "retranslate"
    assert Path(captured_jobs[0]["source_generation_dir"]) == pub.generation_dir
    assert captured_overrides[0]["TRANSLATION_STYLE"] == "concise"

    # 5. `models status --json` and `models prepare --ja-only --json`.
    assert run_cli(["models", "status", "--json"], paths=ws) == 0
    mstat = json.loads(capsys.readouterr().out)
    assert mstat["ok"] is True and "runtime" in mstat and "asr" in mstat and "local_llm" in mstat

    monkeypatch.setattr(
        cli_mod,
        "ensure_llama_runtime",
        lambda p, s, **kw: (kw["on_status"]("runtime ok"), p.runtime_llama_dir)[1],
    )
    monkeypatch.setattr(
        cli_mod,
        "ensure_asr_model_pair",
        lambda p, s, **kw: (
            kw["on_status"]("asr ok"),
            AsrModelPairInfo("repo", "m.gguf", "p.gguf", p.models_dir / "m.gguf", p.models_dir / "p.gguf", "a", "b"),
        )[1],
    )
    assert run_cli(["models", "prepare", "--ja-only", "--json"], paths=ws) == 0
    prep_lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert [ev["kind"] for ev in prep_lines] == ["log", "log", "summary"]
    assert prep_lines[-1]["ok"] is True and prep_lines[-1]["local_llm"]["prepared"] is False

    # 6. `storage summary --json` & `storage clean` (`--yes` guard + inflight guard + recommended clean).
    stale_tmp = ws.chunks_tmp_dir / "old.tmp"
    stale_tmp.parent.mkdir(parents=True, exist_ok=True)
    stale_tmp.write_bytes(b"T" * 1024)
    assert run_cli(["storage", "summary", "--json"], paths=ws) == 0
    ssum = json.loads(capsys.readouterr().out)
    assert ssum["ok"] is True and ssum["recommended_bytes"] >= 1024

    assert run_cli(["storage", "clean", "--recommended", "--json"], paths=ws) == 2
    err_yes = json.loads(capsys.readouterr().out)
    assert err_yes["ok"] is False and err_yes["code"] == "CONFIRMATION_REQUIRED"

    # Inflight queued job blocks storage clean.
    inflight_store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        q_ids, _, _ = inflight_store.submit_batch(
            [
                NewJobRequest(
                    video_path=v1,
                    output_dir=str(tmp_path / "inflight_out"),
                    mode="zh",
                    target_lang="简体中文",
                    backend="llamacpp",
                )
            ]
        )
        q_jid = q_ids[0]
        assert run_cli(["storage", "clean", "--recommended", "--yes", "--json"], paths=ws) == 2
        err_inf = json.loads(capsys.readouterr().out)
        assert err_inf["ok"] is False and err_inf["code"] == "JOBS_INFLIGHT"
        inflight_store.request_cancel(q_jid)
    finally:
        inflight_store.close()

    assert run_cli(["storage", "clean", "--recommended", "--yes", "--json"], paths=ws) == 0
    sclean = json.loads(capsys.readouterr().out)
    assert sclean["ok"] is True and sclean["freed_bytes"] >= 1024
    assert not stale_tmp.exists()


def test_cli_and_pipeline_audit_fixes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import cli as cli_mod
    from core.errors import AppError
    from core.media import AudioStreamInfo, select_preferred_audio_stream
    from core.model_updater import AsrModelPairInfo
    from core.paths import WorkspaceInstanceLock
    from pipeline import publisher as pub_mod

    ws = WorkspacePaths(tmp_path / "audit_cli_ws")
    ws.ensure_runtime_dirs()

    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"ORIGINAL-MP4-BYTES")
    sibling_srt = tmp_path / "sample-a.srt"
    sibling_srt.write_text("1\n00:00:00,500 --> 00:00:01,500\n无关原有字幕\n", encoding="utf-8")

    # P1-1: `--output` must end with `.srt` and cannot overwrite the source video.
    assert run_cli(["run", str(video), "--output", str(video), "--json"], paths=ws) == 2
    err_mp4 = json.loads(capsys.readouterr().out)
    assert err_mp4["ok"] is False and err_mp4["code"] == "INVALID_ARGS"
    assert video.read_bytes() == b"ORIGINAL-MP4-BYTES"

    assert run_cli(["run", str(video), "--output", str(tmp_path / "out.txt"), "--json"], paths=ws) == 2
    err_txt = json.loads(capsys.readouterr().out)
    assert err_txt["ok"] is False and err_txt["code"] == "INVALID_ARGS"

    # P1-2 & P2-1: `--dry-run --json` masks secrets and `--set TRANSLATION_BACKEND=openai` works without TypeError.
    secret_val = "sk-very-secret-test-key-98765"
    assert (
        run_cli(
            [
                "run",
                str(video),
                "--set",
                f"API_KEY={secret_val}",
                "--set",
                "TRANSLATION_BACKEND=openai",
                "--model",
                "gpt-test-model",
                "--dry-run",
                "--json",
            ],
            paths=ws,
        )
        == 0
    )
    raw_dry = capsys.readouterr().out
    assert secret_val not in raw_dry
    dry_data = json.loads(raw_dry)
    assert dry_data["ok"] is True
    assert dry_data["backend"] == "openai"
    assert dry_data["overrides"]["LLM_MODEL_NAME"] == "gpt-test-model"
    assert dry_data["overrides"]["API_KEY"] == "sk-v...8765"

    # Invalid backend via `--set TRANSLATION_BACKEND=bogus` yields structured JSON exit 2.
    assert run_cli(["run", str(video), "--set", "TRANSLATION_BACKEND=bogus", "--dry-run", "--json"], paths=ws) == 2
    err_bk = json.loads(capsys.readouterr().out)
    assert err_bk["ok"] is False and err_bk["code"] == "INVALID_ARGS"

    # `models prepare --set TRANSLATION_BACKEND=openai` also works without duplicate-kwarg TypeError.
    monkeypatch.setattr(cli_mod, "ensure_llama_runtime", lambda p, _s, **_kw: p.runtime_llama_dir)
    monkeypatch.setattr(
        cli_mod,
        "ensure_asr_model_pair",
        lambda p, _s, **_kw: AsrModelPairInfo(
            "repo", "m.gguf", "p.gguf", p.models_dir / "m.gguf", p.models_dir / "p.gguf", "a", "b"
        ),
    )
    assert run_cli(["models", "prepare", "--set", "TRANSLATION_BACKEND=openai", "--json"], paths=ws) == 0
    prep_summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert prep_summary["ok"] is True and prep_summary["backend"] == "openai"

    # P1-6: Job exported to custom `--output` keeps its custom output path on default `jobs reexport`
    #       and does NOT clobber unrelated `sample-a.srt` next to the video!
    custom_dir = tmp_path / "custom_dest"
    custom_dir.mkdir()
    custom_srt = custom_dir / "my-special.srt"
    store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        ids, _, _ = store.submit_batch(
            [
                NewJobRequest(
                    video_path=video,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="llamacpp",
                    explicit_output_srt=str(custom_srt),
                )
            ]
        )
        custom_jid = ids[0]
        started = store.start_run(custom_jid)
        assert started is not None
        pub = pub_mod.publish_job_outputs(
            ws,
            job_id=custom_jid,
            run_id=str(started["run_id"]),
            video_path=video,
            target_srt_path=custom_srt,
            mode="zh",
            target_lang="简体中文",
            cues=[{"start": 1.0, "end": 3.0, "speaker": "S01", "text": "Are you ready?"}],
            translations=["准备好了吗？"],
            run_log_path=None,
            metadata={"source_lang": "en"},
            source_lang="en",
        )
        store.finish_run(
            custom_jid,
            str(started["run_id"]),
            status="done",
            subtitle_cue_count=pub.cue_count,
            duration_s=1.0,
            generation_dir=str(pub.generation_dir),
        )
    finally:
        store.close()

    assert run_cli(["jobs", "reexport", custom_jid, "--strip-punctuation", "--json"], paths=ws) == 0
    rex = json.loads(capsys.readouterr().out)
    assert rex["ok"] is True and Path(rex["output_path"]) == custom_srt.resolve()
    assert "准备好了吗" in custom_srt.read_text(encoding="utf-8") and "？" not in custom_srt.read_text(encoding="utf-8")
    assert "无关原有字幕" in sibling_srt.read_text(encoding="utf-8")

    # P1-2 & P2-1 on `jobs retranslate --dry-run --json` as well.
    assert (
        run_cli(
            [
                "jobs",
                "retranslate",
                custom_jid,
                "--set",
                f"API_KEY={secret_val}",
                "--set",
                "TRANSLATION_BACKEND=openai",
                "--dry-run",
                "--json",
            ],
            paths=ws,
        )
        == 0
    )
    rt_dry_raw = capsys.readouterr().out
    assert secret_val not in rt_dry_raw
    rt_dry = json.loads(rt_dry_raw)
    assert rt_dry["ok"] is True and rt_dry["backend"] == "openai"
    assert Path(rt_dry["output_path"]) == custom_srt.resolve()

    # P1-5: CLI `storage clean` holds `exclusive_maintenance` lock for the whole duration of `clean_storage`.
    stale = ws.chunks_tmp_dir / "cleanme.tmp"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"X" * 512)
    real_clean = cli_mod.clean_storage
    lock_blocked_peer: list[bool] = []

    def _clean_while_probing_lock(*a: Any, **kw: Any) -> dict[str, Any]:
        peer = WorkspaceInstanceLock(ws, gate_timeout_s=1.0)
        try:
            with peer.exclusive_maintenance(timeout_s=0.15):
                lock_blocked_peer.append(False)
        except RuntimeError:
            lock_blocked_peer.append(True)
        return real_clean(*a, **kw)

    monkeypatch.setattr(cli_mod, "clean_storage", _clean_while_probing_lock)
    assert run_cli(["storage", "clean", "--recommended", "--yes", "--json"], paths=ws) == 0
    _ = capsys.readouterr()
    assert lock_blocked_peer == [True]

    # P2-3: Retranslate inherits archive `source_lang="en"` even when global config sets `ASR_SOURCE_LANG=ja`,
    #       while still allowing explicit per-run `snapshot_overrides={"ASR_SOURCE_LANG": "fr"}`.
    settings = SettingsManager(ws)
    settings.save({"ASR_SOURCE_LANG": "ja"})
    seen_source_langs: list[str] = []

    def _spy_translate(self: Any, cues: list[dict[str, Any]], snapshot: Any, **_kw: Any) -> list[str]:
        seen_source_langs.append(snapshot.asr_source_lang)
        return ["ok" for _ in cues]

    store2 = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        runner = PipelineRunner(ws, settings, store2)
        monkeypatch.setattr(runner.translator, "translate_cues", _spy_translate.__get__(runner.translator))
        rt_ids, _, _ = store2.submit_batch(
            [
                NewJobRequest(
                    video_path=video,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="openai",
                    job_kind="retranslate",
                    source_generation_dir=str(pub.generation_dir),
                    explicit_output_srt=str(custom_dir / "rt-inherit.srt"),
                )
            ]
        )
        res_inh = runner.execute_job(rt_ids[0])
        assert res_inh is not None and res_inh.status == "done"

        rt_ids2, _, _ = store2.submit_batch(
            [
                NewJobRequest(
                    video_path=video,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="openai",
                    job_kind="retranslate",
                    source_generation_dir=str(pub.generation_dir),
                    explicit_output_srt=str(custom_dir / "rt-override.srt"),
                )
            ]
        )
        res_ovr = runner.execute_job(rt_ids2[0], snapshot_overrides={"ASR_SOURCE_LANG": "fr"})
        assert res_ovr is not None and res_ovr.status == "done"
    finally:
        store2.close()
    assert seen_source_langs == ["en", "fr"]

    # P2-4: ASCII language title keywords require word boundaries so `eng` does NOT match `Full Length`.
    tricky_streams = (
        AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", title="Full Length Audio", is_default=True),
        AudioStreamInfo(stream_index=2, audio_ordinal=1, language="eng", title="Secondary Track", is_default=False),
    )
    picked_en = select_preferred_audio_stream(tricky_streams, preferred_lang="en")
    assert picked_en is not None and picked_en.audio_ordinal == 1

    tricky_und = (
        AudioStreamInfo(stream_index=1, audio_ordinal=0, language="und", title="Full Length", is_default=False),
        AudioStreamInfo(stream_index=2, audio_ordinal=1, language="und", title="English Dub", is_default=False),
    )
    picked_dub = select_preferred_audio_stream(tricky_und, preferred_lang="en")
    assert picked_dub is not None and picked_dub.audio_ordinal == 1

    # R2-1: `config set` / `config reset` serializes on `workspace.gate` and rejects while exclusive maintenance holds it.
    maint = WorkspaceInstanceLock(ws)
    maint.acquire()
    try:
        with maint.exclusive_maintenance(timeout_s=0.5):
            assert run_cli(["config", "set", "TARGET_LANG=English", "--json"], paths=ws) == 2
            busy_err = json.loads(capsys.readouterr().out)
            assert busy_err["ok"] is False and busy_err["code"] == "WORKSPACE_BUSY"
    finally:
        maint.release(sweep_tmp=False)

    # R2-3: Switching `zh` -> `bilingual` on a custom `--output` video job stays on `my-special.srt`
    #       and does NOT clobber an unrelated `sample-a.srt` inside the custom output dir.
    unrelated_in_custom = custom_dir / "sample-a.srt"
    unrelated_in_custom.write_text("1\n00:00:00,500 --> 00:00:01,500\n同目录无关字幕\n", encoding="utf-8")
    assert run_cli(["jobs", "reexport", custom_jid, "--mode", "bilingual", "--json"], paths=ws) == 0
    rex_bi = json.loads(capsys.readouterr().out)
    assert rex_bi["ok"] is True and Path(rex_bi["output_path"]) == custom_srt.resolve()
    assert "同目录无关字幕" in unrelated_in_custom.read_text(encoding="utf-8")

    assert run_cli(["jobs", "retranslate", custom_jid, "--mode", "bilingual", "--dry-run", "--json"], paths=ws) == 0
    rt_bi = json.loads(capsys.readouterr().out)
    assert rt_bi["ok"] is True and Path(rt_bi["output_path"]) == custom_srt.resolve()

    # R2-4: Exporting into `outputs/` (formal archive dir) is blocked by CLI & publisher, preserving SHA-256 manifest.
    archive_srt = pub.generation_dir / custom_srt.name
    assert archive_srt.is_file()
    assert run_cli(["jobs", "reexport", custom_jid, "--output", str(archive_srt), "--json"], paths=ws) == 2
    err_arc = json.loads(capsys.readouterr().out)
    assert err_arc["ok"] is False and err_arc["code"] == "INVALID_OUTPUT_PATH"
    assert run_cli(["run", str(video), "--output-dir", str(ws.outputs_dir), "--dry-run", "--json"], paths=ws) == 2
    err_od = json.loads(capsys.readouterr().out)
    assert err_od["ok"] is False and err_od["code"] == "INVALID_OUTPUT_PATH"
    assert pub_mod.verify_generation_dir(pub.generation_dir) is not None

    # R2-5: Default/legacy Japanese archive (without `source_lang`) does NOT inherit global `ASR_SOURCE_LANG=en`.
    legacy_pub = pub_mod.publish_job_outputs(
        ws,
        job_id="legacy-ja-job",
        run_id="r-ja",
        video_path=video,
        target_srt_path=custom_dir / "legacy-ja.srt",
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "ありがとう。"}],
        translations=["谢谢。"],
        run_log_path=None,
    )
    settings.save({"ASR_SOURCE_LANG": "en"})
    seen_source_langs.clear()
    store3 = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        runner3 = PipelineRunner(ws, settings, store3)
        monkeypatch.setattr(runner3.translator, "translate_cues", _spy_translate.__get__(runner3.translator))
        ja_rt_ids, _, _ = store3.submit_batch(
            [
                NewJobRequest(
                    video_path=video,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="openai",
                    job_kind="retranslate",
                    source_generation_dir=str(legacy_pub.generation_dir),
                    explicit_output_srt=str(custom_dir / "legacy-ja-rt.srt"),
                )
            ]
        )
        res_ja_rt = runner3.execute_job(ja_rt_ids[0])
        assert res_ja_rt is not None and res_ja_rt.status == "done"
    finally:
        store3.close()
    assert seen_source_langs == [""]

    # R2-6: Non-UTF-8 `--glossary-file` returns structured JSON exit 2 error instead of UnicodeDecodeError.
    bad_glossary = tmp_path / "gbk_terms.txt"
    bad_glossary.write_bytes("测试-译文\n".encode("gbk"))
    assert run_cli(["run", str(video), "--glossary-file", str(bad_glossary), "--dry-run", "--json"], paths=ws) == 2
    err_gbk = json.loads(capsys.readouterr().out)
    assert err_gbk["ok"] is False and err_gbk["code"] == "GLOSSARY_READ_ERROR"

    # R3-1: Publisher export layer blocks writing into ANY job's archive under `outputs/` (including cross-job reexport).
    other_archive_srt = legacy_pub.generation_dir / "legacy-ja.srt"
    orig_other_bytes = other_archive_srt.read_bytes()
    with pytest.raises(AppError) as exc_cross:
        pub_mod.reexport_from_generation(
            pub.generation_dir,
            mode="zh",
            target_srt_path=other_archive_srt,
        )
    assert exc_cross.value.code == "INVALID_OUTPUT_PATH"
    assert other_archive_srt.read_bytes() == orig_other_bytes

    pub_to_outputs = pub_mod.publish_job_outputs(
        ws,
        job_id="web-bad-dest",
        run_id="r-bad",
        video_path=video,
        target_srt_path=other_archive_srt,
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "はい"}],
        translations=["好的"],
        run_log_path=None,
    )
    assert pub_to_outputs.export_error and "内部归档目录" in pub_to_outputs.export_error
    assert other_archive_srt.read_bytes() == orig_other_bytes

    # R3-2: Cross-mode `zh -> ja_only` reexport & `ja_only -> zh` retranslate default to `rename` on new colliding paths.
    unrelated_ja = custom_dir / "sample-a.ja.srt"
    unrelated_ja.write_text("1\n00:00:00,500 --> 00:00:01,500\n既存日文字幕\n", encoding="utf-8")
    assert run_cli(["jobs", "reexport", custom_jid, "--mode", "ja_only", "--json"], paths=ws) == 0
    rex_ja = json.loads(capsys.readouterr().out)
    assert rex_ja["ok"] is True and Path(rex_ja["output_path"]).name == "sample-a.1.ja.srt"
    assert "既存日文字幕" in unrelated_ja.read_text(encoding="utf-8")

    # Also test `ja_only -> zh` retranslate defaulting to `rename` when `sample-a.srt` already exists in custom_dir.
    ja_store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        ja_ids, _, _ = ja_store.submit_batch(
            [
                NewJobRequest(
                    video_path=video,
                    output_dir=str(custom_dir),
                    mode="ja_only",
                    target_lang="简体中文",
                    backend="llamacpp",
                )
            ]
        )
        ja_only_jid = ja_ids[0]
        ja_st = ja_store.start_run(ja_only_jid)
        assert ja_st is not None
        ja_pub = pub_mod.publish_job_outputs(
            ws,
            job_id=ja_only_jid,
            run_id=str(ja_st["run_id"]),
            video_path=video,
            target_srt_path=custom_dir / "sample-a.2.ja.srt",
            mode="ja_only",
            target_lang="简体中文",
            cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "はい"}],
            translations=None,
            run_log_path=None,
        )
        ja_store.finish_run(
            ja_only_jid,
            str(ja_st["run_id"]),
            status="done",
            subtitle_cue_count=1,
            duration_s=0.5,
            generation_dir=str(ja_pub.generation_dir),
        )
    finally:
        ja_store.close()
    assert run_cli(["jobs", "retranslate", ja_only_jid, "--mode", "zh", "--dry-run", "--json"], paths=ws) == 0
    rt_from_ja = json.loads(capsys.readouterr().out)
    assert rt_from_ja["ok"] is True and rt_from_ja["on_exists"] == "rename"
    assert Path(rt_from_ja["output_path"]).name == "sample-a.1.srt"

    # R3-3: CLI `jobs reexport` participates in `workspace.gate` exclusion while exclusive maintenance holds it.
    maint2 = WorkspaceInstanceLock(ws)
    maint2.acquire()
    try:
        with maint2.exclusive_maintenance(timeout_s=0.5):
            assert run_cli(["jobs", "reexport", custom_jid, "--json"], paths=ws) == 2
            rex_busy = json.loads(capsys.readouterr().out)
            assert rex_busy["ok"] is False and rex_busy["code"] == "WORKSPACE_BUSY"
    finally:
        maint2.release(sweep_tmp=False)

    # R4-5: `jobs reexport` AppError (e.g. TARGET_EXISTS / NO_TRANSLATION_IN_ARCHIVE) must NOT be swallowed by `except RuntimeError` as WORKSPACE_BUSY.
    existing_target = tmp_path / "already_exists_reexport.srt"
    existing_target.write_text("1\n00:00:00,000 --> 00:00:01,000\nexisting\n", encoding="utf-8")
    assert (
        run_cli(
            ["jobs", "reexport", custom_jid, "--output", str(existing_target), "--on-exists", "skip", "--json"],
            paths=ws,
        )
        == 2
    )
    rex_exists = json.loads(capsys.readouterr().out)
    assert rex_exists["ok"] is False and rex_exists["code"] == "TARGET_EXISTS"

    assert run_cli(["jobs", "reexport", ja_only_jid, "--mode", "zh", "--json"], paths=ws) == 2
    rex_no_tr = json.loads(capsys.readouterr().out)
    assert rex_no_tr["ok"] is False and rex_no_tr["code"] == "NO_TRANSLATION_IN_ARCHIVE"

    # R4-3 & R4-4: Mixed new/legacy NVIDIA index forwarding + uniform forced-CUDA compatibility rejection.
    import os
    import types

    from asr import worker as worker_mod
    from core import gpu as gpu_mod
    from core import hub as hub_mod
    from core.errors import FatalCudaError
    from core.gpu import GpuCoordinator, GpuDeviceInfo
    import cli as cli_mod
    import llm.local_server as ls_mod
    import llm.vram as vram_mod
    from web.runtime import WebRuntime

    gtx_legacy = GpuDeviceInfo(
        index=0, name="NVIDIA GeForce GTX 1080 Ti", total_mb=11264, free_mb=10200, used_mb=1064, compute_cap="6.1"
    )
    rtx_modern = GpuDeviceInfo(
        index=1, name="NVIDIA GeForce RTX 4060 Ti", total_mb=8188, free_mb=7200, used_mb=988, compute_cap="8.9"
    )

    # R4-4: Forced GPU_BACKEND=cuda with only GTX 1080 Ti fails uniformly in VRAM planner, CLI doctor, and Web runtime.
    snap_forced_cuda = SettingsManager(ws).current().with_overrides(GPU_BACKEND="cuda")
    monkeypatch.setattr(gpu_mod, "probe_nvidia_gpus", lambda: [gtx_legacy])
    monkeypatch.setattr(vram_mod, "probe_nvidia_gpus", lambda: [gtx_legacy])
    with pytest.raises(FatalCudaError, match="不支持 CUDA 13"):
        plan_llama_vram(tmp_path / "missing.gguf", snap_forced_cuda)

    ws_r4 = WorkspacePaths(tmp_path / "r4_cuda_check_ws")
    ws_r4.ensure_runtime_dirs()
    r4_settings = SettingsManager(ws_r4)
    r4_settings.save({"GPU_BACKEND": "cuda"})
    monkeypatch.setattr(cli_mod, "find_media_tool", lambda name, _p=None: Path(f"C:/bin/{name}.exe"))
    monkeypatch.setattr(hub_mod, "probe_gpus", lambda _s=None: [gtx_legacy])
    doc_r4 = cli_mod.build_doctor_report(ws_r4, r4_settings)
    assert doc_r4["ok"] is False and doc_r4["cuda"]["ok"] is False
    assert "不支持 CUDA 13" in doc_r4["cuda"]["warning"]

    web_rt = WebRuntime(ws_r4)
    try:
        req_r4 = web_rt.model_readiness(include_cuda_probe=True)
        assert req_r4["cuda"]["ok"] is False
        assert "不支持 CUDA 13" in req_r4["cuda"]["warning"]
    finally:
        web_rt.shutdown()

    # R4-3: Mixed CUDA0=GTX 1080 Ti + CUDA1=RTX 4060 Ti binds CUDA1 in VRAM planner, llama-server, and ASR worker.
    snap_auto_r4 = SettingsManager(ws).current().with_overrides(GPU_BACKEND="auto")
    monkeypatch.setattr(gpu_mod, "probe_nvidia_gpus", lambda: [gtx_legacy, rtx_modern])
    monkeypatch.setattr(vram_mod, "probe_nvidia_gpus", lambda: [gtx_legacy, rtx_modern])
    plan_mixed_nv = plan_llama_vram(tmp_path / "missing.gguf", snap_auto_r4)
    assert plan_mixed_nv.gpu_index == 1

    rt_cuda = ws_r4.runtime_llama_dir
    rt_cuda.mkdir(parents=True, exist_ok=True)
    srv_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    (rt_cuda / srv_name).write_bytes(b"srv")
    for dll in ("ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "llama.dll", "cublas64_13.dll"):
        (rt_cuda / dll).write_bytes(b"cuda")
    (rt_cuda / "install-meta.json").write_text(
        json.dumps({"version": hub_mod.PINNED_LLAMACPP_VERSION, "tag": hub_mod.PINNED_LLAMACPP_ABI_TAG, "backend": "cuda"}),
        encoding="utf-8",
    )
    fake_gguf_r4 = ws_r4.models_dir / "fake-hymt3.gguf"
    fake_gguf_r4.write_bytes(b"GGUF")
    monkeypatch.setattr(ls_mod, "ensure_llama_runtime", lambda *_a, **_kw: rt_cuda)
    monkeypatch.setattr(ls_mod, "resolve_gguf_files", lambda *_a, **_kw: [fake_gguf_r4])
    monkeypatch.setattr(ls_mod, "terminate_process_tree", lambda *_a, **_kw: True)
    seen_cuda_cmds: list[tuple[list[str], dict[str, str]]] = []

    class _FakeCudaProc:
        pid = 51515

        def poll(self) -> int | None:
            return None

        def kill(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            return 0

    class _FakeOkHttp:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> "_FakeOkHttp":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def get(self, _url: str) -> Any:
            return types.SimpleNamespace(status_code=200)

    monkeypatch.setattr(
        ls_mod.subprocess,
        "Popen",
        lambda cmd, **kw: (seen_cuda_cmds.append((list(cmd), dict(kw.get("env") or {}))) or _FakeCudaProc()),
    )
    monkeypatch.setattr(ls_mod.httpx, "Client", _FakeOkHttp)
    mgr_r4 = ls_mod.LlamaServerManager(ws_r4, GpuCoordinator())
    try:
        mgr_r4.ensure_running(snap_auto_r4)
        cmd_r4, env_r4 = seen_cuda_cmds[-1]
        assert "-dev" in cmd_r4 and cmd_r4[cmd_r4.index("-dev") + 1] == "CUDA1"
        assert env_r4.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    finally:
        mgr_r4.shutdown()

    # ASR worker also forwards gpu_index=1 and CUDA_DEVICE_ORDER=PCI_BUS_ID.
    seen_worker_load: list[tuple[dict[str, Any], dict[str, str]]] = []
    wm_r4 = worker_mod.AsrWorkerManager(ws_r4, GpuCoordinator())
    monkeypatch.setattr(
        worker_mod.subprocess,
        "Popen",
        lambda cmd, **kw: (seen_worker_load.append(({"cmd": list(cmd)}, dict(kw.get("env") or {}))) or _FakeCudaProc()),
    )
    monkeypatch.setattr(
        wm_r4,
        "_send_command",
        lambda _p, payload, **_kw: (seen_worker_load[-1][0].update(payload) or {"ok": True}),
    )
    monkeypatch.setattr(worker_mod, "terminate_process_tree", lambda *_a, **_kw: True)
    try:
        wm_r4._ensure_worker_loaded(
            rt_cuda,
            fake_gguf_r4,
            fake_gguf_r4,
            gpu_index=1,
            cancel_event=None,
        )
        load_payload, load_env = seen_worker_load[-1]
        assert load_payload["gpu_index"] == 1
        assert load_env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    finally:
        wm_r4.shutdown()


def test_runner_sequential_audio_progress_and_unexpected_traceback_logging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pipeline.runner as runner_mod
    from core.events import EventBus, StageId
    from core.media import AudioStreamInfo, MediaProbeInfo

    ws = WorkspacePaths(tmp_path / "runner_diag_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    bus = EventBus()
    events: list[Any] = []
    bus.subscribe_sync(events.append)
    runner = PipelineRunner(ws, settings, store, event_bus=bus)

    # 1. MP4 with real video enables sequential_video_read and formats extracting progress as `提取音频 45%`.
    vid_mp4 = tmp_path / "sample-seq.mp4"
    vid_mp4.write_bytes(b"fake-mp4")
    seen_extract_kw: dict[str, Any] = {}

    aud0 = AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", duration_s=98.5)
    monkeypatch.setattr(
        runner_mod,
        "probe_media_info",
        lambda *_a, **_kw: MediaProbeInfo(
            duration_s=100.0,
            audio_streams=(aud0,),
            selected_audio=aud0,
            format_name="mov,mp4,m4a,3gp,3g2,mj2",
            has_video_stream=True,
        ),
    )

    def _fake_extract_prog(_v: Path, out_wav: Path, **kw: Any) -> Path:
        seen_extract_kw.update(kw)
        on_prog = kw.get("on_progress")
        if on_prog is not None:
            on_prog(0.45)
            on_prog(1.0)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(16000 * 3, dtype=np.int16).tobytes())
        return out_wav

    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract_prog)
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: [{"start": 0.2, "end": 2.0, "speaker": "S01", "text": "テスト"}],
    )

    ids, _, _ = store.submit_batch(
        [NewJobRequest(video_path=vid_mp4, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    res_ok = runner.execute_job(ids[0])
    assert res_ok is not None and res_ok.status == "done"
    assert seen_extract_kw.get("sequential_video_read") is True
    assert seen_extract_kw.get("duration_s") == pytest.approx(100.0)
    assert seen_extract_kw.get("audio_duration_s") == pytest.approx(98.5)
    extract_labels = [ev.label for ev in events if ev.kind == "job" and ev.stage == StageId.EXTRACTING_AUDIO.value]
    assert "提取音频" in extract_labels
    assert "提取音频 45%" in extract_labels
    assert "提取音频 100%" in extract_labels

    # 2. Unexpected non-AppError exception writes full traceback to per-job `.run.log`.
    vid_err = tmp_path / "sample-tb.mp4"
    vid_err.write_bytes(b"fake-err-mp4")
    monkeypatch.setattr(
        runner_mod,
        "extract_audio_16k_wav",
        lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("synthetic unexpected boom")),
    )
    ids2, _, _ = store.submit_batch(
        [NewJobRequest(video_path=vid_err, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    res_err = runner.execute_job(ids2[0])
    assert res_err is not None and res_err.status == "failed" and res_err.error_code == "PIPELINE_ERROR"
    run_log = ws.job_logs_dir / ids2[0] / f"{vid_err.stem}.run.log"
    log_text = run_log.read_text(encoding="utf-8")
    assert "Traceback (most recent call last):" in log_text
    assert "ValueError: synthetic unexpected boom" in log_text

    # 3. Ultra-long media (>= 3.5 GiB theoretical PCM, e.g., 47.9h) automatically targets `.pcm` instead of `.wav`.
    vid_48h = tmp_path / "sample-48h.mp4"
    vid_48h.write_bytes(b"fake-48h-mp4")
    aud_48h = AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", duration_s=172502.64)
    seen_48h_paths: list[Path] = []
    monkeypatch.setattr(
        runner_mod,
        "probe_media_info",
        lambda *_a, **_kw: MediaProbeInfo(
            duration_s=172502.64,
            audio_streams=(aud_48h,),
            selected_audio=aud_48h,
            format_name="mov,mp4,m4a,3gp,3g2,mj2",
            has_video_stream=True,
        ),
    )

    def _fake_extract_pcm(_v: Path, out_audio: Path, **_kw: Any) -> Path:
        seen_48h_paths.append(out_audio)
        out_audio.parent.mkdir(parents=True, exist_ok=True)
        out_audio.write_bytes(np.zeros(16000 * 3, dtype="<i2").tobytes())
        return out_audio

    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract_pcm)
    ids3, _, _ = store.submit_batch(
        [NewJobRequest(video_path=vid_48h, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    res_48h = runner.execute_job(ids3[0])
    assert res_48h is not None and res_48h.status == "done"
    assert len(seen_48h_paths) == 1 and seen_48h_paths[0].suffix == ".pcm"
    store.close()


def test_cli_jobs_retry_delete_proxy_test_and_models_api_check_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify new Agent-Native CLI commands: jobs retry/delete, config test-proxy, models list-api/check/update."""
    import cli as cli_mod
    from cli import run_cli
    from core import model_updater as mu_mod
    from core.errors import AppError, JobCancelledError
    from core.paths import WorkspacePaths
    from core.settings import SettingsManager
    from core.store import JobStore, NewJobRequest
    from pipeline import publisher as pub_mod
    from pipeline import runner as runner_mod

    ws = WorkspacePaths(tmp_path / "ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)

    # --- 1. `config test-proxy`: validation, read-only probe, --save, failure redaction, flag guard ---
    assert run_cli(["config", "show", "--save", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_ARGS"

    assert run_cli(["config", "test-proxy", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "PROXY_NOT_CONFIGURED"

    assert run_cli(["config", "test-proxy", "--host", "127.0.0.1", "--port", "99999", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_PROXY"

    class _FakeResp:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

    class _FakeClient:
        def __init__(self, outcome: Any) -> None:
            self._outcome = outcome

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def get(self, url: str) -> _FakeResp:
            if isinstance(self._outcome, Exception):
                raise self._outcome
            return _FakeResp(int(self._outcome))

    seen_proxy_overrides: list[str | None] = []

    def _fake_http_client(_snap: Any, timeout_s: float = 12.0, proxy_override: str | None = None) -> _FakeClient:
        seen_proxy_overrides.append(proxy_override)
        return _FakeClient(401)

    # P2-02: JAV_SUB_CLI_PROXY env var must NOT hijack the tested proxy or cause wrong port to be saved.
    monkeypatch.setenv("JAV_SUB_CLI_PROXY", "http://127.0.0.1:8001")
    monkeypatch.setattr(cli_mod, "build_sync_http_client", _fake_http_client)
    assert (
        run_cli(
            ["config", "test-proxy", "--protocol", "http", "--host", "127.0.0.1", "--port", "7890", "--json"],
            paths=ws,
        )
        == 0
    )
    probe_ok = json.loads(capsys.readouterr().out)
    assert probe_ok["ok"] is True and probe_ok["saved"] is False and probe_ok["proxy"] == "http://127.0.0.1:7890"
    assert seen_proxy_overrides[-1] == "http://127.0.0.1:7890"
    assert settings.reload().raw("PROXY_HOST") == ""

    assert (
        run_cli(
            ["config", "test-proxy", "--protocol", "http", "--host", "127.0.0.1", "--port", "7890", "--save", "--json"],
            paths=ws,
        )
        == 0
    )
    probe_saved = json.loads(capsys.readouterr().out)
    assert probe_saved["ok"] is True and probe_saved["saved"] is True
    assert seen_proxy_overrides[-1] == "http://127.0.0.1:7890"
    assert settings.reload().raw("PROXY_HOST") == "127.0.0.1"
    assert settings.reload().raw("PROXY_PORT") == "7890"
    monkeypatch.delenv("JAV_SUB_CLI_PROXY", raising=False)

    # P2-02b: custom HF_ENDPOINT with credentials must be redacted in `target` output.
    settings.save({"HF_ENDPOINT": "https://hfuser:hfsecret@hf.example.com"})
    assert run_cli(["config", "test-proxy", "--json"], paths=ws) == 0
    probe_hf_redacted = json.loads(capsys.readouterr().out)
    assert "hfsecret" not in probe_hf_redacted["target"] and "hfuser" not in probe_hf_redacted["target"]
    settings.reset(["HF_ENDPOINT"])

    monkeypatch.setattr(
        cli_mod,
        "build_sync_http_client",
        lambda _snap, timeout_s=12.0, proxy_override=None: _FakeClient(
            RuntimeError("proxy failed http://alice:supersecret@127.0.0.1:7890")
        ),
    )
    assert run_cli(["config", "test-proxy", "--json"], paths=ws) == 4
    probe_fail = json.loads(capsys.readouterr().out)
    assert probe_fail["ok"] is False and probe_fail["code"] == "PROXY_TEST_FAILED"
    assert "supersecret" not in probe_fail["message"]

    # --- 2. `models list-api`: missing key, invalid base URL, success, fetch failure ---
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert run_cli(["models", "list-api", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "API_KEY_MISSING"

    assert run_cli(["models", "list-api", "--base-url", "ftp://bad-host", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_BASE_URL"

    seen_api_calls: list[tuple[str, str]] = []

    def _fake_fetch_models(snap: Any, *, api_key_override: str = "", base_url_override: str = "") -> list[str]:
        seen_api_calls.append((snap.raw("API_KEY") or api_key_override, base_url_override))
        return ["deepseek-chat", "gpt-5.4"]

    monkeypatch.setattr(cli_mod, "fetch_available_models", _fake_fetch_models)
    # P1-03: saved API_KEY for provider A must NOT be sent to a different origin without explicit `--set API_KEY=...`.
    settings.save({"OPENAI_COMPATIBILITY_BASE_URL": "https://provider-a.example.com/v1", "API_KEY": "sk-saved-a"})
    assert (
        run_cli(
            ["models", "list-api", "--base-url", "https://provider-b.example.com/v1", "--json"],
            paths=ws,
        )
        == 2
    )
    cross_err = json.loads(capsys.readouterr().out)
    assert cross_err["ok"] is False and cross_err["code"] == "API_KEY_MISSING"
    assert seen_api_calls == []

    # P1-02: empty or invalid saved base URL must STILL block reusing saved API_KEY for an overridden base URL.
    ws.config_file.write_text(
        json.dumps({"OPENAI_COMPATIBILITY_BASE_URL": "ftp://invalid-url", "API_KEY": "sk-saved-bad"}),
        encoding="utf-8",
    )
    assert (
        run_cli(
            ["models", "list-api", "--base-url", "https://provider-b.example.com/v1", "--json"],
            paths=ws,
        )
        == 2
    )
    assert json.loads(capsys.readouterr().out)["code"] == "API_KEY_MISSING"
    assert seen_api_calls == []
    settings.reload()
    settings.save({"OPENAI_COMPATIBILITY_BASE_URL": "", "API_KEY": "sk-saved-empty"})
    assert (
        run_cli(
            ["models", "list-api", "--base-url", "https://provider-b.example.com/v1", "--json"],
            paths=ws,
        )
        == 2
    )
    assert json.loads(capsys.readouterr().out)["code"] == "API_KEY_MISSING"
    assert seen_api_calls == []

    # With explicit `--set API_KEY=...` cross-origin succeeds and redacts URL credentials in output.
    assert (
        run_cli(
            [
                "models",
                "list-api",
                "--base-url",
                "https://alice:urlsecret@api.example.com/v1",
                "--set",
                "API_KEY=sk-test-token",
                "--json",
            ],
            paths=ws,
        )
        == 0
    )
    api_out = json.loads(capsys.readouterr().out)
    assert api_out["ok"] is True and api_out["count"] == 2 and api_out["models"] == ["deepseek-chat", "gpt-5.4"]
    assert "sk-test-token" not in json.dumps(api_out)
    assert "urlsecret" not in json.dumps(api_out)
    assert "alice" not in json.dumps(api_out)
    assert "***@api.example.com" in api_out["base_url"]
    assert seen_api_calls == [("sk-test-token", "https://alice:urlsecret@api.example.com/v1")]
    settings.reset(["OPENAI_COMPATIBILITY_BASE_URL", "API_KEY"])

    # --- 3. `models check` & `models update`: dry-run, up-to-date, apply, custom/inflight/cancel guards ---
    target_spec = mu_mod.AsrModelTargetSpec(
        repo=mu_mod.DEFAULT_ASR_MODEL_REPO,
        revision="abcdef1234567890",
        model_file=mu_mod.DEFAULT_ASR_MODEL_FILE,
        mmproj_file=mu_mod.DEFAULT_ASR_MMPROJ_FILE,
        model_sha256="1" * 64,
        mmproj_sha256="2" * 64,
        model_bytes=1024,
        mmproj_bytes=512,
        source="hf_latest",
    )
    avail_state = {
        "state": "available",
        "is_custom": False,
        "update_available": True,
        "active_revision": "0000000",
        "active_summary": "当前：本地权重（可更新至 HF abcdef1）",
        "target_revision": target_spec.revision,
        "changed_files": ["model", "mmproj"],
        "download_bytes": 1536,
        "download_size_label": "1.5 KB",
        "message": "发现 HF 新版本 (abcdef1)",
    }
    monkeypatch.setattr(cli_mod, "check_asr_model_update", lambda *_a, **_kw: (dict(avail_state), target_spec))

    assert run_cli(["models", "check", "--json"], paths=ws) == 0
    chk = json.loads(capsys.readouterr().out)
    assert chk["ok"] is True and chk["update_available"] is True and chk["target_revision"] == target_spec.revision

    assert run_cli(["models", "update", "--dry-run", "--json"], paths=ws) == 0
    upd_dry = json.loads(capsys.readouterr().out)
    assert upd_dry["ok"] is True and upd_dry["dry_run"] is True and upd_dry["update_available"] is True

    def _fake_apply_update(
        _ws: Any,
        _snap: Any,
        _target: Any,
        *,
        cancel_event: Any = None,
        on_progress: Any = None,
        before_activate: Any = None,
        trial_loader: Any = None,
    ) -> dict[str, Any]:
        if on_progress is not None:
            on_progress(50.0, "下载中 50%")
        if before_activate is not None:
            before_activate()
        return {
            "updated": True,
            "already_up_to_date": False,
            "repo": target_spec.repo,
            "revision": target_spec.revision,
            "model_path": str(tmp_path / "m.gguf"),
            "mmproj_path": str(tmp_path / "p.gguf"),
            "matches_bundled": False,
            "message": "语音识别模型已更新至 abcdef1，下次任务自动生效",
        }

    monkeypatch.setattr(cli_mod, "apply_asr_model_update", _fake_apply_update)
    assert run_cli(["models", "update", "--json"], paths=ws) == 0
    upd_lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert any(ev.get("kind") == "progress" and ev.get("percent") == 50.0 for ev in upd_lines)
    assert upd_lines[-1]["kind"] == "summary" and upd_lines[-1]["ok"] is True and upd_lines[-1]["updated"] is True

    # Already up-to-date short-circuits cleanly without download.
    uptodate_state = {**avail_state, "state": "up_to_date", "update_available": False, "message": "当前已是推荐版本"}
    monkeypatch.setattr(cli_mod, "check_asr_model_update", lambda *_a, **_kw: (dict(uptodate_state), target_spec))
    assert run_cli(["models", "update", "--bundled", "--json"], paths=ws) == 0
    upd_noop = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert upd_noop[-1]["kind"] == "summary" and upd_noop[-1]["already_up_to_date"] is True

    # Custom ASR config is rejected with exit 2.
    monkeypatch.setattr(
        cli_mod,
        "check_asr_model_update",
        lambda *_a, **_kw: ({"is_custom": True, "update_available": False, "message": "custom"}, None),
    )
    assert run_cli(["models", "update", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "MODEL_CUSTOM_CONFIG"

    # Cancellation returns exit 130.
    monkeypatch.setattr(cli_mod, "check_asr_model_update", lambda *_a, **_kw: (dict(avail_state), target_spec))
    monkeypatch.setattr(
        cli_mod,
        "apply_asr_model_update",
        lambda *_a, **_kw: (_ for _ in ()).throw(JobCancelledError("cancelled")),
    )
    assert run_cli(["models", "update", "--json"], paths=ws) == 130
    assert json.loads(capsys.readouterr().out)["code"] == "CANCELLED"

    # --- 4. `jobs retry` & `jobs delete`: failed, export_failed, active/done guards, tmp cleanup ---
    video_a = tmp_path / "sample-a.mp4"
    video_a.write_bytes(b"fake-a")
    video_b = tmp_path / "sample-b.mp4"
    video_b.write_bytes(b"fake-b")
    video_c = tmp_path / "sample-c.mp4"
    video_c.write_bytes(b"fake-c")

    store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        j_ids, _, _ = store.submit_batch(
            [
                NewJobRequest(video_path=video_a, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp"),
                NewJobRequest(video_path=video_b, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp"),
                NewJobRequest(video_path=video_c, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp"),
            ]
        )
        jid_fail, jid_exp, jid_active = j_ids

        # Mark jid_fail as failed (and create a retained tmp dir to verify cleanup on delete).
        st1 = store.start_run(jid_fail)
        assert st1 is not None
        store.finish_run(jid_fail, str(st1["run_id"]), status="failed", error_code="PIPELINE_ERROR", error_message="boom")
        (ws.jobs_tmp_dir / jid_fail).mkdir(parents=True, exist_ok=True)
        (ws.jobs_tmp_dir / jid_fail / "audio.wav").write_bytes(b"tmp")

        # Mark jid_exp as export_failed with a valid committed generation archive.
        st2 = store.start_run(jid_exp)
        assert st2 is not None
        pub_exp = pub_mod.publish_job_outputs(
            ws,
            job_id=jid_exp,
            run_id=str(st2["run_id"]),
            video_path=video_b,
            target_srt_path=tmp_path / "sample-b.ja.srt",
            mode="ja_only",
            target_lang="简体中文",
            cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "はい"}],
            translations=None,
            run_log_path=None,
        )
        (tmp_path / "sample-b.ja.srt").unlink(missing_ok=True)
        store.finish_run(
            jid_exp,
            str(st2["run_id"]),
            status="export_failed",
            generation_dir=str(pub_exp.generation_dir),
            error_code="EXPORT_FAILED",
            error_message="disk full",
        )
    finally:
        store.close()

    # Inflight job blocks `models update` with exit 2.
    assert run_cli(["models", "update", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "JOBS_INFLIGHT"

    # Active job cannot be retried or deleted.
    assert run_cli(["jobs", "retry", jid_active, "--dry-run", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "JOB_ACTIVE"
    assert run_cli(["jobs", "delete", jid_active, "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "JOB_ACTIVE"

    # Pause jid_active so it remains an active (non-orphaned) job across CLI sessions.
    st_pause = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        st_pause.pause_all()
    finally:
        st_pause.close()

    # Dry-run on export_failed reports is_export_retry=True without mutating status.
    assert run_cli(["jobs", "retry", jid_exp, "--dry-run", "--json"], paths=ws) == 0
    retry_dry = json.loads(capsys.readouterr().out)
    assert retry_dry["ok"] is True and retry_dry["is_export_retry"] is True and retry_dry["previous_status"] == "export_failed"

    # Real retry on export_failed re-exports directly from committed archive without running ASR/FFmpeg.
    assert run_cli(["jobs", "retry", jid_exp, "--json"], paths=ws) == 0
    retry_exp_lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert retry_exp_lines[-1]["kind"] == "summary" and retry_exp_lines[-1]["ok"] is True
    assert (tmp_path / "sample-b.ja.srt").is_file()

    # Completed job cannot be retried (guides user to reexport/retranslate).
    assert run_cli(["jobs", "retry", jid_exp, "--dry-run", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "JOB_ALREADY_DONE"

    # Real retry on failed job runs cleanly via PipelineRunner and supports overrides.
    def _fake_retry_exec(self: Any, job_id: str, **kw: Any) -> runner_mod.JobRunResult:
        claimed = kw["claimed_job"]
        assert claimed["status"] == "running"
        self.store.finish_run(job_id, str(claimed["run_id"]), status="done", subtitle_cue_count=1, duration_s=0.2)
        return runner_mod.JobRunResult(
            job_id=job_id,
            run_id=str(claimed["run_id"]),
            status="done",
            srt_path=str(claimed["output_path"]),
            cue_count=1,
            duration_s=0.2,
        )

    monkeypatch.setattr(runner_mod.PipelineRunner, "execute_job", _fake_retry_exec)
    assert run_cli(["jobs", "retry", jid_fail, "--set", "SUBTITLE_STRIP_PUNCTUATION=1", "--json"], paths=ws) == 0
    retry_fail_lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert retry_fail_lines[-1]["kind"] == "summary" and retry_fail_lines[-1]["ok"] is True

    # `jobs delete`: argument validation, single delete + tmp cleanup, --finished bulk clear.
    assert run_cli(["jobs", "delete", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_ARGS"
    assert run_cli(["jobs", "delete", jid_fail, "--finished", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_ARGS"

    assert run_cli(["jobs", "delete", jid_fail, "--json"], paths=ws) == 0
    del_one = json.loads(capsys.readouterr().out)
    assert del_one["ok"] is True and del_one["deleted"] is True and del_one["job_id"] == jid_fail
    assert not (ws.jobs_tmp_dir / jid_fail).exists()

    # Deleting again reports JOB_DELETED.
    assert run_cli(["jobs", "delete", jid_fail, "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "JOB_DELETED"

    # Bulk clear removes jid_exp (done) while leaving jid_active (paused) untouched.
    assert run_cli(["jobs", "delete", "--finished", "--json"], paths=ws) == 0
    del_fin = json.loads(capsys.readouterr().out)
    assert del_fin["ok"] is True and del_fin["removed"] == [jid_exp] and del_fin["count"] == 1
    assert run_cli(["jobs", "show", jid_active, "--json"], paths=ws) == 0
    assert json.loads(capsys.readouterr().out)["job"]["status"] == "paused"

    # Silence unused import lint if AppError checked via monkeypatch error path.
    monkeypatch.setattr(
        cli_mod,
        "fetch_available_models",
        lambda *_a, **_kw: (_ for _ in ()).throw(AppError("MODELS_FETCH_FAILED", "HTTP 502")),
    )
    assert run_cli(["models", "list-api", "--json"], paths=ws) == 4
    assert json.loads(capsys.readouterr().out)["code"] == "MODELS_FETCH_FAILED"

    # Also verify `apply_asr_model_update` checks `before_activate` AFTER `ensure_llama_runtime` and BEFORE trial GPU load & manifest write (P2-01).
    call_order: list[str] = []
    fake_m = tmp_path / "staged-model.gguf"
    fake_p = tmp_path / "staged-mmproj.gguf"
    fake_m.write_bytes(b"m")
    fake_p.write_bytes(b"p")
    monkeypatch.setattr(mu_mod, "inspect_local_asr_pair", lambda *_a, **_kw: None)
    monkeypatch.setattr(mu_mod, "_download_and_stage_pair", lambda *_a, **_kw: (fake_m, fake_p))

    def _fake_ensure_rt(*_a: Any, **_kw: Any) -> Path:
        call_order.append("ensure_runtime")
        return tmp_path / "rt"

    monkeypatch.setattr(mu_mod, "ensure_llama_runtime", _fake_ensure_rt)
    monkeypatch.setattr(
        mu_mod,
        "write_active_asr_manifest",
        lambda *_a, **_kw: call_order.append("manifest"),
    )
    upd_res = mu_mod.apply_asr_model_update(
        ws,
        settings.current(),
        target_spec,
        before_activate=lambda: call_order.append("before_activate"),
        trial_loader=lambda *_a: call_order.append("trial_load"),
    )
    assert upd_res["updated"] is True
    assert call_order == ["ensure_runtime", "before_activate", "trial_load", "before_activate", "manifest"]

    # P2-01 mutex: holding `acquire_model_update_lock` blocks BOTH `models update` AND first-time `ensure_asr_model_pair`.
    monkeypatch.setattr(cli_mod, "check_asr_model_update", lambda *_a, **_kw: (dict(avail_state), target_spec))
    with mu_mod.acquire_model_update_lock(ws, timeout_s=0.2):
        assert run_cli(["models", "update", "--json"], paths=ws) == 2
        assert json.loads(capsys.readouterr().out)["code"] == "MODEL_UPDATE_IN_PROGRESS"
        with pytest.raises(AppError) as exc_first_lock:
            mu_mod.ensure_asr_model_pair(ws, settings.current())
        assert exc_first_lock.value.code == "MODEL_UPDATE_IN_PROGRESS"

    # Bundled dry-run missing-local wording says "内置推荐权重", not "HF 最新权重".
    bundled_state, _ = mu_mod.check_asr_model_update(ws, settings.current(), use_bundled=True)
    assert "内置推荐权重" in bundled_state["message"] and "HF 最新权重" not in bundled_state["message"]


def test_long_filename_short_temp_and_export_failed_cli_reexport_rescue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Issue #32: keep export sibling temp names short for 255-byte NAS limits and allow reexport rescue on export_failed."""
    import os
    from cli import run_cli
    from core import paths as paths_mod
    from core.paths import WorkspacePaths
    from core.store import JobStore, NewJobRequest
    from pipeline import publisher as pub_mod

    # 1. `write_srt_with_policy` uses a short ASCII sibling temp name (never appending suffixes to a 240-byte filename).
    long_stem = "あ" * 80  # 240 UTF-8 bytes; `<stem>.srt` is 244 UTF-8 bytes (legal on Linux/SMB 255-byte NAME_MAX).
    dest_srt = tmp_path / f"{long_stem}.srt"
    created_temp_names: list[str] = []
    real_os_open = os.open

    def _spy_os_open(path: Any, flags: int, mode: int = 0o777) -> int:
        p = Path(path)
        if p.parent == tmp_path and p.name.endswith(".tmp"):
            created_temp_names.append(p.name)
        return real_os_open(path, flags, mode)

    monkeypatch.setattr(os, "open", _spy_os_open)
    actual = pub_mod.write_srt_with_policy(
        b"1\n00:00:00,500 --> 00:00:01,500\nhello\n",
        dest_srt,
        on_exists="overwrite",
        run_id="recover",
    )
    assert actual == dest_srt.resolve()
    assert dest_srt.is_file()
    assert len(created_temp_names) == 1
    assert created_temp_names[0].startswith("javsub_srt_")
    assert not created_temp_names[0].startswith(".")
    assert len(created_temp_names[0].encode("utf-8")) <= 32

    # 2. `write_bytes_atomic` falls back to short `javsub_tmp_` prefix when target name > 200 UTF-8 bytes.
    atomic_target = tmp_path / f"{long_stem}.json"
    seen_prefixes: list[str] = []
    real_mkstemp = paths_mod.tempfile.mkstemp

    def _spy_mkstemp(*a: Any, **kw: Any) -> Any:
        seen_prefixes.append(str(kw.get("prefix", "")))
        return real_mkstemp(*a, **kw)

    monkeypatch.setattr(paths_mod.tempfile, "mkstemp", _spy_mkstemp)
    paths_mod.write_bytes_atomic(atomic_target, b"{}")
    assert atomic_target.read_bytes() == b"{}"
    assert seen_prefixes == ["javsub_tmp_"]

    # 3. CLI `jobs reexport` rescues an `export_failed` job into another directory and marks it `done`.
    ws = WorkspacePaths(tmp_path / "ws_rescue")
    ws.ensure_runtime_dirs()
    vid = tmp_path / "sample-a.mp4"
    vid.write_bytes(b"fake-video")
    rescue_dir = tmp_path / "rescue_out"
    rescue_dir.mkdir()

    store = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        jids, _, _ = store.submit_batch(
            [NewJobRequest(video_path=vid, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
        )
        jid = jids[0]
        started = store.start_run(jid)
        assert started is not None
        pub = pub_mod.publish_job_outputs(
            ws,
            job_id=jid,
            run_id=str(started["run_id"]),
            video_path=vid,
            target_srt_path=tmp_path / "sample-a.srt",
            mode="zh",
            target_lang="简体中文",
            cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "はい"}],
            translations=["好的"],
            run_log_path=None,
        )
        (tmp_path / "sample-a.srt").unlink(missing_ok=True)
        store.finish_run(
            jid,
            str(started["run_id"]),
            status="export_failed",
            generation_dir=str(pub.generation_dir),
            error_code="EXPORT_FAILED",
            error_message="path too long",
        )
    finally:
        store.close()

    assert run_cli(["jobs", "reexport", jid, "--output-dir", str(rescue_dir), "--json"], paths=ws) == 0
    rex = json.loads(capsys.readouterr().out)
    assert rex["ok"] is True and rex["recovered"] is True
    assert Path(rex["output_path"]).parent == rescue_dir.resolve()
    assert Path(rex["output_path"]).is_file()

    assert run_cli(["jobs", "show", jid, "--json"], paths=ws) == 0
    shown = json.loads(capsys.readouterr().out)["job"]
    assert shown["status"] == "done" and shown["archive_available"] is True
    assert Path(shown["output_path"]) == Path(rex["output_path"])

    # 4. P1-01: `export_failed` job created with `on_exists=skip` MUST NOT overwrite existing subtitle on reexport.
    vid_skip = tmp_path / "sample-skip.mp4"
    vid_skip.write_bytes(b"fake-skip")
    existing_srt = tmp_path / "sample-skip.srt"
    existing_srt.write_text("1\n00:00:00,500 --> 00:00:01,500\nORIGINAL_KEEP\n", encoding="utf-8")
    st_skip = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        s_ids, _, _ = st_skip.submit_batch(
            [
                NewJobRequest(
                    video_path=vid_skip,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="llamacpp",
                    on_exists="skip",
                )
            ]
        )
        jid_skip = s_ids[0]
        st_run = st_skip.start_run(jid_skip)
        assert st_run is not None
        pub_skip = pub_mod.publish_job_outputs(
            ws,
            job_id=jid_skip,
            run_id=str(st_run["run_id"]),
            video_path=vid_skip,
            target_srt_path=existing_srt,
            mode="zh",
            target_lang="简体中文",
            cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "はい"}],
            translations=["新译文"],
            run_log_path=None,
            on_exists="skip",
        )
        assert pub_skip.export_error
        st_skip.finish_run(
            jid_skip,
            str(st_run["run_id"]),
            status="export_failed",
            generation_dir=str(pub_skip.generation_dir),
            error_code="TARGET_EXISTS",
            error_message=pub_skip.export_error,
        )
    finally:
        st_skip.close()

    assert run_cli(["jobs", "reexport", jid_skip, "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "TARGET_EXISTS"
    assert "ORIGINAL_KEEP" in existing_srt.read_text(encoding="utf-8")

    # Explicit `--on-exists overwrite` IS allowed to overwrite and recover.
    assert run_cli(["jobs", "reexport", jid_skip, "--on-exists", "overwrite", "--json"], paths=ws) == 0
    rex_ow = json.loads(capsys.readouterr().out)
    assert rex_ow["ok"] is True and rex_ow["recovered"] is True
    assert "新译文" in existing_srt.read_text(encoding="utf-8")

    # 5. P1-02: `prepare_retry(..., expected_run_id=..., allow_done=False)` rejects concurrent recovery to `done`.
    st_race = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        r_ids, _, _ = st_race.submit_batch(
            [NewJobRequest(video_path=vid, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
        )
        jid_race = r_ids[0]
        r_start = st_race.start_run(jid_race)
        assert r_start is not None
        orig_rid = str(r_start["run_id"])
        st_race.finish_run(
            jid_race,
            orig_rid,
            status="export_failed",
            generation_dir=str(pub.generation_dir),
            error_code="EXPORT_FAILED",
            error_message="temp error",
        )
        recovered = st_race.mark_export_recovered(
            jid_race,
            orig_rid,
            mode="zh",
            output_dir=str(rescue_dir),
            output_srt_path=str(rescue_dir / "raced.srt"),
            subtitle_cue_count=1,
        )
        assert recovered is not None and recovered["status"] == "done"
        with pytest.raises(ValueError, match="已完成"):
            st_race.prepare_retry(
                jid_race,
                backend="llamacpp",
                target_lang="简体中文",
                max_workers=4,
                start_immediately=True,
                expected_run_id=orig_rid,
                allow_done=False,
            )
        after_race, _, _, _ = st_race.get_job(jid_race)
        assert after_race is not None and after_race["status"] == "done" and after_race["generation_dir"] == str(pub.generation_dir)

        # 6. P2-03: `jobs retry --dry-run` honors DB `explicit_output_srt` even when it equaled the original default name.
        srt_in = tmp_path / "sample-p203.ja.srt"
        srt_in.write_text("1\n00:00:00,500 --> 00:00:01,500\nテスト\n", encoding="utf-8")
        default_zh = (tmp_path / "sample-p203.zh.srt").resolve()
        p_ids, _, _ = st_race.submit_batch(
            [
                NewJobRequest(
                    video_path=srt_in,
                    output_dir="",
                    mode="zh",
                    target_lang="简体中文",
                    backend="llamacpp",
                    job_kind="srt",
                    explicit_output_srt=str(default_zh),
                )
            ]
        )
        jid_p203 = p_ids[0]
        p_start = st_race.start_run(jid_p203)
        assert p_start is not None
        st_race.finish_run(jid_p203, str(p_start["run_id"]), status="failed", error_code="PIPELINE_ERROR", error_message="err")
    finally:
        st_race.close()

    assert run_cli(["jobs", "retry", jid_p203, "--target-lang", "English", "--dry-run", "--json"], paths=ws) == 0
    dry_p203 = json.loads(capsys.readouterr().out)
    assert Path(dry_p203["output_path"]) == default_zh

    # 7. CLI `jobs reexport --output` rescuing `export_failed` clears stale original `output_dir`.
    stale_dir = tmp_path / "stale_orig_dir"
    stale_dir.mkdir()
    alt_out_file = tmp_path / "alt_rescue_dir" / "rescued-explicit.srt"
    alt_out_file.parent.mkdir()
    st_out = JobStore(ws.web_db_path, recover_interrupted=False)
    try:
        o_ids, _, _ = st_out.submit_batch(
            [NewJobRequest(video_path=vid, output_dir=str(stale_dir), mode="zh", target_lang="简体中文", backend="llamacpp")]
        )
        jid_out = o_ids[0]
        o_start = st_out.start_run(jid_out)
        assert o_start is not None
        st_out.finish_run(
            jid_out,
            str(o_start["run_id"]),
            status="export_failed",
            generation_dir=str(pub.generation_dir),
            error_code="EXPORT_FAILED",
            error_message="stale dir gone",
        )
    finally:
        st_out.close()

    assert run_cli(["jobs", "reexport", jid_out, "--output", str(alt_out_file), "--json"], paths=ws) == 0
    rex_out = json.loads(capsys.readouterr().out)
    assert rex_out["ok"] is True and rex_out["recovered"] is True and alt_out_file.is_file()
    assert run_cli(["jobs", "show", jid_out, "--json"], paths=ws) == 0
    shown_out = json.loads(capsys.readouterr().out)["job"]
    assert shown_out["status"] == "done" and shown_out["output_dir"] == "" and Path(shown_out["output_path"]) == alt_out_file.resolve()
