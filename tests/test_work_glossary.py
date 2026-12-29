"""Shared work glossaries: matching, storage, model-specific prompts and cache isolation."""

from __future__ import annotations

import struct
from collections.abc import Collection
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.errors import AppError
from core.paths import WorkspacePaths
from core.settings import ConfigSnapshot, SettingsManager
from core.works import (
    WorkGlossaryStore,
    export_work,
    match_work_terms,
    merge_work_terms,
    ocr_variants,
    parse_work_terms,
)
from llm import translator
from llm.prompt import (
    JAV_TERM_CANDIDATES,
    build_local_delimiter_messages,
    join_sakura_cue,
    preview_jav_candidates,
    resolve_glossary_entries,
    sakura_cue_lines,
    sakura_messages,
)

FRIEREN = "ヒンメル->辛美尔 #人名\nハイター->海塔 #人名\nシードラット->食籽鼠"
OFFICIAL_HEAD = "根据以下术语表（可以为空）：\n"
OFFICIAL_TAIL = "\n将下面的日文文本根据对应关系和备注翻译成中文："


# --- Text format, matching and merging ---------------------------------------


def test_glossary_text_accepts_comments_notes_and_three_separators() -> None:
    terms, errors = parse_work_terms(
        "\ufeff# 作品：示例\n\nヒンメル->辛美尔 #人名\nハイター → 海塔＃人名\nシードラット=>食籽鼠\nヒンメル->辛美尔 #人名\n"
    )
    assert [t.line for t in terms] == ["ヒンメル->辛美尔 #人名", "ハイター->海塔 #人名", "シードラット->食籽鼠"]
    assert errors == []
    assert parse_work_terms("") == ([], [])


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("ヒンメル 辛美尔", "第 1 行缺少「->」"),
        ("ヒンメル->", "第 1 行的原文或译名为空"),
        ("->辛美尔", "第 1 行的原文或译名为空"),
        ("# 注释\nあ->啊", "第 2 行的「あ」只有一个假名"),
        ("ア" * 61 + "->x", "第 1 行太长"),
        ("ヒンメル->辛美尔\nヒンメル->欣梅尔", "第 2 行与第 1 行的「ヒンメル」重复"),
    ],
)
def test_unusable_glossary_lines_are_reported_by_number(text: str, message: str) -> None:
    _, errors = parse_work_terms(text)
    assert len(errors) == 1 and errors[0].startswith(message)


@pytest.mark.parametrize(
    ("text", "hits"),
    [
        ("レイ、行くぞ", ["レイ"]),
        ("フレイムを撃て", []),
        ("MAILが来た", []),
        ("堀川が来た", ["堀川"]),
        ("堀川と堀が来た", ["堀", "堀川"]),
        ("特に関係ない", []),
    ],
)
def test_a_term_only_matches_as_its_own_word(text: str, hits: list[str]) -> None:
    terms, _ = parse_work_terms("レイ->零\n堀->堀\n堀川->堀川\nAI->人工智能")
    assert [t.source for t in match_work_terms(terms, text)] == hits


@pytest.mark.parametrize(
    ("text", "hits"),
    [
        ("『ネオヨシワラー", ["ネオヨシワラ"]),
        ("ネオヨシワラの夜", ["ネオヨシワラ"]),
        ("ネオヨシワラーズ", []),
        ("ロビーで待つ", []),
        ("ミリタリー", []),
        ("リター", []),
        ("コンピューター", ["コンピューター"]),
    ],
)
def test_ocr_long_vowel_marks_only_extend_long_names(text: str, hits: list[str]) -> None:
    raw = "ネオヨシワラ->新吉原\nロビ->罗比\nリタ->丽塔\nコンピューター->电脑"
    terms = parse_work_terms(raw)[0]
    variants = ocr_variants(terms)
    assert [(term.source, term.ocr) for term in variants] == [("ネオヨシワラー", True)]
    found = match_work_terms([*terms, *variants], text)
    assert [term.source.removesuffix("ー") if term.ocr else term.source for term in found] == hits
    assert not match_work_terms(parse_work_terms(raw)[0], "ネオヨシワラー")


def test_import_keeps_existing_names_unless_replacement_is_chosen() -> None:
    current = "# 主角\nヒンメル->辛美尔 #人名\n\nハイター->海塔"
    incoming = "ヒンメル->欣梅尔 #人名\nハイター->海塔\nフェルン->菲伦\n坏行"

    kept = merge_work_terms(current, incoming)
    assert kept["text"] == current + "\nフェルン->菲伦"
    assert [(r["source"], r["current"], r["same"]) for r in kept["rows"]] == [
        ("ヒンメル", "辛美尔 #人名", False),
        ("ハイター", "海塔", True),
        ("フェルン", "", False),
    ]
    assert len(kept["errors"]) == 1 and kept["errors"][0].startswith("第 4 行")

    replaced = merge_work_terms(current, incoming, ["ヒンメル"])
    assert replaced["text"] == current.replace("辛美尔", "欣梅尔") + "\nフェルン->菲伦"
    with pytest.raises(AppError, match="请先修正编辑框里的词表"):
        merge_work_terms("坏行", incoming)


def test_replacing_a_name_changes_every_copy_of_its_line_and_still_saves(tmp_path: Path) -> None:
    current = "# 第1季\nヒンメル->辛美尔 #人名\nハイター->海塔\n\n# 第2季\nヒンメル → 辛美尔 ＃人名\nヒンメル->辛美尔 #人名"
    assert merge_work_terms(current, "ヒンメル->欣梅尔 #人名")["text"] == current

    merged = merge_work_terms(current, "ヒンメル->欣梅尔 #人名", ["ヒンメル"])
    new_line = "ヒンメル->欣梅尔 #人名"
    assert merged["text"] == f"# 第1季\n{new_line}\nハイター->海塔\n\n# 第2季\n{new_line}\n{new_line}"
    saved = WorkGlossaryStore(_workspace(tmp_path)).create("葬送的芙莉莲", merged["text"])
    assert (saved["terms"], saved["count"], merged["errors"]) == (merged["text"], 2, [])


# --- Storage -----------------------------------------------------------------


def _workspace(root: Path) -> WorkspacePaths:
    ws = WorkspacePaths(root)
    ws.ensure_runtime_dirs()
    return ws


def test_store_persists_works_and_refuses_accidental_overwrites(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    work = WorkGlossaryStore(ws).create("..\\..\\CON  葬送", "")
    assert (work["name"], work["count"], work["terms"]) == ("..\\..\\CON 葬送", 0, "")
    # The title is data only. Nothing on disk is named after it.
    assert (ws.config_dir / "anime_glossaries.json").is_file()
    assert not [p for p in tmp_path.rglob("*") if "CON" in p.name or "葬送" in p.name]

    store = WorkGlossaryStore(ws)
    edited = store.update(work["id"], name="葬送的芙莉莲", terms=FRIEREN + "\n\n", revision=work["revision"])
    assert edited["count"] == 3 and edited["terms"] == FRIEREN
    other = store.create("堀与宫村", "堀->堀")

    refused = {
        "WORK_STALE": lambda: store.update(work["id"], name="旧窗口", terms="", revision=work["revision"]),
        "WORK_NAME_EXISTS": lambda: store.create(" 葬送的芙莉莲 "),
        "WORK_INVALID": lambda: store.update(work["id"], name="葬送的芙莉莲", terms="坏行", revision=edited["revision"]),
        "WORK_NOT_FOUND": lambda: store.get("nothing"),
    }
    for code, action in refused.items():
        with pytest.raises(AppError) as err:
            action()
        assert err.value.code == code
    with pytest.raises(AppError):
        store.delete(work["id"], revision=work["revision"])

    assert WorkGlossaryStore(ws).get(work["id"]) == edited
    store.delete(work["id"], revision=edited["revision"])
    assert [w["id"] for w in store.list_all()] == [other["id"]]


def test_a_damaged_glossary_file_is_never_overwritten(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    file = ws.config_dir / "anime_glossaries.json"
    for content in ("{broken", '{"schema": 99, "works": []}', '{"schema": 1, "works": [{"id": "a"}]}'):
        file.write_text(content, encoding="utf-8")
        store = WorkGlossaryStore(ws)
        for action in (store.list_all, lambda s=store: s.create("新作品")):
            with pytest.raises(AppError) as err:
                action()
            assert err.value.code == "WORKS_FILE_ERROR"
        assert file.read_text(encoding="utf-8") == content


def test_export_is_readable_never_overwrites_and_can_be_imported_again(tmp_path: Path) -> None:
    work = WorkGlossaryStore(_workspace(tmp_path / "ws")).create("a/b:c?", FRIEREN)
    first, second = export_work(work, tmp_path), export_work(work, tmp_path)
    assert first == tmp_path / f"作品词表-{work['id']}.txt" and second != first and second.parent == tmp_path
    text = first.read_text(encoding="utf-8")
    assert text == f"# 作品：a/b:c?\n{FRIEREN}\n" == second.read_text(encoding="utf-8")
    assert merge_work_terms("", text)["text"] == FRIEREN


# --- Prompt ------------------------------------------------------------------


def test_prompt_follows_the_official_template_with_only_the_matching_terms() -> None:
    terms, _ = parse_work_terms(FRIEREN)
    assert sakura_messages(["ヒンメルなら", "そうする"], terms) == [
        {"role": "user", "content": f"{OFFICIAL_HEAD}ヒンメル->辛美尔 #人名{OFFICIAL_TAIL}ヒンメルなら\nそうする"}
    ]
    without_table = [{"role": "user", "content": "将下面的日文文本翻译成中文：\nはい"}]
    assert sakura_messages(["はい"], terms) == sakura_messages(["はい"]) == without_table


@pytest.mark.parametrize(
    ("text", "lines", "joined"),
    [
        ("— 行こう\n— うん", ["行こう", "うん"], "— 甲\n— 乙"),
        ("- 行こう\n- うん", ["行こう", "うん"], "— 甲\n— 乙"),
        ("― 長い話を\n続ける\n― うん", ["長い話を 続ける", "うん"], "— 甲\n— 乙"),
        ("これは普通の\n折り返し", ["これは普通の 折り返し"], "甲"),
        ("— 一人だけ", ["— 一人だけ"], "甲"),
    ],
)
def test_only_two_speaker_cues_use_more_than_one_line(text: str, lines: list[str], joined: str) -> None:
    assert sakura_cue_lines(text) == lines
    assert join_sakura_cue(["甲", "乙"][: len(lines)]) == joined


# --- Translation with a fake model -------------------------------------------


def write_gguf(path: Path, name: bytes = b"Sakura-14B-Qwen3", version: bytes = b"v2.0beta1") -> Path:
    raw = struct.pack("<4sIQQ", b"GGUF", 3, 0, 2)
    for key, value in ((b"general.name", name), (b"general.version", version)):
        raw += struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(value)) + value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return path


class FakeModel:
    """A translator whose model replies come from `reply(prompt, lines)`; every request is recorded."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch, *, sakura: bool = True) -> None:
        ws = _workspace(root)
        model = write_gguf(ws.models_dir / "local" / "model.gguf", *(() if sakura else (b"Hy-MT3", b"1")))
        self.snapshot: ConfigSnapshot = SettingsManager(ws).save({"LOCAL_TRANSLATION_GGUF_PATH": str(model)})
        self.engine = translator.SubtitleTranslator(ws, gpu=translator.GpuCoordinator())
        self.prompts: list[str] = []
        self.server_starts: list[ConfigSnapshot] = []
        self.server_stops = 0
        self.reply: Any = lambda _prompt, lines: "\n".join(f"译文{len(line)}" for line in lines)
        endpoint = SimpleNamespace(
            model_path=model, base_url="fake", plan=SimpleNamespace(parallel=1, ctx_per_slot=2048)
        )

        def ensure_running(snapshot: ConfigSnapshot, **_kwargs: Any) -> Any:
            self.server_starts.append(snapshot)
            return endpoint

        def shutdown(*_args: Any, **_kwargs: Any) -> bool:
            self.server_stops += 1
            return True

        def chat(_url: str, messages: list[dict[str, str]], **_kwargs: Any) -> str:
            assert len(messages) == 1
            prompt = messages[0]["content"]
            self.prompts.append(prompt)
            return self.reply(prompt, self.lines(prompt))

        monkeypatch.setattr(self.engine.local_server, "ensure_running", ensure_running)
        monkeypatch.setattr(self.engine.local_server, "shutdown", shutdown)
        monkeypatch.setattr(translator, "call_llamacpp_chat", chat)

    @staticmethod
    def lines(prompt: str) -> list[str]:
        return prompt.split("翻译成中文：", 1)[-1].lstrip("\n").split("\n")

    @staticmethod
    def terms(prompt: str) -> list[str]:
        """Source words of the glossary sent with this request."""
        if not prompt.startswith(OFFICIAL_HEAD):
            return []
        return [ln.split("->")[0] for ln in prompt[len(OFFICIAL_HEAD) :].split(OFFICIAL_TAIL)[0].split("\n")]

    def translate(
        self, texts: list[str], work_terms: str = "", ocr_cues: Collection[int] = (), **overrides: str
    ) -> list[str]:
        self.prompts.clear()
        cues = [{"id": i, "text": text} for i, text in enumerate(texts)]
        return self.engine.translate_cues(cues, self.snapshot.with_overrides(**overrides), work_terms=work_terms, ocr_cues=ocr_cues)


def test_batch_halves_single_and_repair_requests_share_the_same_term_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = FakeModel(tmp_path, monkeypatch)
    zh = {
        "ヒンメル様は村を守った": "辛美尔大人守护了村子",
        "必死に戦った": "拼命战斗过",
        "ハイターが来た": "海塔来了",
        "目立ちたがり屋のヒンメルが悪い": "是爱出风头的辛美尔不好",
    }

    def reply(_prompt: str, lines: list[str]) -> str:
        # The full batch and its second half come back misaligned; one name first keeps its kana.
        if len(lines) == 4 or lines == list(zh)[2:]:
            return "合并成了一行"
        if lines == ["ハイターが来た"] and sum(FakeModel.lines(p) == lines for p in model.prompts) == 1:
            return "ハイター来了"
        return "\n".join(zh[line] for line in lines)

    model.reply = reply
    assert model.translate(list(zh), FRIEREN) == list(zh.values())
    assert [(len(model.lines(p)), model.terms(p)) for p in model.prompts] == [
        (4, ["ヒンメル", "ハイター"]),
        (2, ["ヒンメル"]),
        (2, ["ヒンメル", "ハイター"]),
        (1, ["ハイター"]),
        (1, ["ヒンメル"]),
        (1, ["ハイター"]),  # repair of the cue that kept kana
    ]
    assert not any("シードラット" in p for p in model.prompts)


def test_line_wraps_do_not_split_a_batch_and_two_speakers_stay_paired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = FakeModel(tmp_path, monkeypatch)
    zh = {"これは普通の 折り返し": "这只是普通换行", "行こう": "走吧", "うん、ヒンメル": "嗯，辛美尔", "分かった": "明白了"}
    model.reply = lambda _prompt, lines: "\n".join(zh[line] for line in lines)
    texts = ["これは普通の\n折り返し", "— 行こう\n— うん、ヒンメル", "分かった"]
    expected = ["这只是普通换行", "— 走吧\n— 嗯，辛美尔", "明白了"]
    assert model.translate(texts, FRIEREN) == expected
    assert [model.lines(p) for p in model.prompts] == [list(zh)]

    # A misaligned reply only retries smaller pieces, and the pair is put together again afterwards.
    model.reply = lambda _prompt, lines: "一行" if len(lines) == 4 else "\n".join(zh[line] for line in lines)
    assert model.translate(texts, "うん->嗯\n" + FRIEREN) == expected
    assert [model.lines(p) for p in model.prompts] == [list(zh), list(zh)[:2], list(zh)[2:]]


def test_an_unusable_single_line_fails_clearly_after_three_tries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = FakeModel(tmp_path, monkeypatch)
    model.reply = lambda _prompt, _lines: "两行\n译文"
    with pytest.raises(AppError, match="第 1 条字幕多次重试") as err:
        model.translate(["ヒンメル"], FRIEREN)
    assert err.value.code == "TRANSLATION_FAILED" and len(model.prompts) == 3


def test_cache_follows_the_terms_used_by_this_film(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = FakeModel(tmp_path, monkeypatch)
    model.reply = lambda prompt, _lines: "欣梅尔来了" if "欣梅尔" in prompt else "辛美尔来了" if "辛美尔" in prompt else "他来了"
    film = ["ヒンメルが来た"]
    assert model.translate(film) == ["他来了"] and model.prompts
    assert model.translate(film, FRIEREN) == ["辛美尔来了"] and model.prompts
    assert model.translate(film, FRIEREN.replace("辛美尔", "欣梅尔")) == ["欣梅尔来了"] and model.prompts

    # Going back, or editing a term this film never uses, reuses the stored result.
    for terms, expected in (
        ("", "他来了"),
        (FRIEREN, "辛美尔来了"),
        (FRIEREN + "\nフェルン->菲伦", "辛美尔来了"),
        ("# 换了顺序和注释\nハイター->海塔\nヒンメル->辛美尔 #人名", "辛美尔来了"),
    ):
        assert model.translate(film, terms) == [expected]
        assert model.prompts == []
    # A changed note is a changed instruction.
    assert model.translate(film, "ヒンメル->辛美尔 #勇者") == ["辛美尔来了"] and model.prompts


@pytest.mark.parametrize("sakura", [True, False])
def test_only_recognised_lines_accept_a_trailing_long_vowel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sakura: bool
) -> None:
    model = FakeModel(tmp_path, monkeypatch, sakura=sakura)
    model.reply = lambda prompt, _: "新吉原。" if "新吉原" in prompt else "店。"
    film, terms = ["ネオヨシワラーは店だ。", "『ネオヨシワラーで会う。", "ネオヨシワラだ。"], "ネオヨシワラ->新吉原"
    # Without a source record nothing is guessed: only the exact name matches.
    model.reply = lambda prompt, lines: "\n".join("新吉原" for _ in lines) if sakura else "\n###\n".join(["新吉原"] * 3)
    model.translate(film, terms)
    [prompt] = model.prompts
    assert "ネオヨシワラー->" not in prompt and "ネオヨシワラー 翻译成" not in prompt

    # The second line came from OCR. It gets its own request, and the cached exact version is not reused.
    model.reply = lambda prompt, _: "新吉原。" if "新吉原" in prompt else "店。"
    assert model.translate(film, terms, ocr_cues={1}) == ["店。", "新吉原。", "新吉原。"]
    assert ["新吉原" in p for p in model.prompts] == [False, True, True]
    assert model.translate(film, terms, ocr_cues={1}) == ["店。", "新吉原。", "新吉原。"] and not model.prompts
    # The same words with another source are another request.
    assert model.translate(film, terms, ocr_cues={0}) == ["新吉原。", "店。", "新吉原。"] and model.prompts


@pytest.mark.parametrize("sakura", [True, False])
def test_a_written_long_vowel_name_wins_over_the_derived_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sakura: bool
) -> None:
    model = FakeModel(tmp_path, monkeypatch, sakura=sakura)
    model.reply = lambda prompt, _: "别馆。" if "别馆" in prompt else "新吉原。"
    film = ["ネオヨシワラーで会う。"]
    assert model.translate(film, "ネオヨシワラ->新吉原\nネオヨシワラー->别馆", ocr_cues={0}) == ["别馆。"]
    assert "新吉原" not in model.prompts[0]
    if not sakura:  # Sakura never sees the global glossary.
        overrides = {"TRANSLATION_CUSTOM_GLOSSARY": "ネオヨシワラー->别馆"}
        assert model.translate(film, "ネオヨシワラ->新吉原", ocr_cues={0}, **overrides) == ["别馆。"]
        assert "新吉原" not in model.prompts[0]


def test_jav_settings_never_reach_sakura(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = FakeModel(tmp_path, monkeypatch)
    film = ["やめてよ", "チンポの話", "ヒンメルが来た"]
    first = model.translate(film, FRIEREN)
    [prompt] = model.prompts
    assert prompt == f"{OFFICIAL_HEAD}ヒンメル->辛美尔 #人名{OFFICIAL_TAIL}" + "\n".join(film)
    jav = {
        "TRANSLATION_STYLE": translator.SPICY_STYLE_PROMPT,
        "TRANSLATION_CUSTOM_GLOSSARY": "ヒンメル->别的名字",
        "TRANSLATION_TERM_MALE": "鸡巴",
        "TRANSLATION_TERM_FEMALE": "",
        "LOCAL_STOP_PHRASE_GUARD": "0",
        "LOCAL_SPICY_FALLBACK": "0",
    }
    assert model.translate(film, FRIEREN, **jav) == first and model.prompts == []


def test_hymt_work_overrides_global_and_hints_and_separates_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = FakeModel(tmp_path, monkeypatch, sakura=False)
    model.reply = lambda prompt, _: "请停下" if "请停下" in prompt else "住手"
    text = ["やめて"]
    assert model.translate(text) == ["住手"]
    assert model.translate(text, FRIEREN) == ["住手"] and not model.prompts
    assert model.translate(text, "やめて->请停下 #台词") == ["请停下"]
    [prompt] = model.prompts
    assert "住手" not in prompt and "#台词" not in prompt
    assert model.translate(text, "やめて->请停下 #别的说明") == ["请停下"] and not model.prompts
    assert model.translate(text) == ["住手"] and not model.prompts


def test_hymt_work_overrides_default_without_replacing_the_other_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = FakeModel(tmp_path, monkeypatch, sakura=False)
    model.reply = lambda *_: "指定词和默认词"
    model.translate(["チンポとちんちん"], "チンポ->指定词", TRANSLATION_TERM_MALE="默认词")
    [prompt] = model.prompts
    assert "チンポ 翻译成 指定词" in prompt and "ちんちん 翻译成 默认词" in prompt
    assert "チンポ 翻译成 默认词" not in prompt


def test_hymt_fallback_and_repair_limit_work_terms_to_the_current_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = FakeModel(tmp_path, monkeypatch, sakura=False)
    replies = iter(["没有分隔符", "旧译名", "海塔来了", "辛美尔来了"])
    model.reply = lambda *_: next(replies)
    assert model.translate(["ヒンメルだ", "ハイターだ"], FRIEREN) == ["辛美尔来了", "海塔来了"]
    assert [("辛美尔" in p, "海塔" in p) for p in model.prompts] == [
        (True, True), (True, False), (False, True), (True, False)
    ]


def test_hymt_work_matches_only_complete_names_in_prompts_and_repairs() -> None:
    from llm.prompt import GlossaryEntry, build_local_single_messages, check_cue_issues

    entries = [
        GlossaryEntry("リタ", "丽塔", is_work=True),
        GlossaryEntry("リタ=コスタ", "丽塔·科斯塔", is_work=True),
        GlossaryEntry("コスタ", "旧姓"),
    ]
    cues = [{"text": "リタ=コスタが来た。"}, {"text": "ミリタリーボール"}]
    for i, expected in enumerate(("丽塔·科斯塔来了。", "军事舞会")):
        msg = build_local_single_messages(cues, i, target_lang="简体中文", glossary_entries=entries)
        assert ("丽塔" in msg[0]["content"]) == (i == 0)
        assert "旧姓" not in msg[0]["content"]
        assert not check_cue_issues(cues[i]["text"], expected, target_lang="简体中文", glossary_entries=entries)
    assert "glossary" in check_cue_issues("リタが来た", "她来了", target_lang="简体中文", glossary_entries=entries)


# --- Name drafts and JAV candidates ------------------------------------------


def test_name_drafts_use_only_the_local_sakura_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = FakeModel(tmp_path / "anime", monkeypatch)
    names = [f"ナマエ{chr(ord('ア') + i)}" for i in range(14)]
    model.reply = lambda _prompt, lines: "\n".join(f"名字{line[-1]}" for line in lines)
    assert model.engine.suggest_names(names, model.snapshot) == [f"名字{name[-1]}" for name in names]
    assert [len(model.lines(p)) for p in model.prompts] == [12, 2]
    assert model.server_starts[0].raw("LLAMACPP_AUTO_DOWNLOAD") == "0" and model.server_stops == 1

    def missing_runtime(*_args: Any, **_kwargs: Any) -> Any:
        raise AppError("RUNTIME_MISSING", "missing_dir")

    monkeypatch.setattr(model.engine.local_server, "ensure_running", missing_runtime)
    with pytest.raises(AppError, match="不会自动下载"):
        model.engine.suggest_names(["ヒンメル"], model.snapshot)

    jav = FakeModel(tmp_path / "jav", monkeypatch, sakura=False)
    with pytest.raises(AppError, match="Sakura"):
        jav.engine.suggest_names(["ヒンメル"], jav.snapshot)
    assert jav.server_starts == []


def test_jav_candidates_match_inside_a_line_as_their_risk_note_says() -> None:
    polite = JAV_TERM_CANDIDATES[0]
    entries = resolve_glossary_entries(f"{polite['source']}->{polite['target']}", target_lang="简体中文")
    line = {"id": 0, "text": polite["source"] + "だろ"}
    [message] = build_local_delimiter_messages([line], [0], glossary_entries=entries)
    assert polite["target"] in message["content"]
    assert "按片段匹配" in polite["risk"] and "だろ" in polite["risk"]


def test_jav_candidates_are_opt_in_and_never_outrank_the_user() -> None:
    def merged(custom: str) -> dict[str, str]:
        entries = resolve_glossary_entries(custom, target_lang="简体中文", term_male="肉棒", term_female="小穴")
        return {e.source: e.target for e in entries}

    sources = {c["source"] for c in JAV_TERM_CANDIDATES}
    assert 0 < len(sources) <= 6 and all(c["target"] and c["reason"] and c["risk"] for c in JAV_TERM_CANDIDATES)
    assert not sources & set(merged(""))  # off by default
    assert not sources & set(translator._STOP_PHRASES)  # whole-line guards stay whole-line

    mine = "SNS-社群\n舐めさせて-让我舔"
    current = {row["source"]: row["current"] for row in preview_jav_candidates(mine)}
    assert current["SNS"] == "SNS -> 社群" and current["舐めさせてください"] == "舐めさせて -> 让我舔"
    assert current["すごい匂い"] == ""
    appended = mine + "".join(f"\n{c['source']}->{c['target']}" for c in JAV_TERM_CANDIDATES)
    assert merged(appended)["SNS"] == "社群" and merged(appended)["すごい匂い"] == "味道好重"
    assert merged("チンポ-鸡巴")["チンポ"] == "鸡巴"  # custom beats the built-in body terms too
