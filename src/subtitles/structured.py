"""Select translatable values without serializing unrelated JSON numbers or game commands."""

import csv
import io
import json
import re

from core.errors import AppError

_COMMON = {"text", "message", "dialogue", "dialog", "line", "content", "ja", "jp", "japanese",
           "source", "original", "本文", "日文", "日本語", "原文", "台詞", "セリフ", "テキスト"}
_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
_CONTROL = re.compile(
    r"(\\[A-Za-z]+(?:\[[^\]]*\])?|\\.|<[^<>\n]+>|\$\{[^{}]+\}|\{[^{}]+\}|"
    r"\[[A-Za-z_][\x20-\x5a\x5e-\x7e]*\]|%(?:\d+\$)?[-+0-9.]*[sdif]|%\d+|%%|[\r\n\t]+)"
)

_JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uff66-\uff9f]")
_ASSET = re.compile(  # A URL, an absolute path, a known file type or an identifier with underscores.
    r"[a-z][a-z0-9+.-]*://\S+|[a-z]:[\\/].*|\.{0,2}/[^\s。、！？!?「」『』]+|"
    r"[^\s。、！？!?「」『』]+\.(?:png|jpe?g|gif|bmp|webp|svg|psd|ico|ogg|mp3|wav|m4a|aac|flac|opus|mp4|webm|mkv|avi|mov|"
    r"txt|json|csv|xml|ya?ml|html?|css|js|lua|rb|py|rpy|ks|tjs|dll|exe|zip|pdf|ttf|otf|"
    r"dds|tga|tiff?|ktx2?|astc|pvr|dat|bin|bank|bnk|wem|acb|awb|at3|adx|usm|bik|ani|anm|atlas|plist|skel|spine|prefab|"
    r"asset|unity3d|bundle|pak|arc|xp3|rpgmvp|rpgmvm|rpgmvo|rvdata2?|rxdata|fbx|obj|gltf|glb|mat|shader|tmx|tsx|ini|cfg)|"
    r"[\w./:-]*\w_\w[\w./:-]*",
    re.I,
)


_EXTENSION = r"\.(?:[a-z][a-z0-9]{0,7}|[A-Z][A-Z0-9]{1,7}|7z|3ds)$"  # Any type, but not a name as in Mr.Smith.
_FOLDERS = set(
    "app assets asset audio bg bgm bgs cg chara characters character chr common content data effect effects event events "
    "face faces field fg font fonts game gfx graphics icon icons image images img map maps media movie movies music "
    "picture pictures portrait portraits res resource resources scenario scenarios scene scenes script scripts se sfx "
    "sound sounds sprite sprites src stage stages standing static story sys system texture textures tile tiles tilesets "
    "title ui video videos vo voice voices www".split()
)
_JA_FOLDERS = {"画像", "背景", "音声", "音楽", "効果音", "素材", "立ち絵", "立絵", "動画", "データ", "ボイス", "シナリオ",
               "スクリプト", "フォント", "アイコン", "イベント", "キャラ", "マップ", "テクスチャ", "リソース"}


def _relative_path(value):
    """Tell `assets/背景/朝` from `はい/いいえ`. A slash alone proves nothing, so a path needs a sign of its own."""
    if re.search(r'[。、\r\n\t<>|"*]|\\[A-Za-z](?:\[|[^\x00-\x7f])', value):
        return False  # Punctuation of a sentence, markup or a control code such as \\n and \\C[2].
    first, *rest = re.split(r"[/\\]+", value.rstrip("/\\"))
    if not rest:
        # Without a folder, an unknown extension counts only after a noun: 背景.xyz
        return bool(re.search(r"[^\s.]" + _EXTENSION, value)) and not re.search(r"[\sぁ-ゖ！？!?「」]", value)
    if re.search(r"\s", first):
        return False
    if re.search(_EXTENSION, rest[-1]):
        return True
    if re.search(r"[\s！？!?「」『』]", value):
        return False
    if re.search(r"[\w.)-]\\[ぁ-ヿ㐀-鿿]", value):
        return True  # No control code starts with a Japanese letter.
    # Capitals are usually words on screen: BGM/ボイス設定.
    if any(name.lower() in _FOLDERS and name != name.upper() for name in [first, *rest[:-1]]):
        return True
    if first in _JA_FOLDERS:
        return rest[-1][-1].isdecimal() or len(rest) > 1 and not _JA_FOLDERS.issuperset(rest)
    return bool(re.fullmatch(r"[a-z][a-z0-9-]*", first)) and (len(rest) > 1 or bool(re.search(r"[\d-]", first))) and (
        not re.search(r"[ぁ-ゖ]{3}|を", value))


def _dialogue(value):
    """Names such as `source` or `line` often hold paths and identifiers, so automatic selection looks at the value."""
    value = value.strip()
    return bool(_JAPANESE.search(value)) and not _ASSET.fullmatch(value) and not _relative_path(value)


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 存在同名字段")
    return obj


def _values(obj, key=None):
    if isinstance(obj, dict):
        for name, value in obj.items():
            yield from _values(value, name)
    elif isinstance(obj, list):
        for value in obj:
            yield from _values(value, key)
    elif isinstance(obj, str):
        yield key, obj


def read_table(ext, content, fields):
    names = {s.strip() for s in re.split("[,，]", fields) if s.strip()}
    try:
        if ext == ".json":
            obj = json.loads(content, object_pairs_hook=_unique)
            selected = {}
            seen = set()
            for i, (name, value) in enumerate(_values(obj)):
                seen.add(name)
                auto = (name is None or name.lower() in _COMMON) and _dialogue(value)
                if (name in names or "*" in names) if names else auto:
                    selected[i] = value
            if "*" not in names and names - seen:
                raise ValueError("没有匹配全部指定字段")
            layout = {"content": content}
        else:
            rows = list(csv.reader(io.StringIO(content, newline=""), strict=True))
            if not rows:
                raise ValueError("没有记录")
            header = [s.strip() for s in rows[0]]
            indexed = names and all(re.fullmatch(r"#[1-9]\d*", n) for n in names)
            if indexed:
                cols = sorted(int(n[1:]) - 1 for n in names)
                if cols[-1] >= len(header):
                    raise ValueError("列号超出范围")
            else:
                if any(header.count(name) != 1 for name in names):
                    raise ValueError("指定列名不存在或重复")
                cols = [i for i, h in enumerate(header) if (h in names if names else h.lower() in _COMMON)]
            selected = {(i, j): row[j] for i, row in enumerate(rows) if i or indexed
                        for j in cols if j < len(row) and (names or _dialogue(row[j]))}
            layout = {"rows": rows, "newline": "\r\n" if "\r\n" in content else "\n"}
    except (ValueError, csv.Error, RecursionError) as exc:
        raise AppError("INVALID_DOCUMENT", f"无法读取 {ext}，请检查格式和所选字段或列，修改选择后重新添加文件：{exc}") from exc

    parts = []
    cells = []
    for key, value in selected.items():
        if re.search(r"[\ud800-\udfff]", value):
            shown = value[:40].encode("utf-8", "backslashreplace").decode()
            raise AppError(
                "INVALID_DOCUMENT",
                f"所选文字含有不完整的 Unicode 字符，无法翻译和保存：{shown}。"
                "请在源文件中补全或删除这个 \\ud 开头的转义，再重新添加文件。",
            )
        fragments = _CONTROL.split(value)
        indexes = []
        for i in range(0, len(fragments), 2):
            if fragments[i].strip():
                indexes.append((i, len(parts)))
                parts.append(fragments[i])
        if indexes:
            cells.append((key, value, fragments, indexes))
    if not cells:
        hint = "" if names else "自动识别只取常见正文栏里的日文，跳过路径和标识符。"
        raise AppError("INVALID_DOCUMENT", f"未找到正文。{hint}请重新添加文件，并指定 JSON 字段名或 CSV 列名（无表头用 #1 等列号）。")
    return parts, {**layout, "cells": cells}


def write_table(layout, values, mode):
    replacements = {}
    for key, raw, fragments, indexes in layout["cells"]:
        parts = fragments.copy()
        for i, j in indexes:
            parts[i] = values[j]
        target = "".join(parts)
        if target == raw or mode == "ja_only":
            continue
        if mode == "bilingual":
            target = raw + "\n" + target
        replacements[tuple(key) if isinstance(key, list) else key] = target
    if layout["ext"] == ".json":
        # Skip keys while walking string literals in the same order as _values.
        content = layout["content"]
        index = -1

        def replace(match):
            nonlocal index
            if re.compile(r"\s*:").match(content, match.end()):
                return match[0]
            index += 1
            if index in replacements:
                return json.dumps(replacements[index], ensure_ascii=False)
            return match[0]

        return _STRING.sub(replace, content)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator=layout["newline"])
    for i, row in enumerate(layout["rows"]):
        writer.writerow(replacements.get((i, j), val) for j, val in enumerate(row))
    return buf.getvalue().encode("utf-8-sig")
