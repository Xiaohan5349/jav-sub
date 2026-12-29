"""Per-work glossaries: readable text, matching, merging and local storage."""

from __future__ import annotations

import itertools
import json
import re
import threading
import time
import uuid
from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.errors import AppError
from core.paths import WorkspaceInstanceLock, WorkspacePaths, write_json_atomic

WORKS_SCHEMA = 1
MAX_WORKS = 300
MAX_WORK_TERMS = 1000
MAX_NAME_CHARS = 60
MAX_TERM_CHARS = 60

_SEPARATOR_RE = re.compile(r"->|=>|→")
_NOTE_RE = re.compile(r"\s*[#＃]\s*")
_KATAKANA = "ァ-ヺー-ヿ\uff66-\uff9f"
_KATAKANA_RE = re.compile(f"[{_KATAKANA}]")
_LATIN_RE = re.compile(r"[A-Za-zＡ-Ｚａ-ｚ]")
_SINGLE_KANA_RE = re.compile(r"[ぁ-ゖァ-ヺー\uff66-\uff9f]")


@dataclass(frozen=True)
class WorkTerm:
    source: str
    target: str
    note: str = ""
    ocr: bool = False  # Derived, and only valid for text recognised by OCR.

    @property
    def wording(self) -> str:
        return self.target + (f" #{self.note}" if self.note else "")

    @property
    def line(self) -> str:
        return f"{self.source}->{self.wording}"


def parse_work_terms(raw: str) -> tuple[list[WorkTerm], list[str]]:
    """Read `原文->译文 #说明` lines. Returns the terms and one message per unusable line."""
    terms: list[WorkTerm] = []
    errors: list[str] = []
    seen: dict[str, tuple[int, WorkTerm]] = {}
    for number, raw_line in enumerate(str(raw or "").splitlines(), start=1):
        line = raw_line.strip().lstrip("\ufeff")
        if not line or line.startswith(("#", "＃")):
            continue
        sep = _SEPARATOR_RE.search(line)
        if sep is None:
            errors.append(f"第 {number} 行缺少「->」：{line[:30]}")
            continue
        source = line[: sep.start()].strip()
        target, *rest = _NOTE_RE.split(line[sep.end() :].strip(), maxsplit=1)
        term = WorkTerm(source, target.strip(), rest[0].strip() if rest else "")
        if not term.source or not term.target:
            errors.append(f"第 {number} 行的原文或译名为空：{line[:30]}")
        elif max(len(term.source), len(term.target), len(term.note)) > MAX_TERM_CHARS:
            errors.append(f"第 {number} 行太长，原文、译名和说明各限 {MAX_TERM_CHARS} 字：{line[:30]}")
        elif _SINGLE_KANA_RE.fullmatch(term.source):
            errors.append(f"第 {number} 行的「{term.source}」只有一个假名，会命中大量普通句子")
        elif term.source not in seen:
            seen[term.source] = (number, term)
            terms.append(term)
        elif seen[term.source][1] != term:
            errors.append(f"第 {number} 行与第 {seen[term.source][0]} 行的「{term.source}」重复，且译名或说明不同")
    if len(terms) > MAX_WORK_TERMS:
        errors.append(f"一份词表最多 {MAX_WORK_TERMS} 条，目前有 {len(terms)} 条")
    return terms, errors


def work_source_pattern(source: str) -> re.Pattern[str]:
    # Katakana and Latin words are matched whole: レイ must not hit フレイム.
    before = after = ""
    for chars, char_re in ((_KATAKANA, _KATAKANA_RE), ("A-Za-zＡ-Ｚａ-ｚ", _LATIN_RE)):
        if char_re.match(source[0]):
            before = f"(?<![{chars}])"
        if char_re.match(source[-1]):
            after = f"(?![{chars}])"
    return re.compile(before + re.escape(source) + after)


def match_work_terms(terms: Iterable[WorkTerm], text: str) -> list[WorkTerm]:
    """Return the terms occurring in `text` in table order. A longer name hides shorter ones inside it."""
    table = list(terms)
    masked = text
    hits: set[str] = set()
    for term in sorted(table, key=lambda t: len(t.source), reverse=True):
        if term.source not in masked:
            continue
        masked, count = work_source_pattern(term.source).subn("\n", masked)
        if count:
            hits.add(term.source)
    return [term for term in table if term.source in hits]


def ocr_variants(terms: Collection[WorkTerm]) -> list[WorkTerm]:
    """Return each long katakana name with one trailing long-vowel mark, which OCR reads from closing brackets.

    The recognised text is not touched. Short names stay exact: a name like ロビ must not match ロビー.
    """
    known = {term.source for term in terms}
    return [
        WorkTerm(term.source + "ー", term.target, term.note, ocr=True)
        for term in terms
        if re.fullmatch(f"[{_KATAKANA}・=＝]{{4,}}", term.source)
        and not term.source.endswith("ー")
        and term.source + "ー" not in known
    ]


def merge_work_terms(current: str, incoming: str, replace: Collection[str] = ()) -> dict[str, Any]:
    """Preview or build a merge. Existing entries win unless their source is listed in `replace`."""
    kept, current_errors = parse_work_terms(current)
    if current_errors:
        raise AppError("WORK_INVALID", "请先修正编辑框里的词表：" + current_errors[0])
    known = {term.source: term for term in kept}
    new_terms, errors = parse_work_terms(incoming)
    lines = str(current or "").splitlines()
    rows: list[dict[str, Any]] = []
    for term in new_terms:
        old = known.get(term.source)
        rows.append(
            {
                "source": term.source,
                "target": term.target,
                "note": term.note,
                "current": old.wording if old else "",
                "same": bool(old == term),
            }
        )
        if old is None:
            lines.append(term.line)
        elif old != term and term.source in replace:
            # The same line may be there more than once. One left behind would conflict on saving.
            for index, line in enumerate(lines):
                parsed, _ = parse_work_terms(line)
                if parsed and parsed[0].source == term.source:
                    lines[index] = term.line
    return {"text": "\n".join(lines).strip("\n"), "rows": rows, "errors": errors}


def export_work(work: dict[str, Any], folder: Path) -> Path:
    """Write a readable copy into a user-picked folder, named by id because titles are free text."""
    names = (f"作品词表-{work['id']}{f'-{n}' if n > 1 else ''}.txt" for n in itertools.count(1))
    path = next(folder / name for name in names if not (folder / name).exists())
    try:
        with path.open("x", encoding="utf-8", newline="\n") as fh:
            fh.write(f"# 作品：{work['name']}\n{work['terms']}\n")
    except OSError as exc:
        raise AppError("WORKS_FILE_ERROR", f"词表没有导出：{exc.strerror or exc}") from exc
    return path


class WorkGlossaryStore:
    """Named glossaries in one local JSON file. Names are data only and never become a path."""

    def __init__(self, paths: WorkspacePaths) -> None:
        self._paths = paths
        self._file = paths.config_dir / "anime_glossaries.json"
        self._lock = threading.RLock()

    def list_all(self) -> list[dict[str, Any]]:
        with self._lock:
            works = self._load()
        return sorted((self._view(w) for w in works), key=lambda w: w["name"].casefold())

    def get(self, work_id: str) -> dict[str, Any]:
        with self._lock:
            return self._view(self._find(self._load(), work_id))

    def create(self, name: str, terms: str = "") -> dict[str, Any]:
        with self._editing() as works:
            if len(works) >= MAX_WORKS:
                raise AppError("WORK_INVALID", f"最多保存 {MAX_WORKS} 部作品，请先删除不用的词表。")
            work = {
                "id": uuid.uuid4().hex[:12],
                "name": self._clean_name(works, name),
                "terms": self._clean_terms(terms),
                "revision": 1,
                "updated_at": time.time(),
            }
            works.append(work)
        return self._view(work)

    def update(self, work_id: str, *, name: str, terms: str, revision: int) -> dict[str, Any]:
        with self._editing() as works:
            work = self._find(works, work_id, revision)
            work.update(
                name=self._clean_name(works, name, work_id),
                terms=self._clean_terms(terms),
                revision=work["revision"] + 1,
                updated_at=time.time(),
            )
        return self._view(work)

    def delete(self, work_id: str, *, revision: int) -> None:
        with self._editing() as works:
            works.remove(self._find(works, work_id, revision))

    @contextmanager
    def _editing(self) -> Iterator[list[dict[str, Any]]]:
        try:
            with self._lock, WorkspaceInstanceLock(self._paths).gate_lock(timeout_s=2.0):
                works = self._load()
                yield works
                write_json_atomic(self._file, {"schema": WORKS_SCHEMA, "works": works})
        except AppError:
            raise
        except RuntimeError as exc:
            raise AppError("WORKS_BUSY", str(exc)) from exc
        except OSError as exc:
            raise AppError("WORKS_FILE_ERROR", f"作品词表没有保存成功：{exc.strerror or exc}") from exc

    def _load(self) -> list[dict[str, Any]]:
        if not self._file.exists():
            return []
        try:
            data = json.loads(self._file.read_text(encoding="utf-8"))
            if data["schema"] != WORKS_SCHEMA:
                raise ValueError("unknown schema")
            return [
                {
                    "id": str(w["id"]),
                    "name": str(w["name"]),
                    "terms": str(w["terms"]),
                    "revision": int(w["revision"]),
                    "updated_at": float(w["updated_at"]),
                }
                for w in data["works"]
            ]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise AppError(
                "WORKS_FILE_ERROR",
                "作品词表文件 config/anime_glossaries.json 无法读取，已停止读写以免覆盖。请修复或移走该文件后重试。",
            ) from exc

    @staticmethod
    def _find(works: list[dict[str, Any]], work_id: str, revision: int | None = None) -> dict[str, Any]:
        for work in works:
            if work["id"] == work_id:
                if revision is not None and work["revision"] != revision:
                    raise AppError("WORK_STALE", "这份词表已在别处改过，本次没有保存。请重新打开，确认内容后再改。")
                return work
        raise AppError("WORK_NOT_FOUND", "找不到这份作品词表，可能已被删除。请重新选择作品。")

    @staticmethod
    def _clean_name(works: list[dict[str, Any]], raw: str, own_id: str = "") -> str:
        name = " ".join(str(raw or "").split())
        if not name or len(name) > MAX_NAME_CHARS:
            raise AppError("WORK_INVALID", f"作品名不能为空，且不超过 {MAX_NAME_CHARS} 字。")
        if any(w["id"] != own_id and w["name"].casefold() == name.casefold() for w in works):
            raise AppError("WORK_NAME_EXISTS", f"已有名为「{name}」的作品，请换个名字，或直接编辑那份词表。")
        return name

    @staticmethod
    def _clean_terms(raw: str) -> str:
        text = "\n".join(line.rstrip() for line in str(raw or "").splitlines()).strip("\n")
        _, errors = parse_work_terms(text)
        if errors:
            more = f"（另有 {len(errors) - 1} 处）" if len(errors) > 1 else ""
            raise AppError("WORK_INVALID", errors[0] + more)
        return text

    @staticmethod
    def _view(work: dict[str, Any]) -> dict[str, Any]:
        return {**work, "count": len(parse_work_terms(work["terms"])[0])}
