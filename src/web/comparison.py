"""Compare completed translations without consulting the current settings or exported files."""

from __future__ import annotations

from itertools import groupby
from pathlib import Path
from typing import Any

from core.errors import AppError
from core.media import DOCUMENT_EXTENSIONS
from core.store import JobStore
from pipeline.publisher import build_job_subtitles_payload


def _version(store: JobStore, job: dict[str, Any]) -> dict[str, Any]:
    options = store.get_job_options(job["id"])
    return {
        "id": job["id"],
        "model": options.get("model", ""),
        "profile": options.get("profile", ""),
        "style": options.get("settings", {}).get("TRANSLATION_STYLE"),
        "created_at": job["created_at"],
        "target_lang": job["target_lang"],
        "output_name": Path(job["output_path"]).name,
    }


def _aligned(left: list[dict], right: list[dict]) -> bool:
    # Order matters even when several speakers share a timestamp or repeat a sentence.
    keys = ("ja", "start", "end", "speaker")
    return len(left) == len(right) and all(
        a[k] == b[k] for a, b in zip(left, right) for k in keys
    )


def _rows(left: list[dict], right: list[dict], *, text: bool) -> list[dict]:
    if not text:
        return [
            dict(
                ja=a["ja"],
                a=a["translation"],
                b=b["translation"],
                start=a["start"],
                end=a["end"],
                speaker=a["speaker"],
                line=None,
            )
            for a, b in zip(left, right, strict=True)
        ]
    # TXT stores the original zero-based line index in start, including gaps for blank lines.
    rows = []
    for line, group in groupby(
        zip(left, right, strict=True), key=lambda pair: pair[0]["start"]
    ):
        pairs = list(group)
        rows.append(
            dict(
                ja="".join(a["ja"] for a, _ in pairs),
                a="".join(a["translation"] for a, _ in pairs),
                b="".join(b["translation"] for _, b in pairs),
                line=int(line) + 1,
                start=None,
                end=None,
                speaker="",
            )
        )
    return rows


def compare_translations(
    store: JobStore, job: dict[str, Any], other_id: str
) -> dict[str, Any]:
    if job["status"] != "done":
        raise AppError("JOB_NOT_DONE", "只能对比已完成的翻译任务。")
    if not job["archive_available"]:
        raise AppError("CORRUPT_GENERATION", "当前任务的归档已清理或损坏。")
    source = Path(job["video_path"])
    current = build_job_subtitles_payload(job, Path(job["generation_dir"]))
    if not current["has_translation"]:
        raise AppError("NO_TRANSLATION_IN_ARCHIVE", "仅原文任务没有可对比的译文。")

    versions = [_version(store, job)]
    selected = ""
    rows = []
    for candidate in store.other_translations(job):
        if not candidate["archive_has_translation"]:
            continue
        try:
            other = build_job_subtitles_payload(
                candidate, Path(candidate["generation_dir"])
            )
        except AppError as exc:
            if exc.code != "CORRUPT_GENERATION":
                raise
            continue
        if not _aligned(current["cues"], other["cues"]):
            continue
        versions.append(_version(store, candidate))
        if not selected and (not other_id or candidate["id"] == other_id):
            selected = candidate["id"]
            rows = _rows(
                current["cues"], other["cues"], text=source.suffix.lower() in DOCUMENT_EXTENSIONS
            )

    if other_id and not selected:
        raise AppError(
            "VERSION_UNAVAILABLE",
            "所选版本已不可用，或原文与时间轴不匹配。请重新打开对比窗口。",
        )
    return {"versions": versions, "other_id": selected, "rows": rows}
