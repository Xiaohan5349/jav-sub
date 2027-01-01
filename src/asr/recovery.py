"""One context retry for unresolved short MOSS ranges. All response times are chunk-local."""
import re

from asr.moss_spec import detect_moss_repetition_loop


def recover_short_ranges(ch, response, total, decode, warn):
    if ch.start_frame is None or abs(ch.start_frame / 16000 - ch.start_s) > .01:
        return
    rows = list(response.get("segments") or [])
    remaining = []
    for item in response.get("degraded_ranges") or []:
        a, b = float(item["start"]), float(item["end"])
        remaining.append(item)
        if not 0 <= a < b <= ch.duration_s + .01 or not 2 <= b - a <= 20:
            continue
        absolute = ch.start_s + a
        # Prefer earlier context. At the very beginning retain the skipped prefix.
        start = absolute - 5 if absolute >= 5 else absolute + 1
        if total - start < 30 and absolute >= 5:
            start = max(0, min(start, total - 30))
        end = min(total, start + 45)
        if end - start < 30 or end < ch.start_s + b:
            continue
        retry = decode(start, end)
        if not retry or any(retry.get(k) for k in ("loop_detected", "truncated_at_cap", "degraded_ranges")):
            continue
        offset = start - ch.start_s
        lo = max(a, offset)
        candidates = []
        for seg in retry.get("segments", []):
            left, right = round(seg["start"] + offset, 4), round(seg["end"] + offset, 4)
            if lo <= left < right <= b and seg["text"].strip():
                candidates.append(dict(seg, start=left, end=right))
        text = "".join(s["text"] for s in candidates)
        if not re.search("[ぁ-んァ-ヶ]", text) or len(set(text)) < 4 or detect_moss_repetition_loop(text):
            continue
        if re.search(r"(.{1,12})\1{3,}", re.sub(r"\W", "", text)):
            continue
        # Never discard the earlier pass. Fill only uncovered time.
        added = []
        for s in candidates:
            if any(x["end"] > s["start"] and x["start"] < s["end"] for x in rows):
                continue
            if any(x["text"] == s["text"] and abs(x["start"] - s["start"]) < 3 for x in rows):
                continue
            rows.append(s)
            added.append(s)
        if not added:
            continue
        # A successful insertion does not prove coverage of the rest of this range.
        remaining[-1] = dict(item, empty=False, recovered_count=len(added))
        response["used_enhanced_retry"] = True
        warn(f"短片段移位重试 {absolute:.1f}s–{ch.start_s+b:.1f}s 补入 {len(added)} 条，请复核。")
    response["segments"] = sorted(rows, key=lambda s: s["start"])
    response["degraded_ranges"] = remaining
