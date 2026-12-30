"""Centralized disk space reservation and foreground/background budget rules for audio preparation."""

from __future__ import annotations

import shutil
from pathlib import Path

from core.media import PREFETCH_DISK_RESERVE_BYTES, check_prefetch_disk_space
from pipeline.audio import AudioPlan

_WAV_FG_RECLAIM_MARGIN_BYTES = 64 * 1024 * 1024


class AudioDiskBudget:
    """Single-owner disk budget helper used exclusively by `AudioScheduler`'s scheduler thread."""

    def __init__(self, *, reserve_margin_bytes: int | None = None) -> None:
        self._reserve_margin_bytes = (
            PREFETCH_DISK_RESERVE_BYTES
            if reserve_margin_bytes is None
            else max(0, int(reserve_margin_bytes))
        )
        self._reserved: dict[str, int] = {}

    @property
    def reserve_margin_bytes(self) -> int:
        return self._reserve_margin_bytes

    @reserve_margin_bytes.setter
    def reserve_margin_bytes(self, value: int) -> None:
        self._reserve_margin_bytes = max(0, int(value))

    def total_reserved(self) -> int:
        return sum(self._reserved.values())

    def reserved_excluding(self, exclude_token: str) -> int:
        return sum(v for k, v in self._reserved.items() if k != exclude_token)

    def reserve(self, token: str, estimated_bytes: int) -> None:
        if estimated_bytes > 0:
            self._reserved[token] = int(estimated_bytes)

    def release(self, token: str) -> None:
        self._reserved.pop(token, None)

    @staticmethod
    def probe_free_bytes(target_dir: Path) -> int | None:
        probe_dir = Path(target_dir).expanduser().resolve()
        while not probe_dir.exists() and probe_dir.parent != probe_dir:
            probe_dir = probe_dir.parent
        try:
            return int(shutil.disk_usage(probe_dir).free)
        except OSError:
            return None

    def can_reserve_background(self, target_dir: Path, plan: AudioPlan) -> bool:
        if plan.estimated_bytes is None or plan.estimated_bytes <= 0:
            return False
        ok, _free, _needed = check_prefetch_disk_space(
            target_dir,
            int(plan.estimated_bytes),
            reserved_bytes=self.total_reserved(),
            min_free_margin_bytes=self._reserve_margin_bytes,
        )
        return ok

    def background_fits_with_foreground(
        self,
        target_dir: Path,
        fg_plan: AudioPlan,
        *,
        fg_token: str,
    ) -> bool:
        free_b = self.probe_free_bytes(target_dir)
        if free_b is None:
            return True
        est = int(fg_plan.estimated_bytes or 0)
        bg_res = self.reserved_excluding(fg_token)
        return (free_b - bg_res) >= (est + self._reserve_margin_bytes)

    @staticmethod
    def foreground_targets(plan: AudioPlan) -> tuple[int, int | None]:
        """Return `(reclaim_target_bytes, hard_min_free_bytes)` aligned with `core.media`."""
        min_free = plan.minimum_free_bytes
        est = int(plan.estimated_bytes or 0)
        if plan.use_raw_pcm and min_free is not None:
            return (min_free, min_free)
        reclaim = max(int(min_free or 0), est + _WAV_FG_RECLAIM_MARGIN_BYTES)
        return (reclaim, min_free)
