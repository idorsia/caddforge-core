"""Rate-limited stage progress and measured, stage-local ETA estimates."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable


class StageProgress:
    """Report known work bounds without inventing estimates for scheduler waits."""

    def __init__(
        self, stage: str, total: int, *, logger: logging.Logger,
        initial: int = 0, interval_seconds: float = 30,
        unit: str = "steps", on_update: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if total <= 0 or not 0 <= initial <= total:
            raise ValueError("Progress requires total > 0 and 0 <= initial <= total")
        self.stage, self.total, self.current = stage, total, initial
        self.initial, self.logger, self.unit = initial, logger, unit
        self.interval, self.on_update = interval_seconds, on_update
        self.started = time.monotonic()
        self.last_report = self.started
        self.update(initial, force=True)

    def update(self, current: int, *, force: bool = False, **details: Any) -> None:
        """Publish progress on stage entry, wall-clock intervals and completion."""
        if not self.current <= current <= self.total:
            raise ValueError("Stage progress must be monotonic and bounded")
        self.current = current
        now = time.monotonic()
        if not force and current != self.total and now - self.last_report < self.interval:
            return
        elapsed = max(0.0, now - self.started)
        rate = (current - self.initial) / elapsed if elapsed > 0 else 0
        eta = (self.total - current) / rate if rate > 0 else None
        completed = current == self.total or details.get("status") == "completed"
        if completed:
            eta = 0.0
        record = {
            "stage": self.stage, "current": current, "total": self.total,
            "percent": 100 * current / self.total, "unit": self.unit,
            "elapsed_seconds": elapsed, "eta_seconds": eta,
            "rate_per_second": rate,
            "eta_scope": "current stage; excludes scheduler wait and later stages",
            "status": "completed" if completed else "running",
            **details,
        }
        estimate = f"{eta:.0f}s" if eta is not None else "unavailable (collecting timing)"
        self.logger.info(
            "%s: %d/%d %s (%.1f%%); elapsed=%.1fs; rate=%.1f %s/s; stage ETA=%s; %s",
            self.stage, current, self.total, self.unit, record["percent"], elapsed,
            rate, self.unit, estimate, record["status"],
        )
        if self.on_update:
            self.on_update(record)
        self.last_report = now
