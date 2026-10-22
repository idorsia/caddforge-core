"""Rate-limited stage progress and measured, stage-local ETA estimates."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from typing import Any


class StageProgress:
    """Report known work bounds, or explicit indeterminate work, without queue ETAs."""

    def __init__(
        self,
        stage: str,
        total: float | None,
        *,
        logger: logging.Logger,
        initial: float = 0,
        interval_seconds: float | None = None,
        unit: str = "steps",
        on_update: Callable[[dict[str, Any]], None] | None = None,
        summary: str = "",
        **details: Any,
    ) -> None:
        if (
            not math.isfinite(initial)
            or initial < 0
            or (total is not None and (not math.isfinite(total) or total <= 0 or initial > total))
        ):
            raise ValueError("Progress requires total > 0 and 0 <= initial <= total")
        self.stage, self.total, self.current = stage, total, initial
        self.initial, self.logger, self.unit = initial, logger, unit
        from .reporting import current_reporter

        reporter = current_reporter()
        self.interval = (
            interval_seconds
            if interval_seconds is not None
            else (reporter.settings["progress_update_interval_seconds"] if reporter else 30)
        )
        self.on_update = on_update
        self.started = time.monotonic()
        self.measured_elapsed: float | None = None
        self.measurement_timeout: float | None = None
        self.last_measurement = self.started
        self.last_report = self.started
        self.details = {"summary": summary, **details}
        self.status = "running"
        self.update(initial, force=True)

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        """Calculate an estimate without claiming that heartbeat advanced work."""
        clock = time.monotonic() if now is None else now
        elapsed = (
            self.measured_elapsed
            if self.measured_elapsed is not None
            else max(0.0, clock - self.started)
        )
        rate = (self.current - self.initial) / elapsed if elapsed > 0 else 0
        eta = (self.total - self.current) / rate if self.total is not None and rate > 0 else None
        reason = "Work total is unknown" if self.total is None else "Collecting timing measurements"
        if self.status == "completed":
            eta = 0.0
        elif self.status in {"failed", "cancelled"}:
            eta, reason = None, f"Stage {self.status}"
        elif (
            self.measurement_timeout is not None
            and clock - self.last_measurement > self.measurement_timeout
        ):
            eta, reason = None, "No recent engine measurements"
        return {
            **self.details,
            "stage": self.stage,
            "current": self.current,
            "total": self.total,
            "percent": 100 * self.current / self.total if self.total else None,
            "unit": self.unit,
            "elapsed_seconds": elapsed,
            "eta_seconds": eta,
            "rate_per_second": rate,
            "eta_scope": self.details.get(
                "eta_scope", "current stage; excludes scheduler wait and later stages"
            ),
            "eta_unavailable_reason": None
            if eta is not None
            else (
                reason
                if reason == "No recent engine measurements"
                else self.details.get("eta_unavailable_reason", reason)
            ),
            "status": self.status,
        }

    def update(
        self,
        current: float,
        *,
        force: bool = False,
        measured_elapsed_seconds: float | None = None,
        measurement_timeout_seconds: float | None = None,
        measurement_age_seconds: float = 0,
        **details: Any,
    ) -> None:
        """Publish stage entry, bounded monotonic counters, and terminal outcomes."""
        if (
            not math.isfinite(current)
            or current < self.current
            or (self.total is not None and current > self.total)
        ):
            raise ValueError("Stage progress must be monotonic and bounded")
        if not math.isfinite(measurement_age_seconds) or measurement_age_seconds < 0:
            raise ValueError("Measurement age must be finite and non-negative")
        if measured_elapsed_seconds is not None and (
            not math.isfinite(measured_elapsed_seconds)
            or measured_elapsed_seconds < 0
            or (current > self.initial and measured_elapsed_seconds <= 0)
            or (
                self.measured_elapsed is not None
                and measured_elapsed_seconds < self.measured_elapsed
            )
        ):
            raise ValueError("Measured elapsed time must be finite, non-negative and monotonic")
        if measurement_timeout_seconds is not None and (
            not math.isfinite(measurement_timeout_seconds) or measurement_timeout_seconds <= 0
        ):
            raise ValueError("Measurement timeout must be finite and positive")
        # Heartbeats and duplicate polls never refresh the engine measurement.
        if measured_elapsed_seconds is not None and (
            current > self.current or self.measured_elapsed is None
        ):
            self.measured_elapsed = measured_elapsed_seconds
            self.last_measurement = time.monotonic() - measurement_age_seconds
        if measurement_timeout_seconds is not None:
            self.measurement_timeout = measurement_timeout_seconds
        self.current = current
        from .reporting import current_reporter

        reporter = current_reporter()
        if reporter is not None:
            reporter.note_advance(self, current)
        self.details.update(details)
        self.status = details.get("status", "completed" if current == self.total else self.status)
        now = time.monotonic()
        if not force and self.status == "running" and now - self.last_report < self.interval:
            return
        record = self.snapshot(now)
        eta = record["eta_seconds"]
        counter = (
            f"{current:g}/{self.total:g} {self.unit} ({record['percent']:.1f}%)"
            if self.total
            else f"{current:g} {self.unit}; total unknown"
        )
        estimate = (
            f"{eta:.0f}s"
            if eta is not None
            else f"unavailable ({record['eta_unavailable_reason']})"
        )
        if self.on_update:
            self.on_update(record)
        if reporter is not None:
            reporter.observe(self, record)
        self.logger.info(
            "%s: %s; elapsed=%.1fs; stage ETA=%s; %s; %s",
            self.stage,
            counter,
            record["elapsed_seconds"],
            estimate,
            self.status,
            record.get("summary", ""),
        )
        self.last_report = now
