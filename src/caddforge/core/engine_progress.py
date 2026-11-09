"""Optional, bounded engine telemetry; scientific success stays in the lifecycle."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .reporting import JobReporting

logger = logging.getLogger(__name__)


def validate_measurement(event: dict[str, Any]) -> tuple[float, float, float, float]:
    """Validate the native production clock without interpreting engine identities."""
    values = tuple(event.get(name, 0 if name == "initial" else None)
                   for name in ("current", "total", "initial", "elapsed_seconds"))
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) for value in values):
        raise ValueError("Invalid engine counter")
    current, total, initial, elapsed = values
    if not 0 <= initial <= current <= total or total <= 0 or elapsed < 0 or (current > initial and elapsed <= 0):
        raise ValueError("Inconsistent engine measurement")
    return current, total, initial, elapsed


class EngineTelemetry:
    """Append small JSON records on local storage without interrupting an engine."""

    def __init__(self, path: Path | None, invocation: str, interval_seconds: float = 5) -> None:
        self.path, self.invocation = path, invocation
        self.interval = interval_seconds
        self._last: dict[str, float] = {}
        self.disabled = path is None
        self._sequence = 0

    def emit(self, *, force: bool = False, **record: Any) -> None:
        if self.disabled:
            return
        key = str(record.get("stage_id", record.get("kind", "event")))
        now = time.monotonic()
        if not force and now - self._last.get(key, -math.inf) < self.interval:
            return
        try:
            self._sequence += 1
            payload = {
                **record,
                "schema_version": 1,
                "invocation": self.invocation,
                "observed_at_epoch": time.time(),
                "sequence": self._sequence,
            }
            encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
            if len(encoded.encode()) > 16384:
                raise ValueError("Engine telemetry record exceeds 16 KiB")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(encoded)
            self._last[key] = now
        except Exception:
            self.disabled = True
            logger.exception("Engine telemetry disabled; scientific execution continues")


class EngineProgressReader:
    """Adapt explicitly declared engine events to the existing GUI/CLI reporter.

    Read at most 256 KiB per poll, buffering at most one 16 KiB partial record.
    Files may appear late, rotate, or contain partial/bad records. Invocation
    identity prevents stale attempts from supplying progress to a new worker.
    """

    def __init__(self, path: Path, invocation: str, reporter: JobReporting) -> None:
        self.path, self.invocation, self.reporter = path, invocation, reporter
        self._offset = 0
        self._identity: tuple[int, int] | None = None
        self._buffer = b""
        self._discard_line = False
        self._key: str | None = None
        self._previous: tuple[float, float] | None = None
        self._bounds: tuple[float, float, str] | None = None
        self._warned: set[str] = set()
        self._sequence = 0

    @property
    def active(self) -> bool:
        """Whether this invocation has supplied a validated stage."""
        return self._key is not None

    def _warn(self, message: str) -> None:
        if message not in self._warned:
            self._warned.add(message)
            self.reporter.logger.warning("Ignoring engine progress: %s", message)

    def poll(self) -> None:
        try:
            with self.path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                identity = (stat.st_dev, stat.st_ino)
                if identity != self._identity or stat.st_size < self._offset:
                    self._offset, self._buffer, self._discard_line = 0, b"", False
                    self._identity = identity
                stream.seek(self._offset)
                data = stream.read(256 * 1024)
                self._offset = stream.tell()
        except FileNotFoundError:
            return
        except OSError:
            self._warn("Telemetry temporarily unreadable")
            return
        lines = (self._buffer + data).split(b"\n")
        self._buffer = lines.pop()
        for line in lines:
            if self._discard_line:
                self._discard_line = False
                continue
            if len(line) > 16384:
                self._warn("Oversized telemetry record")
                continue
            try:
                self.accept(json.loads(line))
            except (ValueError, TypeError, KeyError, OverflowError):
                self._warn("Malformed or inconsistent telemetry record")
        if len(self._buffer) > 16384:
            self._buffer, self._discard_line = b"", True
            self._warn("Oversized telemetry record")

    @staticmethod
    def _number(value: Any) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError("Invalid engine counter")
        return float(value)

    def accept(self, event: dict[str, Any]) -> None:
        if not isinstance(event, dict):
            raise TypeError("Telemetry must be an object")
        if event.get("schema_version") != 1 or event.get("invocation") != self.invocation:
            return
        sequence = event["sequence"]
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= 0:
            raise ValueError("Invalid telemetry sequence")
        if sequence <= self._sequence:
            return
        kind = event["kind"]
        if kind == "tasks":
            self.reporter.tasks(event["counts"], label=event["label"])
            self._sequence = sequence
            return
        key, name = event["stage_id"], event["stage"]
        if (
            not isinstance(key, str)
            or not isinstance(name, str)
            or not key
            or not name
            or len(name) > 512
        ):
            raise ValueError("Invalid stage identity")
        details = {"summary": str(event.get("summary", ""))[:1024]}
        if event.get("eta_kind") == "maximum-duration":
            details.update(
                eta_kind="maximum-duration",
                eta_scope="current production stage maximum; may stop earlier; excludes other stages and scheduler wait",
            )
        if kind == "stage":
            if key != self._key:
                self.reporter.stage(
                    name,
                    eta_unavailable_reason=event.get(
                        "reason", "Live counters unavailable for this phase"
                    ),
                    **details,
                )
                self._key, self._previous, self._bounds = key, None, None
            self._sequence = sequence
            return
        if kind != "sample":
            raise ValueError("Unknown telemetry event")
        current, total, initial, elapsed, observed = (
            self._number(event.get(field, default))
            for field, default in (
                ("current", None),
                ("total", None),
                ("initial", 0),
                ("elapsed_seconds", None),
                ("observed_at_epoch", None),
            )
        )
        validate_measurement(event)
        unit = event.get("unit", "steps")
        if (
            not isinstance(unit, str)
            or not 0 <= initial <= current <= total
            or total <= 0
            or elapsed < 0
            or (current > initial and elapsed <= 0)
        ):
            raise ValueError("Inconsistent engine measurement")
        age = max(0, time.time() - observed)
        status = event.get("status", "completed" if current == total else "running")
        if status not in {"running", "completed", "failed", "cancelled"}:
            raise ValueError("Invalid engine stage status")
        cadence = self.reporter.settings["progress_update_interval_seconds"]
        if key == self._key and self._previous is not None:
            previous_current, previous_elapsed = self._previous
            if (
                self._bounds != (initial, total, unit)
                or current < previous_current
                or elapsed < previous_elapsed
            ):
                raise ValueError("Regressing engine measurement")
            if current == previous_current and status == "running":
                self._sequence = sequence
                return
            cadence = max(cadence, elapsed - previous_elapsed)
        else:
            cadence = max(cadence, elapsed)
            self.reporter.stage(name, total, initial=initial, unit=unit, **details)
            self._key = key
            self._previous = None
        self.reporter.advance(
            current,
            measured_elapsed_seconds=elapsed,
            measurement_timeout_seconds=3 * cadence,
            measurement_age_seconds=age,
            force=self._previous is None or status != "running",
            status=status,
            **details,
        )
        self._previous, self._bounds = (current, elapsed), (initial, total, unit)
        self._sequence = sequence
