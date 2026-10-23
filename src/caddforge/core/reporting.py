"""Shared worker activity, stage snapshots and scratch-safe publication."""

from __future__ import annotations

import json
import logging
import math
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

from .filesystem import atomic_write_json
from .job import Job, JobStatus
from .job_logs import worker_logging
from .log_sync import LogSync
from .progress import StageProgress
from .runtime_context import RuntimeContext, context_from_job

ReportingT = TypeVar("ReportingT", bound="JobReporting")

_CURRENT: ContextVar[JobReporting | None] = ContextVar("caddforge_reporting", default=None)
SETTINGS = {
    "progress_update_interval_seconds": 5,
    "heartbeat_interval_seconds": 30,
    "log_sync_interval_seconds": 30,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def reporting_settings(config: Any = None) -> dict[str, float]:
    return {key: float(getattr(config, key, default)) for key, default in SETTINGS.items()}


def current_reporter() -> JobReporting | None:
    """Return the reporting context for the currently executing job, if any."""
    return _CURRENT.get()


class JobReporting:
    """One writer per executing job; counters never authorize scientific success."""

    def __init__(self, job: Job, context: RuntimeContext, settings: dict | None = None):
        self.job, self.context = job, context
        self.settings = {
            key: float(value)
            for key, value in {
                **SETTINGS,
                **(settings or job.metadata.get("reporting", {})),
            }.items()
        }
        if any(not math.isfinite(value) or value <= 0 for value in self.settings.values()):
            raise ValueError("Reporting intervals must be finite and positive")
        self.session_id = uuid4().hex
        self.logger = logging.getLogger(f"caddforge.worker.{self.session_id}")
        self.root = Path(job.run_directory).resolve()
        self.work = (
            context.scratch_subdir(f"reporting_{job.id}_{self.session_id}")
            if context.allocated_runtime
            else self.root
        )
        self.snapshot_path = self.work / "results/progress.json"
        self._stack, self._sync_stack, self._lock = ExitStack(), ExitStack(), threading.RLock()
        self._stage: StageProgress | None = None
        self._instance = 0
        self._record: dict[str, Any] = {}
        self._last_current = None
        self._last_progress = utc_now()
        self._loggers: set[str] = set()
        self._write_error: str | None = None
        self._sources: list[dict] = list(job.metadata.get("log_sources", []))
        self._syncs: list[LogSync] = []
        self._closed = False
        self._task_counts: dict[str, int] = {}
        self._task_label = "Tasks"

    def __enter__(self: ReportingT) -> ReportingT:  # noqa: PYI019 - Python 3.10 without an extra typing dependency
        self.work.mkdir(parents=True, exist_ok=True)
        (self.work / "results").mkdir(exist_ok=True)
        self._token = _CURRENT.set(self)
        try:
            stream = self._stack.enter_context((self.work / "worker.log").open("a", buffering=1))
            self._handler = self._stack.enter_context(
                worker_logging(
                    self.logger.name,
                    stream,
                    heartbeat_seconds=self.settings["heartbeat_interval_seconds"],
                    job_id=self.job.id,
                    attempt_id=self.job.metadata.get("attempt_id"),
                    session_id=self.session_id,
                    on_heartbeat=self._heartbeat,
                    stage_name=lambda: self._record.get("stage", "starting"),
                    event_filter=lambda record: (
                        _CURRENT.get() is self or getattr(record, "heartbeat", False)
                    ),
                )
            )
            self._add_sync(self.work / "worker.log", self.root / "worker.log", atomic=False)
            self._add_sync(self.snapshot_path, self.root / "results/progress.json", atomic=True)
            self.stage("starting", summary="Worker starting; scientific progress not yet available")
            return self
        except BaseException:
            self._stack.close()
            self._sync_stack.close()
            _CURRENT.reset(self._token)
            raise

    def attach_logger(self, name: str) -> None:
        """Capture a tool's logger scope and restore its handlers on exit."""
        if name in self._loggers:
            return
        self._loggers.add(name)
        logger = logging.getLogger(name)
        previous = logger.level, logger.propagate, list(logger.handlers)
        logger.handlers = [*previous[2], self._handler]
        logger.setLevel(logging.INFO)
        logger.propagate = previous[1]

        def restore():
            logger.setLevel(previous[0])
            logger.propagate = previous[1]
            logger.handlers = previous[2]

        self._stack.callback(restore)

    def _add_sync(self, source: Path, destination: Path, *, atomic: bool) -> None:
        sync = LogSync(
            sources=[source],
            destinations=[destination],
            interval_seconds=self.settings["log_sync_interval_seconds"],
            atomic=atomic,
        )
        self._syncs.append(sync)
        self._sync_stack.enter_context(sync)

    def register_log(
        self, path: Path, *, label: str, stream: str = "stdout", source: Path | None = None
    ) -> None:
        """Declare one persistent engine log and optionally synchronize its scratch source."""
        path = Path(path).resolve()
        relative = path.relative_to(self.root)
        if stream not in {"stdout", "stderr", "activity"}:
            raise ValueError("Unknown log stream")
        entry = {"path": str(relative), "label": label, "stream": stream}
        if entry not in self._sources:
            self._sources.append(entry)
            self.job.metadata["log_sources"] = list(self._sources)
            # A small atomic sidecar avoids racing lifecycle metadata writers.
            atomic_write_json(self.work / "log_sources.json", {"sources": self._sources})
            if not any(self.work / "log_sources.json" in sync.sources for sync in self._syncs):
                self._add_sync(
                    self.work / "log_sources.json", self.root / "log_sources.json", atomic=True
                )
        if (
            source is not None
            and Path(source).resolve() != path
            and not any(Path(source) in sync.sources for sync in self._syncs)
        ):
            self._add_sync(Path(source), path, atomic=False)

    def stage(
        self,
        name: str,
        total: float | None = None,
        *,
        unit: str = "items",
        summary: str = "",
        initial: float = 0,
        **details,
    ):
        with self._lock:
            if self._stage is not None and self._record.get("status") == "running":
                self._stage.update(self._stage.current, force=True, status="completed")
            return StageProgress(
                name,
                total,
                logger=self.logger,
                initial=initial,
                unit=unit,
                interval_seconds=self.settings["progress_update_interval_seconds"],
                summary=summary,
                **details,
            )

    @property
    def active_stage(self) -> StageProgress | None:
        """Return the current stage for tools adapting existing engine counters."""
        return self._stage

    def tasks(self, counts: dict[str, int], *, label: str = "Tasks") -> None:
        """Publish discrete outcomes separately from current-stage scientific counters."""
        if any(not isinstance(count, int) or count < 0 for count in counts.values()):
            raise ValueError("Task outcome counts must be non-negative integers")
        with self._lock:
            self._task_counts, self._task_label = dict(counts), label
            self._write()

    def advance(self, current: float, **details) -> None:
        if self._stage is not None:
            self._stage.update(current, **details)

    def note_advance(self, stage: StageProgress, current: float) -> None:
        """Track real advancement even when intermediate publication is rate limited."""
        with self._lock:
            if stage is self._stage and current != self._last_current:
                self._last_current = current
                self._last_progress = utc_now()

    def observe(self, stage, record: dict[str, Any]) -> None:
        """Receive StageProgress events, including legacy callers without callbacks."""
        with self._lock:
            if stage is not self._stage:
                self._stage, self._last_current = stage, None
                self._instance += 1
                self._last_progress = utc_now()
            if record.get("current") != self._last_current:
                self._last_progress = utc_now()
                self._last_current = record.get("current")
            self._record = dict(record)
            self._write()

    def _write(self) -> None:
        now = utc_now()
        snapshot = {
            **self._record,
            "task_counts": self._task_counts,
            "task_label": self._task_label,
            "schema_version": 2,
            "job_id": self.job.id,
            "attempt_id": self.job.metadata.get("attempt_id"),
            "session_id": self.session_id,
            "stage_instance": self._instance,
            "updated_at": now,
            "last_progress_at": self._last_progress,
            "heartbeat_interval_seconds": self.settings["heartbeat_interval_seconds"],
            "sync_interval_seconds": self.settings["log_sync_interval_seconds"],
        }
        try:
            atomic_write_json(self.snapshot_path, snapshot)
            self._write_error = None
        except OSError as error:
            self._write_error = str(error)

    def _heartbeat(self) -> None:
        with self._lock:
            if self._stage is not None and not self._closed:
                self._record = {**self._record, **self._stage.snapshot()}
                self._write()

    def flush(self) -> bool:
        """Publish current reporting files before a tool removes its work directory."""
        reports = [sync.flush().complete for sync in self._syncs]
        return all(reports) and self._write_error is None

    def finish(self, status: str = "completed", **details) -> None:
        with self._lock:
            if self._stage is not None:
                self._stage.update(self._stage.current, force=True, status=status, **details)

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            if exc_type:
                self.logger.error(
                    "Worker failed: %s", exc_value, exc_info=(exc_type, exc_value, traceback)
                )
                self.finish("failed", eta_unavailable_reason="Execution failed")
            self._closed = True
            self._stack.close()
            self._sync_stack.close()
            if self._write_error or any(not sync.report.complete for sync in self._syncs):
                self.context.retain_scratch("Worker logs or progress remain unsynchronized")
                atomic_write_json(
                    self.work / "reporting_recovery.json",
                    {
                        "job_id": self.job.id,
                        "run_directory": str(self.root),
                        "error": self._write_error,
                        "progress": self._record,
                    },
                )
                self.job.metadata["reporting_recovery"] = str(self.work / "reporting_recovery.json")
                if exc_type is None and self._record.get("status") not in {"failed", "cancelled"}:
                    raise OSError(f"Reporting publication incomplete; retained {self.work}")
        finally:
            _CURRENT.reset(self._token)


@contextmanager
def job_reporting(job: Job, context: RuntimeContext, config: Any = None) -> Iterator[JobReporting]:
    """Reuse a managed reporter or establish one for a direct Python execution."""
    existing = current_reporter()
    if existing is not None and existing.job.id == job.id:
        yield existing
    else:
        with JobReporting(
            job, context, reporting_settings(config) if config is not None else None
        ) as reporter:
            yield reporter


def reported_workflow(logger_name: str):
    """Add common observability without changing workflow arguments or return types."""

    def decorate(function: Callable):
        @wraps(function)
        def wrapped(self, job, *args, **kwargs):
            if job.run_directory is None:
                default = getattr(self, "_default_run_directory", None)
                if callable(default):
                    job.run_directory = default(job.id)
            context = kwargs.get("context") or (args[0] if args else None) or context_from_job(job)
            if args:
                args = (context, *args[1:])
            else:
                kwargs["context"] = context
            with job_reporting(job, context, getattr(self, "config", None)) as reporter:
                reporter.attach_logger(logger_name)
                try:
                    result = function(self, job, *args, **kwargs)
                except BaseException:
                    reporter.logger.exception("Scientific worker failed")
                    reporter.finish("failed")
                    raise
                if hasattr(result, "status"):
                    state = getattr(result.status, "value", str(result.status)).lower()
                    reporter.finish(
                        state if state in {"completed", "failed", "cancelled"} else "completed"
                    )
                return result

        return wrapped

    return decorate


def read_progress(job: Job) -> dict[str, Any] | None:
    """Read bounded, validated execution evidence; never run scientific analysis."""
    path = Path(job.run_directory) / "results/progress.json" if job.run_directory else None
    if path is None:
        return None
    try:
        if path.stat().st_size > 256 * 1024:
            return None
        record = json.loads(path.read_text())
        if not isinstance(record, dict):
            return None
        counts = record.get("task_counts", {})
        if not isinstance(counts, dict) or any(
            not isinstance(value, int) or value < 0 for value in counts.values()
        ):
            return None
        if record.get("schema_version") not in {None, 1, 2}:
            return None
        if record.get("schema_version") == 2:
            if record.get("job_id") != job.id or record.get("attempt_id") != job.metadata.get(
                "attempt_id"
            ):
                return None
            current, total = record.get("current"), record.get("total")
            if not isinstance(current, (int, float)) or not math.isfinite(current) or current < 0:
                return None
            if total is not None and (
                not isinstance(total, (int, float))
                or not math.isfinite(total)
                or total <= 0
                or current > total
            ):
                return None
            percent, eta = record.get("percent"), record.get("eta_seconds")
            if total is None and percent is not None:
                return None
            if total is not None and (
                not isinstance(percent, (int, float))
                or not math.isfinite(percent)
                or abs(percent - 100 * current / total) > 1e-6
            ):
                return None
            if eta is not None and (
                not isinstance(eta, (int, float)) or not math.isfinite(eta) or eta < 0
            ):
                return None
            updated = datetime.fromisoformat(record["updated_at"])
            age = max(0, (datetime.now(timezone.utc) - updated).total_seconds())
            threshold = 3 * max(
                float(record.get("heartbeat_interval_seconds", 30)),
                float(record.get("sync_interval_seconds", 30)),
            )
            record["stale"] = age > threshold
            advancement = record.get("last_progress_at")
            if advancement and record.get("status") == "running":
                measured_age = max(
                    0,
                    (
                        datetime.now(timezone.utc) - datetime.fromisoformat(advancement)
                    ).total_seconds(),
                )
                if measured_age > threshold:
                    record["eta_seconds"] = None
                    record["eta_unavailable_reason"] = (
                        "No recent measured advancement; worker heartbeat remains separate"
                    )
        else:
            record["legacy"] = True
            record["stale"] = False
        terminal = job.status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}
        if terminal:
            record["status"] = job.status.value.lower()
        if record["stale"] or terminal:
            record["eta_seconds"] = None
            record["eta_unavailable_reason"] = (
                "Snapshot is stale" if record["stale"] else "Execution is terminal"
            )
        return record
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None


def report_stage(name: str, total: float | None = None, **details):
    reporter = current_reporter()
    return reporter.stage(name, total, **details) if reporter is not None else None


def report_advance(current: float, **details) -> None:
    reporter = current_reporter()
    if reporter is not None:
        reporter.advance(current, **details)
