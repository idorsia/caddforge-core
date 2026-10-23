"""Shared job log discovery, resilient cursors and timestamped worker events."""

from __future__ import annotations

import codecs
import itertools
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterator, TextIO
from uuid import uuid4

from .job import Job

_EVENT = re.compile(r"\bevent=(\d+)\b")
_ATTEMPT = re.compile(r"\battempt=([\w-]+)\b")
_SESSION = re.compile(r"\bsession=([\w-]+)\b")


@lru_cache(maxsize=4096)
def _log_declarations(root: Path, interval: int) -> tuple[dict, list]:
    """Share bounded discovery reads between viewers for one five-second interval."""
    payload, declarations = {}, []
    for name in ("metadata.json", "log_sources.json"):
        try:
            path = root / name
            if path.stat().st_size > 1024 * 1024:
                continue
            value = json.loads(path.read_text())
            if not isinstance(value, dict):
                continue
            if name == "metadata.json":
                payload = value
            else:
                declarations = value.get("sources", [])
        except (OSError, ValueError, TypeError):
            continue
    return payload, declarations if isinstance(declarations, list) else []


@dataclass(frozen=True)
class JobLogSource:
    """A persistent log with an explicit stream and source label."""

    path: Path
    label: str
    stream: str
    terminal: bool = False


def iter_job_log_sources(job: Job) -> Iterator[JobLogSource]:
    """Discover the same declared activity/engine logs for CLI and GUI consumers."""
    terminal_statuses = {"COMPLETED", "FAILED", "CANCELLED"}
    interval = int(time.time() // 5)
    roots = [(Path(job.run_directory), job.metadata, "", job.status.value in terminal_statuses)]
    visited = {Path(job.run_directory).resolve()}
    cursor = 0
    while cursor < len(roots):
        owner_root, owner_metadata, owner_prefix, _ = roots[cursor]
        cursor += 1
        for identifier, directory in owner_metadata.get("child_run_directories", {}).items():
            root = Path(directory).resolve()
            if root in visited:
                continue
            visited.add(root)
            payload, _ = _log_declarations(root, interval)
            metadata = payload.get("metadata", {})
            terminal = payload.get("status") in terminal_statuses
            prefix = f"{owner_prefix + '/' if owner_prefix else ''}{root.name}/{identifier[:8]}"
            roots.append((root, metadata, prefix, terminal))
    seen = set()
    for root, metadata, prefix, terminal in roots:
        root = root.resolve()
        entries = [
            {"path": f"{stream}.log", "stream": stream, "label": stream}
            for stream in ("stdout", "stderr")
        ]
        entries.append({"path": "worker.log", "stream": "activity", "label": "activity"})
        entries.extend(metadata.get("log_sources", []))
        _, declarations = _log_declarations(root, interval)
        entries.extend(declarations)
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("stream") not in {
                "stdout",
                "stderr",
                "activity",
            }:
                continue
            path = (root / entry.get("path", "")).resolve()
            if root not in path.parents or path in seen:
                continue
            seen.add(path)
            label = (
                f"{prefix}:{entry.get('label', path.name)}"
                if prefix
                else entry.get("label", path.name)
            )
            if not prefix and entry.get("path") == "stdout.log":
                label = "parent:stdout" if job.metadata.get("child_run_directories") else ""
            if not prefix and job.metadata.get("child_run_directories") and label == "stderr":
                label = "parent:stderr"
            yield JobLogSource(path, label, entry["stream"], terminal)


def job_log_sources(job: Job) -> dict[Path, str]:
    """Compatibility mapping over the shared typed log discovery API."""
    return {source.path: source.label for source in iter_job_log_sources(job)}


@dataclass
class LogCursor:
    """Read append/copy-back snapshots, deduplicating events per source and attempt."""

    offset: int = 0
    tail: bytes = b""
    pending: bytes = b""
    seen_events: set[tuple[str, str, int]] = field(default_factory=set)
    _event_order: deque = field(default_factory=deque)
    max_seen_events: int = 20000
    max_pending_bytes: int = 65536
    _high_water: OrderedDict = field(default_factory=OrderedDict)

    def read(self, path: Path, *, final: bool = False, max_bytes: int | None = None) -> list[str]:
        """Return complete new lines; preserve partial lines until a final read."""
        with path.open("rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            if size < self.offset:
                self.offset, self.tail, self.pending = 0, b"", b""
            elif self.tail:
                handle.seek(self.offset - len(self.tail))
                if handle.read(len(self.tail)) != self.tail:
                    self.offset, self.tail, self.pending = 0, b"", b""
            handle.seek(self.offset)
            data = self.pending + handle.read(max_bytes if max_bytes is not None else -1)
            self.offset = handle.tell()
            handle.seek(max(0, self.offset - 256))
            self.tail = handle.read(min(256, self.offset))
        final = final and self.offset >= size
        lines = data.splitlines(keepends=True)
        self.pending = b""
        if lines and not lines[-1].endswith((b"\n", b"\r")) and not final:
            self.pending = lines.pop()
        output = []
        for raw in lines:
            line = raw.decode("utf-8", errors="replace")
            event = _EVENT.search(line)
            if event:
                attempt = _ATTEMPT.search(line)
                session = _SESSION.search(line)
                key = (
                    attempt.group(1) if attempt else "",
                    session.group(1) if session else "",
                    int(event.group(1)),
                )
                session_key = key[:2]
                high = self._high_water.get(session_key, -1)
                if key in self.seen_events or key[2] <= high - self.max_seen_events:
                    continue
                self._high_water[session_key] = max(high, key[2])
                self._high_water.move_to_end(session_key)
                while len(self._high_water) > 1000:
                    self._high_water.popitem(last=False)
                self.seen_events.add(key)
                self._event_order.append(key)
                while len(self._event_order) > self.max_seen_events:
                    self.seen_events.discard(self._event_order.popleft())
            output.append(line)
        if len(self.pending) > self.max_pending_bytes:
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            output.append(decoder.decode(self.pending, final=False) + " [continued]\n")
            self.pending = decoder.getstate()[0]
        return output


@contextmanager
def worker_logging(
    logger_name: str,
    stream: TextIO,
    *,
    heartbeat_seconds: float = 30,
    job_id: str = "unknown",
    attempt_id: str | None = None,
    session_id: str | None = None,
    on_heartbeat: Callable[[], None] | None = None,
    event_filter: Callable[[logging.LogRecord], bool] | None = None,
    stage_name: Callable[[], str] | None = None,
) -> Iterator[logging.Handler]:
    """Capture worker events with UTC timestamps and heartbeat during quiet work."""
    logger = logging.getLogger(logger_name)
    previous_level, previous_propagate = logger.level, logger.propagate
    handler = logging.StreamHandler(stream)
    attempt, session, sequence = (
        attempt_id or "unmanaged",
        session_id or uuid4().hex,
        itertools.count(1),
    )
    activity = {"time": time.monotonic(), "message": "worker starting"}
    lock, stop = threading.Lock(), threading.Event()

    class Events(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            if event_filter is not None and not event_filter(record):
                return False
            with lock:
                record.event_sequence = next(sequence)
                record.worker_stage = json.dumps(stage_name() if stage_name else "")
                if not getattr(record, "heartbeat", False):
                    activity.update(time=time.monotonic(), message=record.getMessage()[:300])
            return True

    formatter = logging.Formatter(
        f"[%(asctime)sZ %(levelname)s attempt={attempt} job={job_id} session={session} "
        "event=%(event_sequence)d stage=%(worker_stage)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    handler.addFilter(Events())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    def heartbeat() -> None:
        while not stop.wait(heartbeat_seconds):
            if on_heartbeat is not None:
                on_heartbeat()
            with lock:
                elapsed = time.monotonic() - float(activity["time"])
                message = activity["message"]
            if elapsed >= heartbeat_seconds:
                logger.info(
                    "Still running; no new progress for %.0fs. Last event: %s",
                    elapsed,
                    message,
                    extra={"heartbeat": True},
                )

    thread = threading.Thread(target=heartbeat, name="caddforge-log-heartbeat", daemon=True)
    thread.start()
    try:
        yield handler
    finally:
        stop.set()
        thread.join()
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
