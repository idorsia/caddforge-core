"""Shared job log discovery, resilient cursors and timestamped worker events."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import itertools
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Iterator, TextIO
from uuid import uuid4

from .job import Job

_EVENT = re.compile(r"\bevent=(\d+)\b")
_ATTEMPT = re.compile(r"\battempt=([\w-]+)\b")


def job_log_sources(job: Job) -> dict[Path, str]:
    """Discover graph children from persisted metadata, without tool knowledge."""
    root = Path(job.run_directory)
    children = job.metadata.get("child_run_directories", {})
    if not children:
        return {root / "stdout.log": ""}
    sources = {
        root / "stdout.log": "parent:stdout", root / "stderr.log": "parent:stderr"
    }
    for identifier, directory in children.items():
        directory = Path(directory)
        label = f"{directory.name}/{identifier[:8]}"
        for stream in ("stdout", "stderr"):
            sources[directory / f"{stream}.log"] = f"{label}:{stream}"
    return sources


@dataclass
class LogCursor:
    """Read append/copy-back snapshots, deduplicating events per source and attempt."""

    offset: int = 0
    tail: bytes = b""
    pending: bytes = b""
    seen_events: set[tuple[str, int]] = field(default_factory=set)

    def read(self, path: Path, *, final: bool = False) -> list[str]:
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
            data = self.pending + handle.read()
            self.offset = handle.tell()
            handle.seek(max(0, self.offset - 256))
            self.tail = handle.read(min(256, self.offset))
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
                key = (attempt.group(1) if attempt else "", int(event.group(1)))
                if key in self.seen_events:
                    continue
                self.seen_events.add(key)
            output.append(line)
        return output


@contextmanager
def worker_logging(
    logger_name: str, stream: TextIO, *, heartbeat_seconds: float = 30
) -> Iterator[None]:
    """Capture worker events with UTC timestamps and heartbeat during quiet work."""
    logger = logging.getLogger(logger_name)
    previous_level, previous_propagate = logger.level, logger.propagate
    handler = logging.StreamHandler(stream)
    attempt, sequence = uuid4().hex, itertools.count(1)
    activity = {"time": time.monotonic(), "message": "worker starting"}
    lock, stop = threading.Lock(), threading.Event()

    class Events(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            with lock:
                record.event_sequence = next(sequence)
                if not getattr(record, "heartbeat", False):
                    activity.update(time=time.monotonic(), message=record.getMessage()[:300])
            return True

    formatter = logging.Formatter(
        f"[%(asctime)sZ %(levelname)s attempt={attempt} "
        "event=%(event_sequence)d] %(message)s",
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
            with lock:
                elapsed = time.monotonic() - float(activity["time"])
                message = activity["message"]
            if elapsed >= heartbeat_seconds:
                logger.info(
                    "Still running; no new progress for %.0fs. Last event: %s",
                    elapsed, message, extra={"heartbeat": True},
                )

    thread = threading.Thread(target=heartbeat, name="caddforge-log-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
