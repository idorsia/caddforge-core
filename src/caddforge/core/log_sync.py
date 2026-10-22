"""Resilient periodic log-syncing helper for long-running tools.

This module provides :class:`LogSync`, a small, reusable context manager that
periodically copies runtime log files (for example ``stdout.log`` and
``stderr.log``) from a node-local scratch directory to a shared, persistent job
directory while a long-running stage executes. It is intentionally generic: it
copies a list of source files to a list of destination files on a fixed
interval and tolerates transient copy failures without ever interrupting the
running stage.

The helper lives in ``caddforge-core`` so that any long-running tool (MD, QM,
FEP, and future tools) can adopt the same progress-syncing behavior rather than
re-implementing it per tool.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LogSyncReport:
    """Best-effort state of a log synchronization session."""

    copied: tuple[Path, ...]
    pending: tuple[Path, ...]

    @property
    def complete(self) -> bool:
        """Return whether every configured destination was synchronized."""
        return not self.pending


class LogSync:
    """Periodically and resiliently copy log files from scratch to a job dir.

    ``LogSync`` is used as a context manager. On entry it starts a daemon thread
    that copies each configured source file to its paired destination file once
    per ``interval_seconds``. Any error raised by an individual copy operation is
    caught and logged as a warning; it is never re-raised, and the sync loop
    continues to the next interval. On exit (whether the wrapped block completed
    successfully or raised) the thread is signalled to stop, joined, and one
    final copy of every source to its destination is performed so the
    destination reflects the final state of the run.

    When there is nothing to copy back (every source equals its paired
    destination, as happens on the local / no-scratch execution path), the
    helper is a no-op: no thread is started and no copy is performed.

    Attributes:
        sources: Source log-file paths to copy from (typically under scratch).
        destinations: Destination log-file paths to copy to (typically the job
            directory). Paired positionally with ``sources``.
        interval_seconds: Seconds to wait between periodic copy passes.

    Example:
        >>> with LogSync(
        ...     sources=[scratch / "stdout.log", scratch / "stderr.log"],
        ...     destinations=[job_dir / "stdout.log", job_dir / "stderr.log"],
        ...     interval_seconds=30,
        ... ):
        ...     run_long_stage()
    """

    def __init__(
        self,
        *,
        sources: list[Path],
        destinations: list[Path],
        interval_seconds: int,
        atomic: bool = False,
    ) -> None:
        """Initialize the log-sync helper.

        Args:
            sources: Source log-file paths to copy from.
            destinations: Destination log-file paths to copy to, paired
                positionally with ``sources``.
            interval_seconds: Seconds to wait between periodic copy passes.
            atomic: Publish each copied snapshot with ``os.replace``. This is
                appropriate for structured snapshots, but should remain false
                for destinations held open by a scheduler or another process.

        Raises:
            ValueError: If ``sources`` and ``destinations`` differ in length.
        """
        if len(sources) != len(destinations):
            raise ValueError(
                "sources and destinations must have the same length "
                f"(got {len(sources)} and {len(destinations)})"
            )
        self.sources = [Path(src) for src in sources]
        self.destinations = [Path(dst) for dst in destinations]
        self.interval_seconds = interval_seconds
        self.atomic = atomic

        # Only pairs whose source and destination differ need copying. When
        # every pair is identical (local / no-scratch path) there is nothing to
        # do and the helper stays a no-op.
        self._pairs: list[tuple[Path, Path]] = [
            (src, dst)
            for src, dst in zip(self.sources, self.destinations)
            if src != dst
        ]
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self._copied: set[Path] = set()

    def __enter__(self) -> "LogSync":
        """Start the periodic sync thread and return the helper.

        No thread is started when there is nothing to copy back (every source
        equals its paired destination).

        Returns:
            LogSync: This instance, for use as a context manager.
        """
        if not self._pairs:
            return self

        self._thread = threading.Thread(
            target=self._run_loop,
            name="caddforge-log-sync",
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Stop the sync thread, join it, and perform one final copy.

        The final copy runs regardless of whether the wrapped block succeeded or
        raised, so the destination log files reflect the final state of the run.

        Args:
            exc_type: Exception type raised in the wrapped block, if any.
            exc: Exception instance raised in the wrapped block, if any.
            tb: Traceback of the exception raised in the wrapped block, if any.
        """
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        # Final copy so the destination reflects the final log state, even on
        # failure. No-op when there is nothing to copy back.
        self._copy_all()

    def _run_loop(self) -> None:
        """Copy all source files on each interval until signalled to stop."""
        while not self._stop_event.wait(self.interval_seconds):
            self._copy_all()

    def _copy_all(self) -> None:
        """Copy every differing source to its destination, tolerating errors.

        Each copy is attempted independently. A failure of one copy is logged as
        a warning and never raised, and the remaining copies still proceed.
        """
        for src, dst in self._pairs:
            try:
                if not src.exists():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                if self.atomic:
                    self._copy_atomically(src, dst)
                else:
                    shutil.copyfile(src, dst)
                with self._state_lock:
                    self._copied.add(dst)
            except Exception:  # noqa: BLE001 - resilience is the point
                with self._state_lock:
                    self._copied.discard(dst)
                logger.warning(
                    "Log sync copy failed for %s -> %s; will retry on next interval",
                    src,
                    dst,
                    exc_info=True,
                )

    @staticmethod
    def _copy_atomically(source: Path, destination: Path) -> None:
        """Copy a complete snapshot without exposing a partial destination."""
        temporary = destination.parent / (
            f".{destination.name}.caddforge-log-sync-{uuid4().hex}.tmp"
        )
        try:
            shutil.copyfile(source, temporary)
            if temporary.stat().st_size != source.stat().st_size:
                raise OSError(
                    f"Copied log size mismatch for {source} -> {destination}"
                )
            os.replace(temporary, destination)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def flush(self) -> LogSyncReport:
        """Attempt a synchronous copy before a producer removes its scratch files."""
        self._copy_all()
        return self.report

    @property
    def report(self) -> LogSyncReport:
        """Return the latest copy state without raising for failed destinations."""
        configured = {dst for _, dst in self._pairs}
        with self._state_lock:
            copied = set(self._copied)
        pending = configured - copied
        return LogSyncReport(
            copied=tuple(sorted(copied, key=str)),
            pending=tuple(sorted(pending, key=str)),
        )
