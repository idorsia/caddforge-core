"""Resilient asynchronous copying of completed artifact files."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import logging
import os
from pathlib import Path
import shutil
import threading
from typing import Iterable
from uuid import uuid4

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArtifactCopy:
    """One immutable artifact file queued for persistent copy-back."""

    source: Path
    destination: Path
    group_id: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class ArtifactSyncReport:
    """Final state returned after an artifact sync queue is stopped."""

    copied: tuple[ArtifactCopy, ...]
    pending: tuple[ArtifactCopy, ...]

    @property
    def complete(self) -> bool:
        """Return whether every queued artifact was copied successfully."""
        return not self.pending


class ArtifactSyncQueue:
    """Copy completed files asynchronously and retry transient failures.

    Files are copied to a temporary file in the destination directory and then
    atomically published with :func:`os.replace`. Copy failures remain queued
    and are retried without interrupting the producer. ``finalize`` stops the
    worker, performs one final pass over unresolved files, and returns a report.
    """

    def __init__(self, *, interval_seconds: float = 5.0) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be greater than zero")
        self.interval_seconds = float(interval_seconds)
        self._condition = threading.Condition()
        self._finalize_lock = threading.Lock()
        self._pending: dict[Path, ArtifactCopy] = {}
        self._copied: dict[Path, ArtifactCopy] = {}
        self._thread: threading.Thread | None = None
        self._accepting = True
        self._stopping = False
        self._final_report: ArtifactSyncReport | None = None

    def __enter__(self) -> "ArtifactSyncQueue":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.finalize()

    def start(self) -> None:
        """Start the background worker if it is not already running."""
        with self._condition:
            if self._final_report is not None:
                raise RuntimeError("ArtifactSyncQueue has already been finalized")
            if self._thread is not None:
                return
            self._thread = threading.Thread(
                target=self._run,
                name="caddforge-artifact-sync",
                daemon=True,
            )
            self._thread.start()

    def enqueue_files(
        self,
        files: Iterable[tuple[Path, Path]],
        *,
        group_id: str | None = None,
    ) -> None:
        """Queue immutable source files for asynchronous copy-back."""
        copies: list[ArtifactCopy] = []
        for raw_source, raw_destination in files:
            source = Path(raw_source).resolve()
            destination = Path(raw_destination).resolve()
            if not source.is_file():
                raise ValueError(f"Artifact source is not a file: {source}")
            copies.append(ArtifactCopy(source, destination, group_id))

        self.start()
        with self._condition:
            if not self._accepting:
                raise RuntimeError("Cannot enqueue files after artifact sync finalization has started")
            for copy in copies:
                existing = self._pending.get(copy.destination) or self._copied.get(copy.destination)
                if existing is not None:
                    if existing.source != copy.source or existing.group_id != copy.group_id:
                        raise ValueError(
                            "Conflicting artifact destination registration: "
                            f"{copy.destination}"
                        )
                    continue
                self._pending[copy.destination] = copy
            self._condition.notify_all()

    def finalize(self) -> ArtifactSyncReport:
        """Stop retrying, make one final copy pass, and return queue state."""
        with self._finalize_lock:
            with self._condition:
                if self._final_report is not None:
                    return self._final_report
                self._accepting = False
                self._stopping = True
                thread = self._thread
                self._condition.notify_all()

            if thread is not None:
                thread.join()
            self._copy_pending_once()

            with self._condition:
                copied = tuple(sorted(self._copied.values(), key=lambda item: str(item.destination)))
                pending = tuple(sorted(self._pending.values(), key=lambda item: str(item.destination)))
                self._final_report = ArtifactSyncReport(copied=copied, pending=pending)
                self._thread = None
                return self._final_report

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._pending and not self._stopping:
                    self._condition.wait()
                if self._stopping:
                    return
            self._copy_pending_once()
            with self._condition:
                if self._stopping:
                    return
                self._condition.wait(self.interval_seconds)

    def _copy_pending_once(self) -> None:
        with self._condition:
            snapshot = tuple(self._pending.values())
        for copy in snapshot:
            try:
                self._copy_atomically(copy.source, copy.destination)
            except Exception as exc:  # noqa: BLE001 - retrying is the contract
                logger.warning(
                    "Artifact copy failed for %s -> %s; it remains queued",
                    copy.source,
                    copy.destination,
                    exc_info=True,
                )
                with self._condition:
                    current = self._pending.get(copy.destination)
                    if current is not None and current.source == copy.source:
                        self._pending[copy.destination] = replace(current, error=str(exc))
                continue

            with self._condition:
                current = self._pending.get(copy.destination)
                if current is not None and current.source == copy.source:
                    completed = replace(current, error=None)
                    self._pending.pop(copy.destination, None)
                    self._copied[copy.destination] = completed

    @staticmethod
    def _copy_atomically(source: Path, destination: Path) -> None:
        if source == destination:
            return
        if destination.is_file() and ArtifactSyncQueue._files_match(source, destination):
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.parent / (
            f".{destination.name}.caddforge-sync-{uuid4().hex}.tmp"
        )
        try:
            shutil.copyfile(source, temporary)
            if temporary.stat().st_size != source.stat().st_size:
                raise OSError(
                    f"Copied artifact size mismatch for {source} -> {destination}"
                )
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _files_match(source: Path, destination: Path) -> bool:
        if source.stat().st_size != destination.stat().st_size:
            return False

        def digest(path: Path) -> bytes:
            hasher = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(chunk)
            return hasher.digest()

        return digest(source) == digest(destination)
