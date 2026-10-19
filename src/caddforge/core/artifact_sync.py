"""Resilient asynchronous copying of completed artifact files."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
import os
from pathlib import Path
import shutil
import threading
from typing import Iterable
from uuid import uuid4

from .filesystem import copy_verified, file_sha256

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArtifactCopy:
    """One immutable artifact file queued for persistent copy-back."""

    source: Path
    destination: Path
    group_id: str | None = None
    error: str | None = None
    depends_on: tuple[Path, ...] = ()
    generation: str = field(default_factory=lambda: uuid4().hex, compare=False)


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
        self._owned_sources: set[Path] = set()
        self._in_flight: set[Path] = set()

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
        depends_on: Iterable[Path] = (),
        replace_pending: bool = False,
    ) -> None:
        """Queue immutable sources, optionally after other destination paths.

        ``replace_pending`` permits newer immutable snapshots to supersede a
        destination's previous snapshot. Producers must never mutate queued
        sources. Dependencies must be registered before their dependants.
        """
        dependencies = tuple(Path(os.path.abspath(p)) for p in depends_on)
        copies: list[ArtifactCopy] = []
        for raw_source, raw_destination in files:
            source = Path(raw_source).resolve()
            # Destination resolution must not access an unavailable share in
            # the producer thread. All destination I/O belongs to the worker.
            destination = Path(os.path.abspath(raw_destination))
            if not source.is_file():
                raise ValueError(f"Artifact source is not a file: {source}")
            if destination in dependencies:
                raise ValueError("An artifact cannot depend on itself")
            copies.append(ArtifactCopy(source, destination, group_id, depends_on=dependencies))

        self.start()
        with self._condition:
            if not self._accepting:
                raise RuntimeError(
                    "Cannot enqueue files after artifact sync finalization has started"
                )
            if any(path not in self._pending and path not in self._copied for path in dependencies):
                raise ValueError("Artifact dependencies must be registered first")
            updates: dict[Path, ArtifactCopy] = {}
            for copy in copies:
                existing = self._pending.get(copy.destination) or self._copied.get(copy.destination)
                if existing is not None:
                    same = (existing.source, existing.group_id, existing.depends_on) == (
                        copy.source,
                        copy.group_id,
                        copy.depends_on,
                    )
                    if same:
                        continue
                    if not replace_pending:
                        raise ValueError(
                            f"Conflicting artifact destination registration: {copy.destination}"
                        )
                updates[copy.destination] = copy
            visiting: set[Path] = set()
            visited: set[Path] = set()

            def visit(path: Path) -> None:
                if path in visiting:
                    raise ValueError("Artifact dependency cycle")
                if path in visited:
                    return
                node = updates.get(path) or self._pending.get(path)
                if node is None:
                    return
                visiting.add(path)
                for dependency in node.depends_on:
                    visit(dependency)
                visiting.remove(path)
                visited.add(path)

            for path in updates:
                visit(path)
            for path, copy in updates.items():
                self._copied.pop(path, None)
                self._pending[path] = copy
            self._condition.notify_all()

    def enqueue_snapshot(
        self,
        source: Path,
        destination: Path,
        *,
        snapshot_directory: Path,
        depends_on: Iterable[Path] = (),
    ) -> None:
        """Own an immutable local snapshot until copied or safely superseded.

        Only local snapshot I/O occurs in the producer. The worker removes
        acknowledged/superseded snapshots after any in-flight copy completes.
        Pending snapshots remain available for recovery after finalization.
        """
        snapshot = snapshot_directory / uuid4().hex / source.name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, snapshot)
        snapshot = snapshot.resolve()
        with self._condition:
            self._owned_sources.add(snapshot)
            try:
                self.enqueue_files(
                    [(snapshot, destination)], depends_on=depends_on, replace_pending=True
                )
            except Exception:
                self._owned_sources.discard(snapshot)
                snapshot.unlink(missing_ok=True)
                snapshot.parent.rmdir()
                raise

    def _cleanup_snapshots(self) -> None:
        with self._condition:
            retained = {copy.source for copy in self._pending.values()} | self._in_flight
            disposable = self._owned_sources - retained
            self._owned_sources.difference_update(disposable)
        for source in disposable:
            try:
                source.unlink(missing_ok=True)
                source.parent.rmdir()
            except OSError:
                logger.debug("Unable to remove acknowledged snapshot %s", source, exc_info=True)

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
            # Dependencies are registered first, so one ordered pass can also
            # flush arbitrarily deep dependency chains after the worker exits.
            self._copy_pending_once()

            with self._condition:
                copied = tuple(
                    sorted(self._copied.values(), key=lambda item: str(item.destination))
                )
                pending = tuple(
                    sorted(self._pending.values(), key=lambda item: str(item.destination))
                )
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
        while snapshot:
            deferred = []
            progressed = False
            for copy in snapshot:
                with self._condition:
                    current = self._pending.get(copy.destination)
                    if current is None or current.generation != copy.generation:
                        continue
                    if any(path not in self._copied for path in copy.depends_on):
                        deferred.append(copy)
                        continue
                try:
                    with self._condition:
                        self._in_flight.add(copy.source)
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
                        if current is not None and current.generation == copy.generation:
                            self._pending[copy.destination] = replace(current, error=str(exc))
                    continue
                finally:
                    with self._condition:
                        self._in_flight.discard(copy.source)

                with self._condition:
                    current = self._pending.get(copy.destination)
                    if current is not None and current.generation == copy.generation:
                        completed = replace(current, error=None)
                        self._pending.pop(copy.destination, None)
                        self._copied[copy.destination] = completed
                        progressed = True
            if not progressed:
                break
            snapshot = tuple(deferred)
        self._cleanup_snapshots()

    @staticmethod
    def _copy_atomically(source: Path, destination: Path) -> None:
        # Compatibility shim for callers overriding the original queue copier.
        copy_verified(source, destination)

    @property
    def report(self) -> ArtifactSyncReport:
        """Return a thread-safe snapshot without stopping retries."""
        with self._condition:
            return ArtifactSyncReport(tuple(self._copied.values()), tuple(self._pending.values()))

    @staticmethod
    def _files_match(source: Path, destination: Path) -> bool:
        return source.stat().st_size == destination.stat().st_size and file_sha256(
            source
        ) == file_sha256(destination)
