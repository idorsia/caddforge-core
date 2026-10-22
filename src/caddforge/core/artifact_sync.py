"""Resilient asynchronous copying of completed artifact files."""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterable
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from pathlib import Path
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
    ``on_published`` runs in that worker after each verified atomic copy, before
    its immutable source snapshot is removed. Use idempotent callbacks for
    policy-specific cleanup; callback failures are logged without undoing the
    successful publication or stopping other copies.
    """

    def __init__(
        self,
        *,
        interval_seconds: float = 5.0,
        on_published: Callable[[ArtifactCopy], None] | None = None,
        on_maintenance: Callable[[], bool] | None = None,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be greater than zero")
        self.interval_seconds = float(interval_seconds)
        self._on_published = on_published
        self._on_maintenance = on_maintenance
        self._condition = threading.Condition()
        self._finalize_lock = threading.Lock()
        self._pending: dict[Path, ArtifactCopy] = {}
        self._successors: dict[Path, ArtifactCopy] = {}
        self._preserved: set[Path] = set()
        self._copied: dict[Path, ArtifactCopy] = {}
        self._thread: threading.Thread | None = None
        self._accepting = True
        self._stopping = False
        self._final_report: ArtifactSyncReport | None = None
        self._owned_sources: set[Path] = set()
        self._in_flight: set[Path] = set()

    def __enter__(self) -> ArtifactSyncQueue:  # noqa: PYI034 - Python 3.10 without typing_extensions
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
                target=copy_context().run,
                args=(self._run,),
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
        preserve_pending: bool = False,
    ) -> None:
        """Queue immutable sources, optionally after other destination paths.

        ``replace_pending`` permits newer immutable snapshots to supersede a
        destination's previous snapshot. Producers must never mutate queued
        sources. Dependencies must be registered before their dependants.
        ``preserve_pending`` pins that snapshot until publication and coalesces
        newer updates into one successor, preventing publication starvation.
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
                if copy.destination in self._preserved and not preserve_pending:
                    raise ValueError(
                        "Cannot replace a destination with a different snapshot policy"
                    )
                existing = (
                    self._successors.get(copy.destination)
                    or self._pending.get(copy.destination)
                    or self._copied.get(copy.destination)
                )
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
                visiting.add(path)
                nodes = [updates.get(path) or self._successors.get(path) or self._pending.get(path)]
                if preserve_pending or path in self._preserved:
                    nodes.append(self._pending.get(path))
                for node in nodes:
                    if node is not None:
                        for dependency in node.depends_on:
                            visit(dependency)
                visiting.remove(path)
                visited.add(path)

            for path in updates:
                visit(path)
            for path, copy in updates.items():
                if preserve_pending:
                    self._preserved.add(path)
                if path in self._preserved and path in self._pending:
                    self._successors[path] = copy
                else:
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
        preserve_pending: bool = False,
    ) -> None:
        """Own an immutable local snapshot until copied or safely superseded.

        Only local snapshot I/O occurs in the producer. The worker removes
        acknowledged/superseded snapshots after any in-flight copy completes.
        Pending snapshots remain available for recovery after finalization.
        ``preserve_pending`` keeps one pinned generation and its latest successor.
        """
        snapshot = snapshot_directory / uuid4().hex / source.name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, snapshot)
        snapshot = snapshot.resolve()
        with self._condition:
            self._owned_sources.add(snapshot)
            try:
                self.enqueue_files(
                    [(snapshot, destination)],
                    depends_on=depends_on,
                    replace_pending=True,
                    preserve_pending=preserve_pending,
                )
            except Exception:
                self._owned_sources.discard(snapshot)
                snapshot.unlink(missing_ok=True)
                snapshot.parent.rmdir()
                raise
        if preserve_pending:
            self._cleanup_snapshots()

    def _cleanup_snapshots(self) -> None:
        with self._condition:
            retained = {
                copy.source for copy in (*self._pending.values(), *self._successors.values())
            } | self._in_flight
            disposable = self._owned_sources - retained
            self._owned_sources.difference_update(disposable)
        for source in disposable:
            try:
                source.unlink(missing_ok=True)
                source.parent.rmdir()
            except OSError:
                logger.debug("Unable to remove acknowledged snapshot %s", source, exc_info=True)

    def finalize(self) -> ArtifactSyncReport:
        """Drain finite queued generations and retry optional final maintenance."""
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
            while True:
                before = tuple(p.generation for p in self.report.pending)
                self._copy_pending_once()
                after = tuple(p.generation for p in self.report.pending)
                if not after or before == after:
                    break
            for attempt in range(3):
                if self._maintain():
                    break
                if attempt < 2:
                    time.sleep(min(self.interval_seconds, 1.0))

            with self._condition:
                copied = tuple(
                    sorted(self._copied.values(), key=lambda item: str(item.destination))
                )
                pending = self.report.pending
                self._final_report = ArtifactSyncReport(copied=copied, pending=pending)
                self._thread = None
                return self._final_report

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._pending and not self._stopping and self._on_maintenance is None:
                    self._condition.wait()
                if self._stopping:
                    return
            self._copy_pending_once()
            self._maintain()
            with self._condition:
                if self._stopping:
                    return
                self._condition.wait(self.interval_seconds)

    def _copy_pending_once(self) -> None:
        with self._condition:
            # Service a pinned commit and its finite dependency closure before
            # unrelated bulk files. New producer updates cannot extend that closure.
            nodes = dict(self._pending)
            ordered: dict[Path, ArtifactCopy] = {}

            def visit(path: Path) -> None:
                if path not in nodes or path in ordered:
                    return
                node = nodes[path]
                for dependency in node.depends_on:
                    visit(dependency)
                ordered[path] = node

            for path in self._preserved:
                visit(path)
            snapshot = tuple(ordered.values()) + tuple(
                copy for path, copy in nodes.items() if path not in ordered
            )
        promoted: set[Path] = set()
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
                except Exception as exc:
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
                        self._in_flight.discard(copy.source)
                    continue

                with self._condition:
                    current = self._pending.get(copy.destination)
                    if current is not None and current.generation == copy.generation:
                        completed = replace(current, error=None)
                        self._pending.pop(copy.destination, None)
                        self._copied[copy.destination] = completed
                        successor = self._successors.pop(copy.destination, None)
                        if successor is not None:
                            self._pending[copy.destination] = successor
                            self._copied.pop(copy.destination, None)
                            if copy.destination not in promoted:
                                deferred.append(successor)
                                promoted.add(copy.destination)
                        progressed = True
                # The immutable source remains available until snapshot cleanup.
                # Run even when a newer generation superseded this copy during
                # I/O: this exact generation was published successfully. Policy
                # callbacks must tolerate newer producer state and be idempotent.
                if self._on_published is not None:
                    try:
                        self._on_published(replace(copy, error=None))
                    except Exception:
                        logger.warning(
                            "Post-publication callback failed for %s",
                            copy.destination,
                            exc_info=True,
                        )
                with self._condition:
                    self._in_flight.discard(copy.source)
            if not progressed:
                break
            snapshot = tuple(deferred)
        self._cleanup_snapshots()

    def _maintain(self) -> bool:
        """Retry optional cleanup independently of artifact publication."""
        if self._on_maintenance is None:
            return True
        try:
            return self._on_maintenance()
        except Exception:
            logger.warning("Artifact maintenance remains incomplete", exc_info=True)
            return False

    @staticmethod
    def _copy_atomically(source: Path, destination: Path) -> None:
        # Compatibility shim for callers overriding the original queue copier.
        copy_verified(source, destination)

    @property
    def report(self) -> ArtifactSyncReport:
        """Return a thread-safe snapshot without stopping retries."""
        with self._condition:
            return ArtifactSyncReport(
                tuple(self._copied.values()), (*self._pending.values(), *self._successors.values())
            )

    @staticmethod
    def _files_match(source: Path, destination: Path) -> bool:
        return source.stat().st_size == destination.stat().st_size and file_sha256(
            source
        ) == file_sha256(destination)


def publish_closed_tree(source: Path, destination: Path) -> ArtifactSyncReport:
    """Publish a closed output tree using the shared verified artifact queue."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        return ArtifactSyncReport(copied=(), pending=())
    if source in destination.parents:
        raise ValueError("Output publication destination must not be inside its source")
    if not source.is_dir():
        raise FileNotFoundError(source)
    destination.mkdir(parents=True, exist_ok=True)
    for directory in source.rglob("*"):
        if directory.is_dir():
            (destination / directory.relative_to(source)).mkdir(parents=True, exist_ok=True)
    queue = ArtifactSyncQueue()
    try:
        queue.enqueue_files(
            (path, destination / path.relative_to(source))
            for path in source.rglob("*")
            if path.is_file()
        )
    finally:
        report = queue.finalize()
    return report
