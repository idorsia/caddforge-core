from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest

from caddforge.core.artifact_sync import ArtifactSyncQueue


def _wait_until(predicate, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not met before timeout")


def test_publication_hook_waits_for_verified_dependencies_and_owns_snapshot(tmp_path, monkeypatch):
    source = tmp_path / "source.json"
    source.write_text("committed generation")
    data = tmp_path / "checkpoint"
    data.write_text("state")
    destination = tmp_path / "published"
    published = []
    real_copy = ArtifactSyncQueue._copy_atomically
    available = False

    def copy(src, dst):
        if not available:
            raise OSError("share offline")
        real_copy(src, dst)

    def on_published(item):
        assert item.source.read_bytes() == item.destination.read_bytes()
        assert item.error is None
        published.append(item.destination.name)
        if item.destination.name == "commit.json":
            assert (destination / "checkpoint").read_text() == "state"
            raise OSError("cleanup denied")  # Must not stop subsequent publications.

    monkeypatch.setattr(ArtifactSyncQueue, "_copy_atomically", staticmethod(copy))
    queue = ArtifactSyncQueue(on_published=on_published)
    monkeypatch.setattr(queue, "start", lambda: None)
    queue.enqueue_files([(data, destination / "checkpoint")])
    queue.enqueue_snapshot(
        source, destination / "commit.json", snapshot_directory=tmp_path / ".snapshots",
        depends_on=[destination / "checkpoint"],
    )
    queue._copy_pending_once()
    assert not published
    source.write_text("uncommitted producer generation")
    queue.enqueue_files([(source, destination / "later.json")])
    available = True
    assert queue.finalize().complete
    assert set(published) == {"checkpoint", "commit.json", "later.json"}
    assert (destination / "commit.json").read_text() == "committed generation"
    assert not list((tmp_path / ".snapshots").glob("*/*"))


def test_artifact_sync_retries_without_blocking_producer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "scratch" / "pose.sdf"
    destination = tmp_path / "job" / "pose.sdf"
    source.parent.mkdir()
    source.write_text("pose", encoding="utf-8")
    real_copyfile = shutil.copyfile
    attempts = 0

    def flaky_copyfile(src: Path, dst: Path):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("share unavailable")
        return real_copyfile(src, dst)

    monkeypatch.setattr("caddforge.core.artifact_sync.shutil.copyfile", flaky_copyfile)
    queue = ArtifactSyncQueue(interval_seconds=0.01)
    queue.enqueue_files([(source, destination)], group_id="ligand-1")
    _wait_until(destination.exists)

    report = queue.finalize()
    assert report.complete
    assert attempts >= 2
    assert destination.read_text(encoding="utf-8") == "pose"
    assert report.copied[0].group_id == "ligand-1"


def test_finalize_reports_unresolved_files_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "scratch" / "pose.sdf"
    destination = tmp_path / "job" / "pose.sdf"
    source.parent.mkdir()
    source.write_text("pose", encoding="utf-8")

    def unavailable(*_args):
        raise OSError("share unavailable")

    monkeypatch.setattr("caddforge.core.artifact_sync.shutil.copyfile", unavailable)
    queue = ArtifactSyncQueue(interval_seconds=60)
    queue.enqueue_files([(source, destination)], group_id="ligand-1")
    report = queue.finalize()

    assert not report.complete
    assert report.pending[0].destination == destination.resolve()
    assert report.pending[0].error == "share unavailable"
    assert queue.finalize() is report


def test_failed_atomic_copy_does_not_replace_existing_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "scratch" / "pose.sdf"
    destination = tmp_path / "job" / "pose.sdf"
    source.parent.mkdir()
    destination.parent.mkdir()
    source.write_text("new pose", encoding="utf-8")
    destination.write_text("old pose", encoding="utf-8")

    def partial_copy(_src: Path, dst: Path):
        Path(dst).write_text("partial", encoding="utf-8")
        raise OSError("interrupted")

    monkeypatch.setattr("caddforge.core.artifact_sync.shutil.copyfile", partial_copy)
    queue = ArtifactSyncQueue(interval_seconds=60)
    queue.enqueue_files([(source, destination)])
    report = queue.finalize()

    assert not report.complete
    assert destination.read_text(encoding="utf-8") == "old pose"
    assert not list(destination.parent.glob(".*.caddforge-sync-*.tmp"))


def test_identical_existing_destination_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "scratch" / "log.txt"
    destination = tmp_path / "job" / "log.txt"
    source.parent.mkdir()
    destination.parent.mkdir()
    source.write_text("already synced", encoding="utf-8")
    destination.write_text("already synced", encoding="utf-8")

    def unexpected_copy(*_args):
        raise AssertionError("identical destination should not be recopied")

    monkeypatch.setattr("caddforge.core.artifact_sync.shutil.copyfile", unexpected_copy)
    queue = ArtifactSyncQueue(interval_seconds=60)
    queue.enqueue_files([(source, destination)], group_id="ligand-log")
    report = queue.finalize()

    assert report.complete
    assert destination.read_text(encoding="utf-8") == "already synced"


def test_enqueue_validates_sources_and_destination_conflicts(tmp_path: Path) -> None:
    queue = ArtifactSyncQueue(interval_seconds=60)
    with pytest.raises(ValueError, match="not a file"):
        queue.enqueue_files([(tmp_path / "missing", tmp_path / "out")])

    first = tmp_path / "first"
    second = tmp_path / "second"
    first.write_text("one", encoding="utf-8")
    second.write_text("two", encoding="utf-8")
    destination = tmp_path / "out"
    queue.enqueue_files([(first, destination)], group_id="one")
    with pytest.raises(ValueError, match="Conflicting"):
        queue.enqueue_files([(second, destination)], group_id="two")
    queue.finalize()


def test_dependent_snapshot_waits_for_verified_files_and_recovers(tmp_path, monkeypatch):
    import threading

    available, attempted = threading.Event(), threading.Event()
    data, manifest = tmp_path / "chunk", tmp_path / "manifest"
    data.write_text("data")
    manifest.write_text("commit")
    destination = tmp_path / "shared"
    real = ArtifactSyncQueue._copy_atomically

    def flaky(source, target):
        if target.name == "chunk" and not available.is_set():
            attempted.set()
            raise OSError("share offline")
        real(source, target)

    monkeypatch.setattr(ArtifactSyncQueue, "_copy_atomically", staticmethod(flaky))
    queue = ArtifactSyncQueue(interval_seconds=0.01)
    try:
        queue.enqueue_files([(data, destination / "chunk")])
        queue.enqueue_files(
            [(manifest, destination / "manifest")], depends_on=[destination / "chunk"]
        )
        assert attempted.wait(2)
        assert not (destination / "manifest").exists()
        available.set()
        _wait_until(lambda: (destination / "manifest").exists())
    finally:
        report = queue.finalize()
    assert report.complete
    assert (destination / "chunk").read_text() == "data"


def test_final_flush_orders_superseded_snapshot_after_new_dependency(tmp_path, monkeypatch):
    queue = ArtifactSyncQueue()
    monkeypatch.setattr(queue, "start", lambda: None)
    for name in ("a", "b", "old", "new"):
        (tmp_path / name).write_text(name)
    out = tmp_path / "out"
    queue.enqueue_files([(tmp_path / "a", out / "a")])
    queue.enqueue_files([(tmp_path / "old", out / "commit")], depends_on=[out / "a"])
    queue.enqueue_files([(tmp_path / "b", out / "b")])
    queue.enqueue_files(
        [(tmp_path / "new", out / "commit")],
        depends_on=[out / "a", out / "b"],
        replace_pending=True,
    )
    report = queue.finalize()
    assert report.complete
    assert (out / "commit").read_text() == "new"


def test_equal_size_corruption_is_not_published(tmp_path, monkeypatch):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.write_text("good")
    destination.write_text("old!")

    def corrupt(src, dst):
        Path(dst).write_text("bad!")

    monkeypatch.setattr("caddforge.core.artifact_sync.shutil.copyfile", corrupt)
    with pytest.raises(OSError, match="checksum"):
        ArtifactSyncQueue._copy_atomically(source, destination)
    assert destination.read_text() == "old!"


def test_dependency_validation(tmp_path):
    source = tmp_path / "source"
    source.write_text("x")
    queue = ArtifactSyncQueue()
    with pytest.raises(ValueError, match="itself"):
        queue.enqueue_files([(source, tmp_path / "out")], depends_on=[tmp_path / "out"])
    with pytest.raises(ValueError, match="registered"):
        queue.enqueue_files([(source, tmp_path / "out")], depends_on=[tmp_path / "missing"])
    queue.finalize()


def test_superseding_snapshot_during_copy_publishes_latest(tmp_path, monkeypatch):
    import threading

    started, release = threading.Event(), threading.Event()
    old, new, destination = tmp_path / "old", tmp_path / "new", tmp_path / "shared/commit"
    old.write_text("old")
    new.write_text("new")
    real = ArtifactSyncQueue._copy_atomically

    def pause_old(source, target):
        if source == old:
            started.set()
            assert release.wait(2)
        real(source, target)

    monkeypatch.setattr(ArtifactSyncQueue, "_copy_atomically", staticmethod(pause_old))
    queue = ArtifactSyncQueue(interval_seconds=0.01)
    try:
        queue.enqueue_files([(old, destination)])
        assert started.wait(2)
        queue.enqueue_files([(new, destination)], replace_pending=True)
    finally:
        release.set()
        report = queue.finalize()
    assert report.complete
    assert destination.read_text() == "new"
    assert report.copied[0].source == new


def test_replacement_cannot_create_dependency_cycle(tmp_path, monkeypatch):
    queue = ArtifactSyncQueue()
    monkeypatch.setattr(queue, "start", lambda: None)
    first, second = tmp_path / "first", tmp_path / "second"
    first.write_text("a")
    second.write_text("b")
    a, b = tmp_path / "out/a", tmp_path / "out/b"
    queue.enqueue_files([(first, a)])
    queue.enqueue_files([(second, b)], depends_on=[a])
    with pytest.raises(ValueError, match="cycle"):
        queue.enqueue_files([(first, a)], depends_on=[b], replace_pending=True)
    assert queue.finalize().complete


def test_same_source_replacement_during_copy_waits_for_new_dependency(tmp_path, monkeypatch):
    queue = ArtifactSyncQueue()
    monkeypatch.setattr(queue, "start", lambda: None)
    source, data = tmp_path / "manifest", tmp_path / "data"
    source.write_text("manifest")
    data.write_text("data")
    out, dependency = tmp_path / "out/manifest", tmp_path / "out/data"
    queue.enqueue_files([(source, out)])
    queue.enqueue_files([(data, dependency)])
    copied = []

    def copy(src, dst):
        if dst == out:
            queue.enqueue_files([(source, out)], depends_on=[dependency], replace_pending=True)
            copied.append(dst)
        else:
            raise OSError("offline")

    monkeypatch.setattr(queue, "_copy_atomically", copy)
    queue._copy_pending_once()
    assert out not in {entry.destination for entry in queue.report.copied}
    assert len(queue.report.pending) == 2
    assert queue.finalize().pending


def test_owned_snapshots_prune_success_and_keep_pending(tmp_path, monkeypatch):
    queue = ArtifactSyncQueue()
    monkeypatch.setattr(queue, "start", lambda: None)
    source = tmp_path / "manifest.json"
    source.write_text("old")
    queue.enqueue_snapshot(source, tmp_path / "out", snapshot_directory=tmp_path / "snapshots")
    old = queue.report.pending[0].source
    source.write_text("new")
    queue.enqueue_snapshot(source, tmp_path / "out", snapshot_directory=tmp_path / "snapshots")
    latest = queue.report.pending[0].source
    assert old.read_text() == "old"
    assert latest.read_text() == "new"
    assert queue.finalize().complete
    assert not old.exists() and not latest.exists()
    assert (tmp_path / "out").read_text() == "new"


def test_owned_snapshot_remains_available_after_failed_final_publication(tmp_path, monkeypatch):
    queue = ArtifactSyncQueue()
    monkeypatch.setattr(queue, "start", lambda: None)
    source = tmp_path / "manifest.json"
    source.write_text("checkpoint record")
    queue.enqueue_snapshot(
        source, tmp_path / "share/manifest.json", snapshot_directory=tmp_path / "snapshots"
    )

    def fail(*args):
        raise OSError("share offline")

    monkeypatch.setattr(queue, "_copy_atomically", fail)
    report = queue.finalize()
    assert not report.complete
    assert report.pending[0].source.read_text() == "checkpoint record"


def test_pinned_journal_advances_during_continuous_production(tmp_path, monkeypatch):
    import json

    source = tmp_path / "journal.json"
    target = tmp_path / "share/journal.json"
    published = []
    queue = ArtifactSyncQueue(
        on_published=lambda item: (
            published.append(json.loads(item.source.read_text())["step"])
            if item.destination == target
            else None
        )
    )
    monkeypatch.setattr(queue, "start", lambda: None)
    real_copy = queue._copy_atomically

    def produce(step):
        data = tmp_path / f"data-{step}"
        data.write_text(str(step))
        queue.enqueue_files([(data, tmp_path / "share" / data.name)])
        source.write_text(json.dumps({"step": step}))
        queue.enqueue_snapshot(
            source,
            target,
            snapshot_directory=tmp_path / ".snapshots",
            depends_on=[tmp_path / "share" / data.name],
            preserve_pending=True,
        )
        assert len([p for p in queue.report.pending if p.destination == target]) <= 2

    latest = 1
    producing = True

    def copy(src, dst):
        nonlocal latest
        real_copy(src, dst)
        if producing and dst.name.startswith("data-") and latest < 12:
            latest += 1
            produce(latest)

    monkeypatch.setattr(queue, "_copy_atomically", copy)
    produce(1)
    for _ in range(10):
        queue._copy_pending_once()
    assert len(published) >= 5
    assert published == sorted(set(published))
    producing = False
    assert queue.finalize().complete
    assert json.loads(target.read_text())["step"] == latest
    assert not list((tmp_path / ".snapshots").glob("*/*"))


def test_maintenance_runs_when_idle_and_retries_at_finalize(tmp_path):
    import threading
    from contextvars import ContextVar

    observed = ContextVar("worker-context", default="missing")
    observed.set("current-job")
    first, recovered = threading.Event(), threading.Event()
    calls = []

    def maintain():
        calls.append(observed.get())
        first.set()
        if len(calls) > 1:
            recovered.set()
        return len(calls) > 1

    queue = ArtifactSyncQueue(interval_seconds=0.01, on_maintenance=maintain)
    queue.start()
    assert first.wait(2) and recovered.wait(2)
    assert queue.finalize().complete
    assert set(calls) == {"current-job"}

    attempts = []
    final = ArtifactSyncQueue(
        interval_seconds=0.01, on_maintenance=lambda: attempts.append(1) or len(attempts) >= 3
    )
    assert final.finalize().complete
    assert len(attempts) == 3
