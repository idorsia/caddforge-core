from __future__ import annotations

from pathlib import Path
import shutil
import time

import pytest

from caddforge.core.artifact_sync import ArtifactSyncQueue


def _wait_until(predicate, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not met before timeout")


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
