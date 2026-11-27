from __future__ import annotations


def test_recent_zombie_owner_does_not_block_coordinator_recovery(tmp_path):
    """An unreaped stopped coordinator cannot release or advance its lock."""
    import json
    import subprocess
    import sys
    import time
    from pathlib import Path
    import caddforge.core.job_registry as module
    if not Path("/proc/self/stat").exists():
        import pytest
        pytest.skip("Linux process-state qualification")
    registry = tmp_path / "registry.sqlite"
    lock = module._lock_path(registry)
    lock.mkdir()
    module._write_lock_owner(lock, registry, "stopped-owner")
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        for _ in range(200):
            if not module._pid_is_alive(process.pid):
                break
            time.sleep(0.01)
        assert not module._pid_is_alive(process.pid)
        owner = module._read_lock_owner(lock)
        owner.update(pid=process.pid, start_ticks=None)
        (lock / "owner.json").write_text(json.dumps(owner))
        with module._registry_lock(registry, timeout_seconds=1, stale_seconds=300):
            assert module._read_lock_owner(lock)["token"] != "stopped-owner"
    finally:
        process.wait(timeout=5)


def test_reused_pid_does_not_own_an_earlier_registry_lock(monkeypatch):
    import caddforge.core.job_registry as module
    import caddforge.core.execution_state as execution
    monkeypatch.setattr(module, "_pid_is_alive", lambda pid: True)
    monkeypatch.setattr(execution, "process_start_ticks", lambda pid: "new-process")
    assert not module._is_same_host_live_owner({"hostname": module._HOSTNAME, "pid": 123, "start_ticks": "old-process"})

import json
import multiprocessing
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from queue import Empty

import pytest

from caddforge.core import job_registry as registry_module
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import (
    DEFAULT_REGISTRY_ATTEMPTS,
    JobRegistryError,
    delete_job,
    get_job,
    initialize_registry,
    list_jobs,
    record_job,
    update_status,
)


def _registry_stress_worker(
    registry_path: str,
    worker_index: int,
    iterations: int,
    queue: multiprocessing.Queue,
) -> None:
    try:
        registry = Path(registry_path)
        for index in range(iterations):
            job_id = f"stress-{worker_index}-{index}"
            job = Job(id=job_id, tool_name="demo", backend="local")
            record_job(job, registry_path=registry)
            update_status(job_id, JobStatus.COMPLETED, registry_path=registry)
            loaded = get_job(job_id, registry_path=registry)
            if loaded is None or loaded.status != JobStatus.COMPLETED:
                queue.put(f"Unexpected registry state for {job_id}: {loaded}")
                return
        queue.put(None)
    except Exception as exc:  # pragma: no cover - exercised in child processes
        queue.put(repr(exc))


def test_job_registry_roundtrip(tmp_path: Path) -> None:
    """Persist and reload a job in the registry."""
    registry = initialize_registry(tmp_path / "registry.sqlite")
    created = datetime.now(tz=timezone.utc)
    job = Job(
        id="job-1",
        tool_name="demo",
        backend="local",
        status=JobStatus.PENDING,
        created_at=created,
        run_directory=tmp_path / "run",
        metadata={"alpha": 1},
    )
    record_job(job, registry_path=registry)

    loaded = get_job("job-1", registry_path=registry)
    assert loaded is not None
    assert loaded.id == job.id
    assert loaded.tool_name == job.tool_name
    assert loaded.backend == job.backend
    assert loaded.status == JobStatus.PENDING
    assert loaded.run_directory == job.run_directory
    assert loaded.metadata["alpha"] == 1


def test_job_registry_update_and_list(tmp_path: Path) -> None:
    """Update job status and filter list results."""
    registry = tmp_path / "registry.sqlite"
    job = Job(id="job-2", tool_name="demo", backend="local")
    record_job(job, registry_path=registry)

    started = datetime.now(tz=timezone.utc)
    finished = started + timedelta(minutes=5)
    update_status(
        "job-2",
        JobStatus.COMPLETED,
        started_at=started,
        finished_at=finished,
        registry_path=registry,
    )
    loaded = get_job("job-2", registry_path=registry)
    assert loaded is not None
    assert loaded.status == JobStatus.COMPLETED
    assert loaded.started_at == started
    assert loaded.finished_at == finished

    jobs = list(list_jobs(statuses=[JobStatus.COMPLETED], registry_path=registry))
    assert len(jobs) == 1
    assert jobs[0].id == "job-2"


def test_job_registry_delete(tmp_path: Path) -> None:
    """Delete a job from the registry."""
    registry = tmp_path / "registry.sqlite"
    job = Job(id="job-3", tool_name="demo", backend="local")
    record_job(job, registry_path=registry)

    delete_job("job-3", registry_path=registry)
    assert get_job("job-3", registry_path=registry) is None


def test_job_registry_retries_transient_disk_io_error(monkeypatch, tmp_path: Path) -> None:
    """Retry transient disk I/O errors before giving up on a status update."""
    registry = tmp_path / "registry.sqlite"
    job = Job(id="job-4", tool_name="demo", backend="local")
    record_job(job, registry_path=registry)

    original_connect = registry_module._connect
    calls = 0

    def flaky_connect(registry_path=None):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise sqlite3.OperationalError("disk I/O error")
        return original_connect(registry_path)

    monkeypatch.setattr(registry_module, "_connect", flaky_connect)
    monkeypatch.setattr(registry_module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(registry_module.random, "uniform", lambda _start, _stop: 0.0)

    update_status("job-4", JobStatus.RUNNING, registry_path=registry)

    assert calls == 3
    assert get_job("job-4", registry_path=registry).status == JobStatus.RUNNING


def test_job_registry_retries_database_locked(monkeypatch, tmp_path: Path) -> None:
    """Retry normal SQLite lock contention from concurrent writers."""
    registry = tmp_path / "registry.sqlite"
    original_connect = registry_module._connect
    calls = 0

    def flaky_connect(registry_path=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise sqlite3.OperationalError("database is locked")
        return original_connect(registry_path)

    monkeypatch.setattr(registry_module, "_connect", flaky_connect)
    monkeypatch.setattr(registry_module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(registry_module.random, "uniform", lambda _start, _stop: 0.0)

    record_job(Job(id="job-5", tool_name="demo", backend="local"), registry_path=registry)

    assert calls == 2
    assert get_job("job-5", registry_path=registry) is not None


def test_job_registry_does_not_retry_non_transient_operational_error(
    monkeypatch, tmp_path: Path
) -> None:
    """Preserve non-transient SQLite errors instead of hiding them behind retries."""
    calls = 0

    def broken_connect(registry_path=None):
        nonlocal calls
        calls += 1
        raise sqlite3.OperationalError("no such table: missing")

    monkeypatch.setattr(registry_module, "_connect", broken_connect)
    monkeypatch.setattr(registry_module.time, "sleep", lambda _seconds: None)

    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        update_status("job-6", JobStatus.RUNNING, registry_path=tmp_path / "registry.sqlite")

    assert calls == 1


def test_job_registry_retry_exhaustion_raises_clear_error(monkeypatch, tmp_path: Path) -> None:
    """Raise a registry-specific error when transient failures never recover."""
    calls = 0

    def broken_connect(registry_path=None):
        nonlocal calls
        calls += 1
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(registry_module, "_connect", broken_connect)
    monkeypatch.setattr(registry_module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(registry_module.random, "uniform", lambda _start, _stop: 0.0)

    with pytest.raises(JobRegistryError, match="failed after"):
        update_status("job-7", JobStatus.RUNNING, registry_path=tmp_path / "registry.sqlite")

    assert calls == DEFAULT_REGISTRY_ATTEMPTS


def test_registry_lock_releases_after_exception(tmp_path: Path) -> None:
    """The outer registry lock must be released when protected work raises."""
    registry = tmp_path / "registry.sqlite"
    lock_path = registry_module._lock_path(registry)

    with pytest.raises(RuntimeError, match="boom"):
        with registry_module._registry_lock(registry):
            assert lock_path.exists()
            raise RuntimeError("boom")

    assert not lock_path.exists()
    record_job(
        Job(id="after-exception", tool_name="demo", backend="local"),
        registry_path=registry,
    )
    assert get_job("after-exception", registry_path=registry) is not None


def test_registry_lock_release_renames_non_empty_lock_directory(tmp_path: Path) -> None:
    """Extra transient lock-directory entries should not block release."""
    registry = tmp_path / "registry.sqlite"
    lock_path = registry_module._lock_path(registry)

    with registry_module._registry_lock(registry):
        assert lock_path.exists()
        (lock_path / "transient-entry").write_text("held by filesystem", encoding="utf-8")

    assert not lock_path.exists()
    assert not list(tmp_path.glob("registry.sqlite.caddforge-lock.releasing-*"))
    record_job(
        Job(id="after-non-empty-release", tool_name="demo", backend="local"),
        registry_path=registry,
    )
    assert get_job("after-non-empty-release", registry_path=registry) is not None


def test_registry_lock_release_does_not_remove_changed_owner(tmp_path: Path) -> None:
    """A process must not release a canonical lock it no longer owns."""
    registry = tmp_path / "registry.sqlite"
    lock_path = registry_module._lock_path(registry)
    lock_path.mkdir()
    registry_module._write_lock_owner(lock_path, registry, token="owner-token")
    registry_module._release_lock(lock_path, token="other-token")

    assert lock_path.exists()
    owner = registry_module._read_lock_owner(lock_path)
    assert owner["token"] == "owner-token"


def test_registry_lock_does_not_break_live_same_host_owner(tmp_path: Path) -> None:
    """A stale-looking lock owned by a live local process should not be removed."""
    registry = tmp_path / "registry.sqlite"
    lock_path = registry_module._lock_path(registry)
    lock_path.mkdir()
    owner = {
        "hostname": registry_module._HOSTNAME,
        "pid": os.getpid(),
        "created_at": (datetime.now(tz=timezone.utc) - timedelta(minutes=10)).isoformat(),
        "registry_path": str(registry),
    }
    (lock_path / "owner.json").write_text(json.dumps(owner), encoding="utf-8")

    with pytest.raises(JobRegistryError, match="Timed out waiting"):
        with registry_module._registry_lock(registry, timeout_seconds=-1, stale_seconds=300):
            pass

    assert lock_path.exists()


def test_registry_lock_breaks_dead_same_host_owner(tmp_path: Path) -> None:
    """A stale lock from a dead local process should be moved aside."""
    registry = tmp_path / "registry.sqlite"
    initialize_registry(registry)
    lock_path = registry_module._lock_path(registry)
    lock_path.mkdir()
    owner = {
        "hostname": registry_module._HOSTNAME,
        "pid": -1,
        "created_at": (datetime.now(tz=timezone.utc) - timedelta(minutes=10)).isoformat(),
        "registry_path": str(registry),
    }
    (lock_path / "owner.json").write_text(json.dumps(owner), encoding="utf-8")

    with registry_module._registry_lock(registry, timeout_seconds=1, stale_seconds=300):
        assert lock_path.exists()

    assert not lock_path.exists()
    assert list(tmp_path.glob("registry.sqlite.caddforge-lock.stale-*"))
    assert not registry_module._integrity_marker_path(registry).exists()


def test_registry_lock_breaks_old_foreign_host_owner(tmp_path: Path) -> None:
    """A stale lock from another host cannot be verified and should be moved aside."""
    registry = tmp_path / "registry.sqlite"
    initialize_registry(registry)
    lock_path = registry_module._lock_path(registry)
    lock_path.mkdir()
    owner = {
        "hostname": "other-host",
        "pid": 12345,
        "created_at": (datetime.now(tz=timezone.utc) - timedelta(minutes=10)).isoformat(),
        "registry_path": str(registry),
    }
    (lock_path / "owner.json").write_text(json.dumps(owner), encoding="utf-8")

    with registry_module._registry_lock(registry, timeout_seconds=1, stale_seconds=300):
        assert lock_path.exists()

    assert not lock_path.exists()
    assert list(tmp_path.glob("registry.sqlite.caddforge-lock.stale-*"))
    assert not registry_module._integrity_marker_path(registry).exists()


def test_registry_lock_recent_foreign_host_owner_times_out(tmp_path: Path) -> None:
    """A recent foreign-host lock should not be broken before the stale timeout."""
    registry = tmp_path / "registry.sqlite"
    lock_path = registry_module._lock_path(registry)
    lock_path.mkdir()
    owner = {
        "hostname": "other-host",
        "pid": 12345,
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "registry_path": str(registry),
    }
    (lock_path / "owner.json").write_text(json.dumps(owner), encoding="utf-8")

    with pytest.raises(JobRegistryError, match="Timed out waiting"):
        with registry_module._registry_lock(registry, timeout_seconds=-1, stale_seconds=300):
            pass

    assert lock_path.exists()


def test_job_registry_multiprocess_writes_are_serialized(tmp_path: Path) -> None:
    """Concurrent CADDForge writers should not corrupt the SQLite registry."""
    registry = tmp_path / "registry.sqlite"
    process_count = 8
    iterations = 20
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    processes = [
        ctx.Process(
            target=_registry_stress_worker,
            args=(str(registry), worker_index, iterations, queue),
        )
        for worker_index in range(process_count)
    ]

    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=60)

    failures = []
    for process in processes:
        if process.exitcode is None:
            process.terminate()
            failures.append(f"Process {process.pid} timed out")
        elif process.exitcode != 0:
            failures.append(f"Process {process.pid} exited with {process.exitcode}")

    for _ in processes:
        try:
            message = queue.get(timeout=1)
        except Empty:
            failures.append("Worker did not report a result")
            continue
        if message:
            failures.append(message)
    assert failures == []

    with sqlite3.connect(registry) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    jobs = list(list_jobs(registry_path=registry))
    assert len(jobs) == process_count * iterations


def test_related_analysis_is_paged_provenance_not_child_ownership(tmp_path):
    registry = tmp_path / "registry.sqlite"
    for i in range(4):
        record_job(Job(id=f"analysis-{i}",tool_name="analysis",metadata={"source_job_ids":["source", f"other-{i}"]}), registry_path=registry)
    record_job(Job(id="unrelated",tool_name="analysis"),registry_path=registry)
    jobs, total = registry_module.query_jobs(registry_path=registry,source_job_id="source",limit=2,offset=1)
    assert total == 4 and len(jobs) == 2
    assert all("parent_job_id" not in job.metadata for job in jobs)
    assert registry_module.query_jobs(registry_path=registry, source_job_id="source' OR 1=1 --")[1] == 0
