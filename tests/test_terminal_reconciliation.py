"""Cancellation acknowledgement and verified worker exit are distinct evidence."""

import json
import os
import socket
from types import SimpleNamespace

import pytest

from caddforge.config import BaseConfig
from caddforge.core.backends.slurm import SlurmBackend
from caddforge.core.execution_state import begin_attempt, read_state, save_handle, set_phase
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_deletion import delete_workflow_job, plan_job_deletion
from caddforge.core.job_registry import get_job, record_job
from caddforge.core.result import Result
from caddforge.core.status_refresh import refresh_job_family_status, refresh_job_status
from caddforge.core.task_graph import cancel_task_graph


@pytest.fixture
def family(tmp_path, monkeypatch):
    cfg = BaseConfig(registry_path=tmp_path / "registry.sqlite", backend="slurm")
    runs = tmp_path / "runs"
    parent = Job(
        "parent",
        "example",
        backend="slurm",
        run_directory=runs / "parent",
        metadata={"job_kind": "execution_graph", "child_job_ids": ["child"]},
    )
    child = Job(
        "child",
        "example",
        backend="slurm",
        run_directory=runs / "child",
        metadata={"parent_job_id": parent.id},
    )

    class Backend(SlurmBackend):
        observed = None
        error = None

        def __init__(self):
            super().__init__()
            self.polls = []
            self.cancellations = []

        def observe_status(self, job):
            self.polls.append(job.id)
            if self.error:
                raise self.error
            return self.observed

        def cancel(self, handle):
            self.cancellations.append(handle.job_id)

    backend = Backend()
    for target in ("execution", "task_graph", "job_deletion"):
        monkeypatch.setattr(f"caddforge.core.{target}.build_backend", lambda *a, **k: backend)
    for job in (parent, child):
        job.run_directory.mkdir(parents=True)
        begin_attempt(job)
        save_handle(job, slurm_job_id=f"mock-{job.id}")
        set_phase(job, "running")
        job.status = JobStatus.RUNNING
        job.save_metadata(job.run_directory / "metadata.json")
        (job.run_directory / "stdout.log").write_text("Preserve scientific evidence\n")
        record_job(job, registry_path=cfg.registry_path)
        refresh_job_status(job, registry_path=cfg.registry_path)
        assert job.metadata["execution_uncertain"]
    cancel_task_graph(parent, cfg)
    assert backend.cancellations == ["parent", "child"]
    return parent, child, cfg, runs, backend


def test_reconcile_cancelled_family_clears_stale_flags_and_preserves_attempt(family):
    parent, child, cfg, runs, backend = family
    backend.observed = JobStatus.CANCELLED
    backend.polls.clear()
    refresh_job_family_status(parent, registry_path=cfg.registry_path, allow_legacy_finalizer=False)
    assert set(backend.polls) == {parent.id, child.id}
    for job in (parent, child):
        saved = get_job(job.id, registry_path=cfg.registry_path)
        assert saved.status == JobStatus.CANCELLED
        assert "execution_uncertain" not in saved.metadata
        assert read_state(saved)["phase"] == "cancelled"
        assert read_state(saved)["attempt_id"] == job.metadata["attempt_id"]
    assert (
        len(plan_job_deletion(parent.id, registry_path=cfg.registry_path, runs_root=runs).jobs) == 2
    )


def test_deletion_rechecks_old_cancelled_family_without_manual_metadata_repairs(family):
    parent, child, cfg, runs, backend = family
    backend.observed = JobStatus.CANCELLED
    result = delete_workflow_job(parent.id, registry_path=cfg.registry_path, runs_root=runs)
    assert result["deleted"] and not result["files_deleted"]
    for job in (parent, child):
        assert get_job(job.id, registry_path=cfg.registry_path) is None
        assert (job.run_directory / "stdout.log").read_text() == "Preserve scientific evidence\n"


@pytest.mark.parametrize("observed", [None, JobStatus.RUNNING, JobStatus.PENDING])
def test_cancelled_family_stays_blocked_until_execution_stops(family, observed):
    parent, child, cfg, runs, backend = family
    backend.observed = observed
    refresh_job_family_status(parent, registry_path=cfg.registry_path, allow_legacy_finalizer=False)
    for job in (parent, child):
        saved = get_job(job.id, registry_path=cfg.registry_path)
        assert saved.status == JobStatus.CANCELLED
        assert saved.metadata["execution_uncertain"]
    with pytest.raises(ValueError, match="verified stopped"):
        delete_workflow_job(
            parent.id, registry_path=cfg.registry_path, runs_root=runs, delete_files=True
        )
    assert parent.run_directory.exists() and child.run_directory.exists()


def test_scheduler_outage_does_not_authorize_deletion_and_can_recover(family):
    parent, _, cfg, runs, backend = family
    backend.error = FileNotFoundError("scheduler unavailable")
    refresh_job_family_status(parent, registry_path=cfg.registry_path, allow_legacy_finalizer=False)
    with pytest.raises(ValueError, match="verified stopped"):
        plan_job_deletion(parent.id, registry_path=cfg.registry_path, runs_root=runs)
    backend.error, backend.observed = None, JobStatus.CANCELLED
    refresh_job_family_status(parent, registry_path=cfg.registry_path, allow_legacy_finalizer=False)
    assert (
        len(plan_job_deletion(parent.id, registry_path=cfg.registry_path, runs_root=runs).jobs) == 2
    )


def test_missing_native_handle_does_not_clear_stale_uncertainty(family):
    parent, child, cfg, runs, backend = family
    backend.observed = JobStatus.CANCELLED
    saved = get_job(child.id, registry_path=cfg.registry_path)
    (child.run_directory / "execution_handle.json").unlink()
    saved.metadata.pop("slurm_job_id")
    saved.save_metadata(saved.run_directory / "metadata.json")
    record_job(saved, registry_path=cfg.registry_path)
    refresh_job_family_status(parent, registry_path=cfg.registry_path, allow_legacy_finalizer=False)
    assert get_job(child.id, registry_path=cfg.registry_path).metadata["execution_uncertain"]
    with pytest.raises(ValueError, match="uncertain"):
        plan_job_deletion(parent.id, registry_path=cfg.registry_path, runs_root=runs)


@pytest.mark.parametrize("phase", ["submitting", "uncertain"])
def test_cancelled_attempt_with_verified_handle_can_resolve_old_phase(family, phase):
    parent, child, cfg, runs, backend = family
    backend.observed = JobStatus.CANCELLED
    path = child.run_directory / "execution_attempt.json"
    state = read_state(child)
    state["phase"] = phase
    path.write_text(json.dumps(state))
    original = path.read_bytes()
    assert (
        len(plan_job_deletion(parent.id, registry_path=cfg.registry_path, runs_root=runs).jobs) == 2
    )
    assert path.read_bytes() == original  # A deletion preview does not rewrite evidence.
    refresh_job_family_status(parent, registry_path=cfg.registry_path, allow_legacy_finalizer=False)
    repaired = read_state(child)
    assert repaired["phase"] == "cancelled"
    assert repaired["attempt_id"] == state["attempt_id"]
    assert repaired["stop_verification"]["previous_phase"] == phase


def never_run(job):
    pytest.fail("Status reconciliation must not execute scientific work")


@pytest.fixture
def queued_family(tmp_path, monkeypatch):
    """Use real Slurm submit/cancel, replacing only the scheduler boundary."""
    cfg = BaseConfig(registry_path=tmp_path / "registry.sqlite", backend="slurm")
    runs = tmp_path / "runs"
    parent = Job(
        "parent",
        "example",
        backend="slurm",
        run_directory=runs / "parent",
        metadata={"job_kind": "execution_graph", "child_job_ids": ["child"]},
    )
    child = Job(
        "child",
        "example",
        backend="slurm",
        run_directory=runs / "child",
        metadata={"parent_job_id": parent.id},
    )
    backend = SlurmBackend(runs_root=runs, registry_path=cfg.registry_path)
    scheduler = {"1": "CANCELLED", "2": "CANCELLED"}
    monkeypatch.setattr(backend, "_assert_slurm_available", lambda: None)
    identifiers = iter(scheduler)
    monkeypatch.setattr(backend, "_submit_script", lambda *a: next(identifiers))
    monkeypatch.setattr(backend, "_query_sacct", scheduler.get)
    monkeypatch.setattr(backend, "_query_squeue", lambda *a: None)

    def scancel(command, **kwargs):
        assert command[0] == "scancel"
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("caddforge.core.backends.slurm.subprocess.run", scancel)
    for job in (parent, child):
        backend.submit(job, never_run)
        backend.cancel_job(job)
        assert get_job(job.id, registry_path=cfg.registry_path).status == JobStatus.CANCELLED
        assert read_state(job)["phase"] == "submitting"
        assert "status" not in read_state(job)
    for target in ("execution", "job_deletion"):
        monkeypatch.setattr(f"caddforge.core.{target}.build_backend", lambda *a, **k: backend)
    return parent, child, cfg, runs, backend, scheduler


def test_real_queued_cancellation_can_be_deleted_before_explicit_refresh(queued_family):
    parent, child, cfg, runs, _, _ = queued_family
    result = delete_workflow_job(parent.id, registry_path=cfg.registry_path, runs_root=runs)
    assert result["deleted"]
    assert parent.run_directory.exists() and child.run_directory.exists()


def test_real_queued_cancellation_repairs_attempt_and_rejects_late_worker(queued_family):
    from caddforge.core.execution_state import ExecutionCancelledError

    parent, child, cfg, runs, _, _ = queued_family
    before = [read_state(job) for job in (parent, child)]
    refresh_job_family_status(parent, registry_path=cfg.registry_path, allow_legacy_finalizer=False)
    for job, previous in zip((parent, child), before):
        saved = get_job(job.id, registry_path=cfg.registry_path)
        assert saved.status == JobStatus.CANCELLED
        assert "execution_uncertain" not in saved.metadata
        state = read_state(saved)
        assert state["phase"] == "cancelled"
        assert state["status"] == "CANCELLED"
        assert state["attempt_id"] == previous["attempt_id"]
        assert state["stop_verification"]["previous_phase"] == "submitting"
        assert state["stop_verification"]["backend_status"] == "CANCELLED"
        assert not (job.run_directory / "results/result_record.json").exists()
        with pytest.raises(ExecutionCancelledError):
            set_phase(saved, "running")
    assert (
        len(plan_job_deletion(parent.id, registry_path=cfg.registry_path, runs_root=runs).jobs) == 2
    )


@pytest.mark.parametrize("native_state", [None, "RUNNING", "PENDING"])
def test_old_queued_cancellation_keeps_uncertainty_until_scheduler_confirms_stop(
    queued_family, native_state
):
    parent, child, cfg, runs, _, scheduler = queued_family
    previous = read_state(child)
    scheduler["2"] = native_state
    refresh_job_family_status(parent, registry_path=cfg.registry_path, allow_legacy_finalizer=False)
    saved = get_job(child.id, registry_path=cfg.registry_path)
    assert saved.status == JobStatus.CANCELLED
    assert saved.metadata["execution_uncertain"]
    assert read_state(saved) == previous
    with pytest.raises(ValueError, match="verified stopped"):
        plan_job_deletion(parent.id, registry_path=cfg.registry_path, runs_root=runs)
    scheduler["2"] = "CANCELLED"
    refresh_job_family_status(parent, registry_path=cfg.registry_path, allow_legacy_finalizer=False)
    assert read_state(saved)["phase"] == "cancelled"


def test_old_queued_cancellation_without_handle_is_still_blocked(queued_family):
    parent, child, cfg, runs, _, _ = queued_family
    (child.run_directory / "execution_handle.json").unlink()
    saved = get_job(child.id, registry_path=cfg.registry_path)
    saved.metadata.pop("slurm_job_id")
    saved.save_metadata(saved.run_directory / "metadata.json")
    record_job(saved, registry_path=cfg.registry_path)
    refresh_job_family_status(parent, registry_path=cfg.registry_path, allow_legacy_finalizer=False)
    with pytest.raises(ValueError, match="no acknowledged native execution handle"):
        plan_job_deletion(parent.id, registry_path=cfg.registry_path, runs_root=runs)


def test_attempt_repair_serializes_against_resubmission(queued_family):
    from caddforge.core.execution_state import ExecutionUncertainError, submission_lock

    parent, _, cfg, _, _, _ = queued_family
    previous = read_state(parent)
    with submission_lock(parent.run_directory), pytest.raises(ExecutionUncertainError):
        refresh_job_status(parent, registry_path=cfg.registry_path)
    assert read_state(parent) == previous


def test_old_cancelled_attempt_rejects_a_mismatched_native_handle(queued_family):
    from caddforge.core.execution_state import ExecutionUncertainError

    parent, child, cfg, runs, _, _ = queued_family
    path = child.run_directory / "execution_handle.json"
    data = json.loads(path.read_text())
    data["attempt_id"] = "superseded"
    path.write_text(json.dumps(data))
    previous = read_state(child)
    with pytest.raises(ExecutionUncertainError, match="does not match attempt"):
        refresh_job_family_status(
            parent, registry_path=cfg.registry_path, allow_legacy_finalizer=False
        )
    with pytest.raises(ExecutionUncertainError, match="does not match attempt"):
        plan_job_deletion(parent.id, registry_path=cfg.registry_path, runs_root=runs)
    assert read_state(child) == previous


@pytest.mark.parametrize("status", [JobStatus.COMPLETED, JobStatus.FAILED])
def test_terminal_reconciliation_preserves_committed_scientific_outcome(tmp_path, status):
    registry = tmp_path / "registry.sqlite"
    job = Job(
        "finished",
        "example",
        backend="local",
        run_directory=tmp_path / "run",
        metadata={"execution_uncertain": True},
    )
    job.run_directory.mkdir()
    begin_attempt(job)
    save_handle(job, local_pid=999999999, execution_host=socket.gethostname())
    set_phase(job, "terminal", status=status.value)
    job.status = status
    job.save_metadata(job.run_directory / "metadata.json")
    result = Result(
        job.id,
        job.tool_name,
        status,
        metrics={"scientific_value": 1.25},
        extra={"execution_attempt": job.metadata["attempt_id"]},
    )
    path = job.run_directory / "results" / "result_record.json"
    result.save(path)
    original = path.read_bytes()
    record_job(job, registry_path=registry)
    refresh_job_status(job, registry_path=registry)
    assert job.status == status
    assert "execution_uncertain" not in job.metadata
    assert path.read_bytes() == original


@pytest.mark.parametrize("execution", ["stopped", "alive", "other-host"])
def test_local_cancelled_execution_uses_real_process_identity(tmp_path, execution):
    registry, runs = tmp_path / "registry.sqlite", tmp_path / "runs"
    job = Job(
        "cancelled",
        "example",
        backend="local",
        run_directory=runs / "cancelled",
        metadata={"execution_uncertain": True},
    )
    job.run_directory.mkdir(parents=True)
    begin_attempt(job)
    save_handle(
        job,
        local_pid=999999999 if execution == "stopped" else os.getpid(),
        execution_host="some-other-host" if execution == "other-host" else socket.gethostname(),
    )
    set_phase(job, "cancelled", status="CANCELLED")
    job.status = JobStatus.CANCELLED
    job.save_metadata(job.run_directory / "metadata.json")
    record_job(job, registry_path=registry)
    refresh_job_status(job, registry_path=registry)
    assert job.status == JobStatus.CANCELLED
    if execution == "stopped":
        assert "execution_uncertain" not in job.metadata
        assert len(plan_job_deletion(job.id, registry_path=registry, runs_root=runs).jobs) == 1
    else:
        assert job.metadata["execution_uncertain"]
        with pytest.raises(ValueError, match="verified stopped"):
            plan_job_deletion(job.id, registry_path=registry, runs_root=runs)
