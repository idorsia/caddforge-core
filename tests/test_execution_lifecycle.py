"""Durable publication, handles, recovery and worker exit semantics."""

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest

from caddforge.core import Job, JobStatus, Result
from caddforge.core.backends import slurm_runner
from caddforge.core.execution import load_result_for_job
from caddforge.core.execution_state import begin_attempt, read_state, save_handle, set_phase
from caddforge.core.lifecycle import execute_job, JobExecutionError
from caddforge.core.runtime_context import context_from_job


def allocated_job(tmp_path):
    job = Job(id="worker", tool_name="toy", backend="slurm", run_directory=tmp_path / "shared")
    context = context_from_job(job, allocated_runtime=True, scratch_dir=tmp_path / "scratch")
    return job, context


def test_cleanup_is_deferred_until_every_framework_write_succeeds(tmp_path, monkeypatch):
    job, context = allocated_job(tmp_path)
    real = Result.save
    seen = []

    def save(result, path):
        seen.append(path.name)
        assert (context.scratch_dir / ".caddforge-retain").exists()
        real(result, path)

    monkeypatch.setattr(Result, "save", save)

    def run(job, context):
        assert context.managed_execution
        context.retain_scratch("tool publication")
        context.request_scratch_cleanup()
        assert (context.scratch_dir / ".caddforge-retain").exists()
        return Result(job.id, job.tool_name, JobStatus.COMPLETED, metrics={"science": 7})

    result = execute_job(job, run, context, registry_path=tmp_path / "registry.sqlite")
    assert seen == ["result_record.json", "results.json"]
    assert not (context.scratch_dir / ".caddforge-retain").exists()
    assert load_result_for_job(job).metrics == {"science": 7}
    assert read_state(job)["phase"] == "terminal"


@pytest.mark.parametrize("failure_step", ["result", "metadata"])
def test_partial_final_publication_cannot_be_loaded_as_success(tmp_path, monkeypatch, failure_step):
    job, context = allocated_job(tmp_path)
    real = Result.save

    def fail_compatibility(result, path):
        if failure_step == "result" and path.name == "results.json":
            raise OSError("network lost after canonical write")
        real(result, path)

    monkeypatch.setattr(Result, "save", fail_compatibility)
    real_metadata = Job.save_metadata

    def fail_metadata(job, path):
        if failure_step == "metadata" and job.status == JobStatus.COMPLETED:
            raise OSError("network lost during final metadata")
        real_metadata(job, path)

    monkeypatch.setattr(Job, "save_metadata", fail_metadata)
    with pytest.raises(OSError, match="network lost"):
        execute_job(
            job,
            lambda j: Result(j.id, j.tool_name, JobStatus.COMPLETED),
            context,
            registry_path=tmp_path / "registry.sqlite",
        )
    assert load_result_for_job(job) is None
    assert read_state(job)["phase"] == "persistence_failed"
    assert (context.scratch_dir / ".caddforge-retain").exists()
    recovery = json.loads((context.scratch_dir / "recovery-worker.json").read_text())
    assert recovery["result"]["status"] == "FAILED"
    assert "network lost" in recovery["result"]["extra"]["persistence_error"]


def test_tool_retention_survives_successful_framework_publication(tmp_path):
    job, context = allocated_job(tmp_path)

    def run(job, context):
        context.retain_scratch("artifacts pending")
        return Result(job.id, job.tool_name, JobStatus.FAILED, extra={"pending": ["checkpoint"]})

    result = execute_job(job, run, context, registry_path=tmp_path / "registry.sqlite")
    assert (context.scratch_dir / ".caddforge-retain").exists()
    assert result.extra["pending"] == ["checkpoint"]


def test_worker_preserves_scientific_failure_and_exits_nonzero(tmp_path, monkeypatch):
    job, context = allocated_job(tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "54321")
    monkeypatch.setenv("SLURM_TMPDIR", str(context.scratch_dir))
    begin_attempt(job)
    payload = {
        "job": job.to_metadata_dict(),
        "registry_path": None,
        "run_callable": lambda j: Result(
            j.id,
            j.tool_name,
            JobStatus.FAILED,
            metrics={"quality": 0.2},
            extra={"reason": "sampling"},
        ),
    }
    monkeypatch.setattr(slurm_runner, "_load_payload", lambda path: payload)
    with pytest.raises(JobExecutionError):
        slurm_runner.run_payload(Path(job.run_directory) / "payload.pkl")
    result = load_result_for_job(job)
    assert result.metrics["quality"] == 0.2
    assert result.extra["reason"] == "sampling"
    metadata = json.loads((Path(job.run_directory) / "metadata.json").read_text())
    assert metadata["metadata"]["slurm_job_id"] == "54321"
    assert metadata["status"] == "FAILED"


@pytest.mark.parametrize("inherited_slurm", [False, True])
def test_worker_recovers_local_identity_missing_from_payload(
    tmp_path, monkeypatch, inherited_slurm
):
    job = Job(id="local", tool_name="toy", backend="local", run_directory=tmp_path / "run")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    if inherited_slurm:
        monkeypatch.setenv("SLURM_JOB_ID", "unrelated-allocation")
    begin_attempt(job)
    payload = {
        "job": job.to_metadata_dict(),
        "registry_path": None,
        "run_callable": lambda j: Result(j.id, j.tool_name, JobStatus.COMPLETED),
    }
    # This is the submitter's later write; the payload itself has no PID.
    save_handle(job, local_pid=os.getpid())
    monkeypatch.setattr(slurm_runner, "_load_payload", lambda path: payload)
    slurm_runner.run_payload(Path(job.run_directory) / "payload.pkl")
    metadata = json.loads((Path(job.run_directory) / "metadata.json").read_text())
    assert metadata["metadata"]["local_pid"] == os.getpid()
    assert metadata["metadata"]["execution_host"]


def test_superseded_worker_cannot_publish_into_new_attempt(tmp_path):
    job, context = allocated_job(tmp_path)
    begin_attempt(job)
    stale = Job.from_metadata_dict(json.loads(json.dumps(job.to_metadata_dict())))
    set_phase(job, "terminal", status="FAILED")
    begin_attempt(job)
    from caddforge.core.execution_state import ExecutionUncertainError

    with pytest.raises(ExecutionUncertainError, match="superseded"):
        execute_job(
            stale,
            lambda j: Result(j.id, j.tool_name, JobStatus.COMPLETED),
            context,
            registry_path=tmp_path / "registry.sqlite",
        )
    assert read_state(job)["phase"] == "prepared"


def test_local_recovery_does_not_require_shared_filesystem_reads(tmp_path, monkeypatch):
    job, context = allocated_job(tmp_path)
    real_save, real_read = Result.save, Path.read_text
    unavailable = False

    def fail_after_canonical(result, path):
        nonlocal unavailable
        if path.name == "results.json":
            unavailable = True
            raise OSError("share offline")
        real_save(result, path)

    def offline_read(path, *args, **kwargs):
        if unavailable and path.is_relative_to(Path(job.run_directory)):
            raise OSError("share offline")
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(Result, "save", fail_after_canonical)
    monkeypatch.setattr(Path, "read_text", offline_read)
    with pytest.raises(OSError, match="share offline"):
        execute_job(
            job,
            lambda j: Result(j.id, j.tool_name, JobStatus.COMPLETED),
            context,
            registry_path=tmp_path / "registry.sqlite",
        )
    recovery = json.loads((context.scratch_dir / "recovery-worker.json").read_text())
    assert recovery["result"]["status"] == "FAILED"
    assert (context.scratch_dir / ".caddforge-retain").exists()
    unavailable = False
    assert load_result_for_job(job) is None


def test_new_attempt_preserves_prior_logs_handles_and_result_evidence(tmp_path):
    job, context = allocated_job(tmp_path)
    begin_attempt(job)
    previous = job.metadata["attempt_id"]
    save_handle(job, slurm_job_id="previous-native-job")
    log = Path(job.run_directory) / "stdout.log"
    log.write_text("previous scientific failure details")
    from caddforge.core.lifecycle import persist_result

    persist_result(
        job,
        Result(job.id, job.tool_name, JobStatus.FAILED, extra={"reason": "quality"}),
        registry_path=tmp_path / "registry.sqlite",
    )
    begin_attempt(job)
    archive = Path(job.run_directory) / "results/attempts" / previous
    assert (archive / "stdout.log").read_text() == "previous scientific failure details"
    assert (
        json.loads((archive / "execution_handle.json").read_text())["slurm_job_id"]
        == "previous-native-job"
    )
    assert json.loads((archive / "result_record.json").read_text())["extra"]["reason"] == "quality"
    assert job.metadata["attempt_id"] != previous


def test_interrupted_archival_preserves_restart_authority_and_can_retry(tmp_path, monkeypatch):
    from caddforge.core import execution_state
    from caddforge.core.lifecycle import persist_result

    job, context = allocated_job(tmp_path)
    begin_attempt(job)
    previous = job.metadata["attempt_id"]
    persist_result(
        job,
        Result(job.id, job.tool_name, JobStatus.FAILED),
        registry_path=tmp_path / "registry.sqlite",
    )
    (Path(job.run_directory) / "stderr.log").write_text("old failure")
    real = execution_state.copy_verified

    def fail_log(source, target):
        if source.name == "stderr.log":
            raise OSError("outage during archival")
        real(source, target)

    monkeypatch.setattr(execution_state, "copy_verified", fail_log)
    with pytest.raises(OSError, match="archival"):
        begin_attempt(job)
    assert read_state(job)["attempt_id"] == previous
    assert (Path(job.run_directory) / "metadata.json").exists()
    assert load_result_for_job(job).status == JobStatus.FAILED
    monkeypatch.setattr(execution_state, "copy_verified", real)
    begin_attempt(job)
    assert job.metadata["attempt_id"] != previous
    assert (
        Path(job.run_directory) / "results/attempts" / previous / "stderr.log"
    ).read_text() == "old failure"
