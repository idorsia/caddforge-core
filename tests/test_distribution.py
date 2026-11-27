"""Regression tests for opt-in partition settings and array transport."""
import json
import subprocess
from pathlib import Path

import pytest

from caddforge.config import BaseConfig
from caddforge.config.distribution import DistributionConfig
from caddforge.core.backends.slurm import SlurmBackend, SubmissionRejectedError
from caddforge.core.execution_state import read_state, restore_handle
from caddforge.core.job import Job
from caddforge.core.result import Result
from caddforge.core.job import JobStatus


@pytest.mark.parametrize("settings", [{"enabled": True}, {"enabled": True, "chunks": 2, "chunk_size": 2},
    {"chunk_size": 0}, {"max_concurrent": 0}, {"submission": "guess"}, {"array_task_limit": 0}])
def test_distribution_rejects_invalid_settings(settings):
    with pytest.raises(ValueError):
        DistributionConfig(**settings)


def test_distribution_default_is_inert_and_serializable():
    cfg = BaseConfig()
    assert not cfg.distribution.enabled
    assert BaseConfig.example_dict()["distribution"] == cfg.distribution.model_dump()


def test_distribution_metadata_does_not_change_legacy_scatter_contracts():
    from types import SimpleNamespace
    from caddforge.core.artifacts import SplitContract
    from caddforge.pipeline.executor import _split_contract_for_field
    legacy = SplitContract("input", merge_outputs={"poses": "sdf"})
    distributed = SplitContract("other", prepare=lambda *a: (), collect=lambda *a: None, legacy_scatter=False)
    plugin = SimpleNamespace(split_contracts=(legacy, distributed))
    assert _split_contract_for_field(plugin, "input") is legacy
    assert _split_contract_for_field(plugin, "other") is None


def test_explicit_distributed_scatter_cannot_override_scientific_parser():
    from caddforge.pipeline.spec import ScatterSpec
    with pytest.raises(ValueError, match="declared parser"):
        ScatterSpec(by="input", chunk_size=2, submission="array", strategy="lines")
    assert ScatterSpec(by="input", chunk_size=2, strategy="lines").submission is None


def run(job):
    return Result(job.id, job.tool_name, JobStatus.COMPLETED)


@pytest.mark.parametrize("failure", [None, "rejected", "uncertain"])
def test_array_submission_journals_handles_resources_and_limits(tmp_path, monkeypatch, failure):
    backend = SlurmBackend(registry_path=tmp_path / "registry.sqlite", nodes=2, cpus_per_task=4)
    monkeypatch.setattr(backend, "_assert_slurm_available", lambda: None)
    monkeypatch.setattr("caddforge.core.backends.slurm.shutil.which", lambda name: None)
    calls = []
    def submit(script, root):
        calls.append((script.read_text(), list(backend.sbatch_options)))
        if failure == "rejected":
            raise SubmissionRejectedError("rejected")
        if failure == "uncertain":
            raise OSError("lost acknowledgement")
        return str(100 + len(calls))
    monkeypatch.setattr(backend, "_submit_script", submit)
    jobs = [Job(str(i), "test", run_directory=tmp_path / f"task {i}") for i in range(3)]
    if failure:
        with pytest.raises((OSError, SubmissionRejectedError)):
            backend.submit_bulk([(j, run) for j in jobs], task_limit=2, max_concurrent=1)
        assert read_state(jobs[0])["phase"] == ("terminal" if failure == "rejected" else "submitting")
        assert json.loads((jobs[0].run_directory / "array-submission.json").read_text())["phase"] == ("rejected" if failure == "rejected" else "submitting")
        assert len(calls) == 1
    else:
        handles = backend.submit_bulk([(j, run) for j in jobs], task_limit=2, max_concurrent=1)
        assert [handles[j.id].slurm_job_id for j in jobs] == ["101_0", "101_1", "102_0"]
        assert "--array=0-1%1" in calls[0][1]
        assert "--dependency=afterany:101" in calls[1][1]
        assert "#SBATCH --nodes=2" in calls[0][0]
        assert "#SBATCH --cpus-per-task=4" in calls[0][0]
        for j in jobs:
            restore_handle(j)
            assert "_" in j.metadata["slurm_job_id"]
    assert backend.sbatch_options == []


@pytest.mark.parametrize("limit", [0, 2])
def test_array_submission_respects_discovered_cluster_cap(tmp_path, monkeypatch, limit):
    backend = SlurmBackend(registry_path=tmp_path / "registry.sqlite")
    monkeypatch.setattr(backend, "_assert_slurm_available", lambda: None)
    monkeypatch.setattr("caddforge.core.backends.slurm.shutil.which", lambda name: "/fake/scontrol")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, f"MaxArraySize = {limit}", ""))
    submitted = []
    def submit(script, root):
        submitted.append(list(backend.sbatch_options))
        return str(100 + len(submitted))
    monkeypatch.setattr(backend, "_submit_script", submit)
    jobs = [Job(str(i), "test", run_directory=tmp_path / str(i)) for i in range(3)]
    if limit == 0:
        with pytest.raises(ValueError, match="disabled"):
            backend.submit_bulk([(job, run) for job in jobs])
        assert not submitted
    else:
        backend.submit_bulk([(job, run) for job in jobs])
        assert len(submitted) == 2
        assert "--array=0-1" in submitted[0]
        assert "--array=0-0" in submitted[1]


def test_acknowledged_array_recovers_partial_handle_fanout(tmp_path, monkeypatch):
    import caddforge.core.backends.slurm as module
    backend = SlurmBackend(registry_path=tmp_path / "registry.sqlite")
    monkeypatch.setattr(backend, "_assert_slurm_available", lambda: None)
    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    monkeypatch.setattr(backend, "_submit_script", lambda *a: "123")
    jobs = [Job(str(i), "test", run_directory=tmp_path / str(i)) for i in range(2)]
    save = module.save_handle
    def interrupted(job, **kw):
        if job.id == "1":
            raise OSError("synthetic persistence interruption")
        return save(job, **kw)
    with monkeypatch.context() as context:
        context.setattr(module, "save_handle", interrupted)
        with pytest.raises(OSError):
            backend.submit_bulk([(job, run) for job in jobs])
    assert backend.restore_handle(jobs[1]).slurm_job_id == "123_1"
    from caddforge.core.execution_state import begin_attempt
    begin_attempt(jobs[1])
    assert backend.restore_handle(jobs[1]) is None


def test_array_status_does_not_use_steps_or_other_tasks(tmp_path, monkeypatch):
    from caddforge.core.execution_state import begin_attempt, save_handle
    backend = SlurmBackend(registry_path=tmp_path / "registry.sqlite")
    jobs = [Job(str(i), "test", run_directory=tmp_path / str(i)) for i in range(2)]
    for i, job in enumerate(jobs):
        job.run_directory.mkdir()
        begin_attempt(job)
        save_handle(job, slurm_job_id=f"100_{i}")
    def query(cmd, **kw):
        output = "100_1|FAILED\n100_0.batch|FAILED\n100_0|RUNNING\n" if cmd[0] == "sacct" else ""
        return subprocess.CompletedProcess(cmd, 0, output, "")
    monkeypatch.setattr(subprocess, "run", query)
    states = backend.observe_statuses(jobs)
    assert states == {"0": JobStatus.RUNNING, "1": JobStatus.FAILED}


def test_array_worker_preserves_task_identity(tmp_path, monkeypatch):
    from caddforge.core.backends.slurm_runner import run_payload
    from caddforge.core.execution_state import begin_attempt
    backend = SlurmBackend(registry_path=tmp_path / "registry.sqlite")
    job = Job("worker", "test", backend="slurm", run_directory=tmp_path / "worker")
    job.run_directory.mkdir()
    begin_attempt(job)
    payload = job.run_directory / "payload.pkl"
    backend._write_payload(payload, job, run)
    monkeypatch.setenv("SLURM_JOB_ID", "789")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "123")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "7")
    run_payload(payload)
    restore_handle(job)
    assert job.metadata["slurm_job_id"] == "123_7"


@pytest.mark.parametrize("outage", [False, True])
def test_collector_uses_scratch_and_retains_it_on_publication_outage(tmp_path, monkeypatch, outage):
    from types import SimpleNamespace
    from caddforge.core.distribution import Collector
    from caddforge.core.runtime_context import context_from_job
    import caddforge.core.artifact_sync as sync
    job = Job("collector", "test", run_directory=tmp_path / "run")
    context = context_from_job(job, allocated_runtime=True, scratch_dir=tmp_path / "scratch")
    def collect(shadow, config, children):
        assert Path(shadow.run_directory).is_relative_to(context.scratch_dir)
        output = Path(shadow.run_directory) / "results/table.csv"
        output.parent.mkdir(parents=True)
        output.write_text("id\nitem\n")
        return Result(shadow.id, "test", JobStatus.COMPLETED, paths={"table": output})
    if outage:
        monkeypatch.setattr(sync, "publish_closed_tree", lambda *a: SimpleNamespace(complete=False))
        with pytest.raises(OSError, match="publication remains incomplete"):
            Collector(collect, BaseConfig(), [])(job, context)
        assert (context.scratch_dir / ".caddforge-retain").is_file()
    else:
        result = Collector(collect, BaseConfig(), [])(job, context)
        assert result.paths["table"] == job.run_directory / "results/table.csv"
        assert result.paths["table"].read_text() == "id\nitem\n"
