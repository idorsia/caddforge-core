"""Reviewed resume is generic, identity-preserving, idempotent and fail-closed."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from caddforge.config import BaseConfig
from caddforge.core import Job, JobStatus, Result
from caddforge.core.execution_state import ExecutionUncertainError, begin_attempt, read_state
from caddforge.core.filesystem import atomic_write_json
from caddforge.core.job_registry import get_job, record_job
from caddforge.core.job_resume import (
    ResumeTask,
    ToolResumeSpec,
    plan_job_resume,
    resume_recorded_job,
)
from caddforge.core.lifecycle import persist_result


class Config(BaseConfig):
    value: int = 19
    resume: bool = False


class FlatWorkflow:
    calls = []

    def __init__(self, cfg):
        self.config = cfg

    def run(self, job, context=None):
        self.calls.append(job.id)
        return Result(job.id, "dummy", JobStatus.COMPLETED, {"value": self.config.value})


def prepared_config(job, cfg):
    cfg.resume = True
    return cfg


def fixture(tmp_path, monkeypatch, *, graph=False):
    root = tmp_path / "runs/parent"
    root.mkdir(parents=True)
    registry = tmp_path / "registry.sqlite"
    cfg = Config(backend="local", registry_path=registry, run_directory=root)
    atomic_write_json(root / "config.json", cfg.model_dump(mode="json"))
    parent = Job(
        "parent", "dummy", backend="local", run_directory=root, metadata={"section": "demo"}
    )
    begin_attempt(parent)
    persist_result(parent, Result(parent.id, "dummy", JobStatus.FAILED), registry_path=registry)
    spec = ToolResumeSpec(
        lambda job, cfg: [ResumeTask(job.id, "Calculation", "continue checkpoint")],
        prepared_config,
        execution_graph=graph,
    )
    tool = SimpleNamespace(
        config_cls=Config,
        workflow_cls=FlatWorkflow,
        plugin=SimpleNamespace(resume_spec=spec, input_ports=()),
    )
    monkeypatch.setattr("caddforge.plugins.get_tool", lambda *a: tool)
    FlatWorkflow.calls = []
    return parent, registry, tmp_path / "runs", tool


def test_flat_resume_retains_identity_compute_and_history_and_submits_once(tmp_path, monkeypatch):
    job, registry, runs, _ = fixture(tmp_path, monkeypatch)
    previous = read_state(job)["attempt_id"]
    plan = plan_job_resume(job, registry_path=registry, runs_root=runs)
    assert plan.eligible and plan.compute["backend"] == "local"
    kwargs = dict(
        registry_path=registry,
        runs_root=runs,
        idempotency_key="resume-intent-123456789",
        expected_fingerprint=plan.fingerprint,
        local_async=False,
    )
    resumed = resume_recorded_job(job, **kwargs)
    assert resumed.id == job.id and resumed.status == JobStatus.COMPLETED
    assert read_state(resumed)["attempt_id"] != previous
    assert (Path(job.run_directory) / "results/attempts" / previous / "result_record.json").exists()
    assert resume_recorded_job(job, **kwargs).id == job.id
    assert FlatWorkflow.calls == [job.id]
    assert json.loads((Path(job.run_directory) / "config.json").read_text())["value"] == 19


def test_replay_while_resumed_worker_registers_a_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay the receipt even when a new review cannot yet verify the family."""
    job, registry, runs, _ = fixture(tmp_path, monkeypatch)
    paths = dict(registry_path=registry, runs_root=runs)
    fingerprint = plan_job_resume(job, **paths).fingerprint
    request = dict(**paths, expected_fingerprint=fingerprint, local_async=False)
    key = "resume-while-registering"
    resumed = resume_recorded_job(job, **request, idempotency_key=key)
    resumed.metadata["child_job_ids"] = ["registering"]
    resumed.save_metadata(Path(resumed.run_directory) / "metadata.json")
    record_job(resumed, registry)

    assert resume_recorded_job(job, **request, idempotency_key=key).id == job.id
    with pytest.raises(ValueError, match="different review"):
        resume_recorded_job(job, **paths, idempotency_key=key, expected_fingerprint="changed")
    with pytest.raises(ValueError, match="outside"):
        resume_recorded_job(job, **dict(request, runs_root=tmp_path / "other"), idempotency_key=key)
    with pytest.raises(ValueError, match="missing from the registry"):
        resume_recorded_job(job, **request, idempotency_key="new-resume-intent")
    assert FlatWorkflow.calls == [job.id]


def test_changed_plan_or_foreign_directory_cannot_resume(tmp_path, monkeypatch):
    job, registry, runs, _ = fixture(tmp_path, monkeypatch)
    plan = plan_job_resume(job, registry_path=registry, runs_root=runs)
    begin_attempt(job)
    with pytest.raises(ValueError, match="changed|uncertain|handle"):
        resume_recorded_job(
            job,
            registry_path=registry,
            runs_root=runs,
            idempotency_key="another-resume-intent",
            expected_fingerprint=plan.fingerprint,
            local_async=False,
        )
    with pytest.raises(ValueError, match="outside"):
        plan_job_resume(job, registry_path=registry, runs_root=tmp_path / "elsewhere")
    assert not FlatWorkflow.calls


def test_resume_rejects_missing_declared_jobs_before_inspecting_science(tmp_path, monkeypatch):
    job, registry, runs, _ = fixture(tmp_path, monkeypatch)
    job.metadata["child_job_ids"] = ["missing-task"]
    job.save_metadata(Path(job.run_directory) / "metadata.json")
    record_job(job, registry)
    with pytest.raises(ValueError, match="missing from the registry"):
        plan_job_resume(job, registry_path=registry, runs_root=runs)


def test_resume_policy_cannot_change_original_compute_settings(tmp_path, monkeypatch):
    job, registry, runs, tool = fixture(tmp_path, monkeypatch)

    def invalid_policy(job, config):
        return config.model_copy(update={"slurm_cpus_per_task": 99, "resume": True})

    tool.plugin.resume_spec = ToolResumeSpec(tool.plugin.resume_spec.inspect, invalid_policy)
    with pytest.raises(ValueError, match="preserve.*compute"):
        plan_job_resume(job, registry_path=registry, runs_root=runs)


def test_uncertain_submission_is_never_automatically_repeated(tmp_path, monkeypatch):
    job, registry, runs, _ = fixture(tmp_path, monkeypatch)
    plan = plan_job_resume(job, registry_path=registry, runs_root=runs)
    calls = []

    def lost_ack(*args, **kwargs):
        calls.append(True)
        raise ExecutionUncertainError("lost acknowledgement")

    monkeypatch.setattr("caddforge.core.execution.submit_prepared_workflow_job", lost_ack)
    kwargs = dict(
        registry_path=registry,
        runs_root=runs,
        idempotency_key="uncertain-resume-intent",
        expected_fingerprint=plan.fingerprint,
    )
    with pytest.raises(ExecutionUncertainError):
        resume_recorded_job(job, **kwargs)
    with pytest.raises(ExecutionUncertainError, match="uncertain"):
        resume_recorded_job(job, **kwargs)
    assert calls == [True]


def test_graph_resume_reuses_completed_child_under_shared_guard(tmp_path, monkeypatch):
    from caddforge.core.task_graph import Task, submit_task_graph

    job, registry, runs, tool = fixture(tmp_path, monkeypatch, graph=True)
    child_root = Path(job.run_directory) / "child"
    child_root.mkdir()
    child = Job(
        "child",
        "dummy",
        backend="local",
        run_directory=child_root,
        metadata={"parent_job_id": job.id, "section": "demo"},
    )
    persist_result(child, Result(child.id, "dummy", JobStatus.COMPLETED), registry_path=registry)
    job.metadata.update(child_job_ids=[child.id], child_run_directories={child.id: str(child_root)})
    job.save_metadata(Path(job.run_directory) / "metadata.json")
    record_job(job, registry)

    class GraphWorkflow(FlatWorkflow):
        def prepare_job(self):
            return get_job(job.id, registry_path=registry)

        def submit_prepared_job(self, parent, **kwargs):
            tasks = [Task(child, self.config, self.run)]
            return submit_task_graph(
                parent,
                tasks,
                Task(parent, self.config, self.run, dependencies=(child,), require_success=False),
                local_async=False,
            )

    tool.workflow_cls = GraphWorkflow
    plan = plan_job_resume(job, registry_path=registry, runs_root=runs)
    resumed = resume_recorded_job(
        job,
        registry_path=registry,
        runs_root=runs,
        idempotency_key="graph-resume-intent-123",
        expected_fingerprint=plan.fingerprint,
        local_async=False,
    )
    assert resumed.id == job.id and FlatWorkflow.calls == [job.id]
    assert get_job(child.id, registry_path=registry).status == JobStatus.COMPLETED


def test_slurm_resume_status_checks_use_bounded_batches(tmp_path, monkeypatch):
    from caddforge.core.backends.slurm import SlurmBackend

    calls = []

    def run(args, **kwargs):
        calls.append(args)
        assert kwargs["timeout"] == 30
        ids = args[args.index("--jobs") + 1].split(",")
        return SimpleNamespace(returncode=0, stdout="\n".join(f"{i}|COMPLETED" for i in ids))

    monkeypatch.setattr("caddforge.core.backends.slurm.subprocess.run", run)
    backend = SlurmBackend()
    jobs = [
        Job(
            str(i),
            "dummy",
            backend="slurm",
            run_directory=tmp_path / str(i),
            metadata={"slurm_job_id": str(i)},
        )
        for i in range(1001)
    ]
    statuses = backend.observe_statuses(jobs)
    assert len(calls) == 3 and all(s == JobStatus.COMPLETED for s in statuses.values())
