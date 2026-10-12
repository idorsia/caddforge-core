from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import Field

from caddforge.config import BaseConfig
from caddforge.core.execution import submit_workflow
from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow


class _DummyWorkflow(Workflow):
    tool_name = "dummy"

    def __init__(self, config: BaseConfig, backend_name: str | None = None):
        self.config = config
        self.backend_name = backend_name or config.backend or "local"

    def prepare_job(self) -> Job:
        run_dir = Path("runs") / "dummy"
        run_dir.mkdir(parents=True, exist_ok=True)
        return Job(
            id="dummy-job",
            tool_name=self.tool_name,
            backend=self.backend_name,
            run_directory=run_dir,
            created_at=datetime.now().astimezone(),
        )

    def run(self, job: Job) -> Result:
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            metrics={"ran": True},
            paths={},
            extra={},
        )


class _PathConfig(BaseConfig):
    input_path: Path
    extra_paths: list[Path] = Field(default_factory=list)
    output_path: Path | None = None


class _PathWorkflow(_DummyWorkflow):
    def __init__(self, config: _PathConfig, backend_name: str | None = None):
        super().__init__(config, backend_name=backend_name)
        self.config = config


def test_workflow_run_executes_inline_outside_slurm_allocation(monkeypatch) -> None:
    cfg = BaseConfig(backend="slurm")
    wf = _DummyWorkflow(cfg, backend_name="slurm")
    job = wf.prepare_job()

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)

    result = wf.run(job)
    assert result.status == JobStatus.COMPLETED
    assert result.metrics.get("ran") is True


def test_submit_workflow_uses_backend_for_slurm(monkeypatch, tmp_path) -> None:
    from caddforge.core import execution

    cfg = BaseConfig(backend="slurm", run_directory=tmp_path / "run", registry_path=tmp_path / "registry.sqlite")
    wf = _DummyWorkflow(cfg, backend_name="slurm")
    calls: list[str] = []

    class _FakeBackend:
        def submit(self, submitted_job, run_callable):
            calls.append(submitted_job.id)
            assert callable(run_callable)
            return type("Handle", (), {"job_id": submitted_job.id, "slurm_job_id": "12345"})()

    monkeypatch.setattr(execution, "build_backend", lambda *_a, **_k: _FakeBackend())
    job = submit_workflow(wf, cfg, backend_name="slurm", runs_root=tmp_path / "runs")
    assert job.id == "dummy-job"
    assert calls == ["dummy-job"]


def test_submit_workflow_resolves_existing_relative_paths_for_slurm_payload(
    monkeypatch, tmp_path
) -> None:
    from caddforge.core import execution

    submission_dir = tmp_path / "submission"
    submission_dir.mkdir()
    input_path = submission_dir / "ligand.sdf"
    extra_path = submission_dir / "reference.sdf"
    input_path.write_text("ligand", encoding="utf-8")
    extra_path.write_text("reference", encoding="utf-8")
    monkeypatch.chdir(submission_dir)

    cfg = _PathConfig(
        backend="slurm",
        input_path=Path("ligand.sdf"),
        extra_paths=[Path("reference.sdf")],
        output_path=Path("future-output.sdf"),
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    wf = _PathWorkflow(cfg, backend_name="slurm")

    class _FakeBackend:
        def submit(self, submitted_job, run_callable):
            del submitted_job, run_callable
            assert cfg.input_path == input_path.resolve()
            assert cfg.extra_paths == [extra_path.resolve()]
            assert cfg.output_path == Path("future-output.sdf")
            assert wf.config.input_path == input_path.resolve()
            return type("Handle", (), {"job_id": "dummy-job", "slurm_job_id": "12345"})()

    monkeypatch.setattr(execution, "build_backend", lambda *_a, **_k: _FakeBackend())

    submit_workflow(wf, cfg, backend_name="slurm", submission_cwd=submission_dir)


def test_workflow_run_executes_inline_inside_slurm_allocation(monkeypatch) -> None:
    cfg = BaseConfig(backend="slurm")
    wf = _DummyWorkflow(cfg, backend_name="slurm")
    job = wf.prepare_job()

    monkeypatch.setenv("SLURM_JOB_ID", "1")
    result = wf.run(job)
    assert result.status == JobStatus.COMPLETED
    assert result.metrics.get("ran") is True
