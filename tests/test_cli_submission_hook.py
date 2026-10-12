from __future__ import annotations

from pathlib import Path

from caddforge.cli.main import _submit_prepared_workflow
from caddforge.config import BaseConfig
from caddforge.core.job import Job


class DummyConfig(BaseConfig):
    value: int = 1


class DummyWorkflow:
    tool_name = "dummy"

    def __init__(self, config: DummyConfig, backend_name: str = "local") -> None:
        self.config = config
        self.backend_name = backend_name
        self.called = False
        self.backend_options = None

    def prepare_job(self) -> Job:
        run_dir = Path(self.config.run_directory or Path("runs") / "dummy-job").resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        return Job(
            id="dummy-job",
            tool_name=self.tool_name,
            backend=self.backend_name,
            run_directory=run_dir,
            metadata={"section": "demo"},
        )

    def submit_prepared_job(self, job: Job, **kwargs: object):
        self.called = True
        self.backend_options = kwargs.get("backend_options")
        job.metadata["custom_submit_called"] = True
        return job


def test_submit_prepared_workflow_uses_custom_submission_hook(tmp_path: Path) -> None:
    cfg = DummyConfig(
        backend="slurm",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = DummyWorkflow(cfg, backend_name="slurm")

    result = _submit_prepared_workflow(
        workflow,
        cfg,
        backend_name="slurm",
        job_name=None,
        slurm_partition=None,
        slurm_time=None,
        slurm_account=None,
        slurm_nodes=None,
        slurm_ntasks=None,
        slurm_cpus_per_task=None,
        slurm_setup=[],
        slurm_env_pack=None,
        slurm_wheelhouse=None,
        slurm_requirements=None,
        extra_sbatch_options=[],
        emit=None,
    )

    assert workflow.called is True
    assert result.metadata["custom_submit_called"] is True
    assert workflow.backend_options is not None
