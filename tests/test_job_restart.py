"""Restart copies work on metadata-restricted shares and retain preparation failures."""

import json
from pathlib import Path

import pytest
from pydantic import Field

from caddforge.config import BaseConfig
from caddforge.core.execution import load_result_for_job, submit_workflow
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import get_job
from caddforge.core.job_restart import rebase_restart_bound_paths
from caddforge.core.lifecycle import JobPreparationError


class RestartInputs(BaseConfig):
    input_path: Path
    directory_path: Path | None = None
    references: list[Path] = Field(default_factory=list)


def test_file_and_directory_retention_never_require_filesystem_metadata(tmp_path, monkeypatch):
    import os
    import shutil

    old, new = tmp_path / "old", tmp_path / "new"
    upload = old / "uploads/protein.pdb"
    upload.parent.mkdir(parents=True)
    upload.write_bytes(b"protein input\n")
    library = old / "library"
    (library / "empty").mkdir(parents=True)
    (library / "data.sdf").write_bytes(b"ligands\n")
    external = tmp_path / "external"
    external.write_bytes(b"keep original reference")
    config = RestartInputs(input_path=upload, directory_path=library, references=[upload, external])

    def unsupported(*args, **kwargs):
        raise PermissionError("Shared filesystem rejects metadata changes")

    for name in ("copy2", "copystat", "copytree"):
        monkeypatch.setattr(shutil, name, unsupported)
    for name in ("utime", "chmod"):
        monkeypatch.setattr(os, name, unsupported)
    assert rebase_restart_bound_paths(config, old_run_dir=old, new_run_dir=new)
    assert config.input_path.read_bytes() == upload.read_bytes()
    assert config.directory_path == new / "library"
    assert (config.directory_path / "data.sdf").read_bytes() == b"ligands\n"
    assert (config.directory_path / "empty").is_dir()
    assert config.references == [config.input_path, external]


@pytest.mark.parametrize("directory", [False, True])
def test_corrupt_copies_are_not_published_or_treated_as_success(tmp_path, monkeypatch, directory):
    import shutil

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    source = old / "input.dat"
    source.write_bytes(b"scientific input")
    config = RestartInputs(input_path=old if directory else source)

    def corrupt(source, destination):
        Path(destination).write_bytes(b"corrupt")

    monkeypatch.setattr(shutil, "copyfile", corrupt)
    with pytest.raises(OSError, match="checksum mismatch|fully copied"):
        rebase_restart_bound_paths(config, old_run_dir=old, new_run_dir=new)
    assert source.read_bytes() == b"scientific input"
    assert not (new / "input.dat").exists()


class PreparedWorkflow:
    def prepare_job(self):
        return Job(id="prepared", tool_name="example")

    def run(self, job):
        raise AssertionError("No scientific execution is expected")


@pytest.mark.parametrize("persistence_failure", [False, True])
def test_preparation_failure_is_terminal_and_never_reaches_backend(
    tmp_path, monkeypatch, persistence_failure
):
    from caddforge.core.result import Result

    registry = tmp_path / "jobs.sqlite"
    config = BaseConfig(registry_path=registry)
    workflow = PreparedWorkflow()
    workflow.config = config

    def unexpected_backend(*args, **kwargs):
        raise AssertionError("Backend must not be invoked")

    monkeypatch.setattr("caddforge.core.execution.build_backend", unexpected_backend)
    if persistence_failure:

        def unavailable(*args, **kwargs):
            raise OSError("Result publication unavailable")

        monkeypatch.setattr(Result, "save", unavailable)

    def retain(job):
        raise PermissionError("Cannot copy restart input")

    with pytest.raises(JobPreparationError, match="before submission.*Cannot copy") as failure:
        submit_workflow(
            workflow,
            config,
            backend_name="slurm",
            runs_root=tmp_path / "runs",
            prepared_job_callback=retain,
        )
    job = get_job("prepared", registry_path=registry)
    assert job.status == JobStatus.FAILED and job.started_at is None
    assert job.metadata["backend_submission_attempted"] is False
    assert failure.value.job.id == job.id
    assert "Cannot copy restart input" in (job.run_directory / "worker.log").read_text()
    if not persistence_failure:
        result = load_result_for_job(job)
        assert result.status == JobStatus.FAILED
        assert result.extra["failure_phase"] == "preparation"
        assert "PermissionError" in result.extra["traceback"]
    assert json.loads((job.run_directory / "metadata.json").read_text())["status"] == "FAILED"


def test_lost_backend_acknowledgement_is_not_a_preparation_failure(tmp_path, monkeypatch):
    registry = tmp_path / "jobs.sqlite"
    config = BaseConfig(registry_path=registry)
    workflow = PreparedWorkflow()
    workflow.config = config

    class Backend:
        def submit(self, job, run):
            raise RuntimeError("Lost scheduler acknowledgement")

    monkeypatch.setattr("caddforge.core.execution.build_backend", lambda *args, **kwargs: Backend())
    with pytest.raises(RuntimeError, match="Lost scheduler") as failure:
        submit_workflow(
            workflow,
            config,
            backend_name="slurm",
            runs_root=tmp_path / "runs",
            prepared_job_callback=lambda job: None,
        )
    assert not isinstance(failure.value, JobPreparationError)
    job = get_job("prepared", registry_path=registry)
    assert job.status == JobStatus.PENDING
    assert "backend_submission_attempted" not in job.metadata
