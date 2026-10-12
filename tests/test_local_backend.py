from __future__ import annotations

import json
from pathlib import Path

from caddforge.core.backends.local import LocalBackend
from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result


def test_local_backend_submit_writes_outputs(tmp_path: Path) -> None:
    """Run a simple job and verify logs and results are written."""
    backend = LocalBackend(runs_root=tmp_path)
    job = Job(id="job-local", tool_name="demo", backend="local")

    def run_callable(job_obj: Job) -> Result:
        """Return a successful Result while writing to stdout."""
        print("hello local")
        return Result(job_id=job_obj.id, tool_name=job_obj.tool_name, status=JobStatus.COMPLETED)

    handle = backend.submit(job, run_callable)
    assert handle.job_id == "job-local"
    assert job.run_directory is not None

    stdout_log = Path(job.run_directory) / "stdout.log"
    stderr_log = Path(job.run_directory) / "stderr.log"
    results_json = Path(job.run_directory) / "results" / "results.json"
    metadata_json = Path(job.run_directory) / "metadata.json"

    assert stdout_log.exists()
    assert stderr_log.exists()
    assert results_json.exists()
    assert metadata_json.exists()

    content = stdout_log.read_text(encoding="utf-8")
    assert "hello local" in content

    metadata = json.loads(metadata_json.read_text(encoding="utf-8"))
    assert metadata["status"] == JobStatus.COMPLETED.value


def test_local_backend_does_not_export_results_by_default(tmp_path: Path) -> None:
    """Local completion should leave results in the run directory unless opted in."""
    submission = tmp_path / "submission"
    submission.mkdir()
    backend = LocalBackend(runs_root=tmp_path / "runs")
    job = Job(
        id="job-local-no-export",
        tool_name="demo",
        backend="local",
        metadata={"submission_cwd": str(submission)},
    )

    def run_callable(job_obj: Job) -> Result:
        return Result(job_id=job_obj.id, tool_name=job_obj.tool_name, status=JobStatus.COMPLETED)

    backend.submit(job, run_callable)

    assert job.run_directory is not None
    assert (Path(job.run_directory) / "results" / "results.json").exists()
    assert not (Path(job.run_directory) / "results_export.json").exists()
    assert list(submission.iterdir()) == []


def test_local_backend_exports_results_when_enabled(tmp_path: Path) -> None:
    """Local completion should use the existing export flow when opted in."""
    submission = tmp_path / "submission"
    submission.mkdir()
    backend = LocalBackend(runs_root=tmp_path / "runs")
    job = Job(
        id="job-local-export",
        tool_name="demo",
        backend="local",
        metadata={
            "submission_cwd": str(submission),
            "export_results": True,
            "job_name": "exported-job",
        },
    )

    def run_callable(job_obj: Job) -> Result:
        return Result(job_id=job_obj.id, tool_name=job_obj.tool_name, status=JobStatus.COMPLETED)

    backend.submit(job, run_callable)

    assert job.run_directory is not None
    assert (Path(job.run_directory) / "results_export.json").exists()
    assert (submission / "exported-job").exists()
