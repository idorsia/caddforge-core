from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from caddforge.core.job import Job
from caddforge.core.job import JobStatus
from caddforge.core.job_registry import get_job, record_job
from caddforge.core.result import Result
from caddforge.core.status_refresh import _parse_schrodinger_status, refresh_job_status


class _FakeSlurmBackend:
    status = JobStatus.PENDING
    started_at = None
    query_calls: list[bool] = []

    def __init__(self, registry_path=None) -> None:
        self.registry_path = registry_path

    def query_status(self, handle, *, persist=True):
        del handle
        self.query_calls.append(persist)
        return self.status

    def query_start_time(self, handle):
        del handle
        return self.started_at


def _slurm_job(tmp_path: Path, *, status: JobStatus = JobStatus.PENDING) -> Job:
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    job = Job(
        id="slurm-refresh",
        tool_name="demo",
        backend="slurm",
        status=status,
        run_directory=run_dir,
        metadata={"slurm_job_id": "12345"},
    )
    job.save_metadata(run_dir / "metadata.json")
    return job


def test_parse_schrodinger_status_prefers_explicit_status_line() -> None:
    output = """
    JobId: abc123
    Status: RUNNING
    Failed tasks: 0
    """
    assert _parse_schrodinger_status(output) == JobStatus.RUNNING


def test_parse_schrodinger_status_detects_explicit_failed_status() -> None:
    output = """
    JobId: abc123
    State=FAILED
    """
    assert _parse_schrodinger_status(output) == JobStatus.FAILED


def test_parse_schrodinger_status_returns_none_for_uninformative_text() -> None:
    assert _parse_schrodinger_status("no status field present") is None


def test_refresh_slurm_status_persists_controller_update(monkeypatch, tmp_path: Path) -> None:
    registry = tmp_path / "registry.sqlite"
    job = _slurm_job(tmp_path)
    record_job(job, registry_path=registry)
    _FakeSlurmBackend.status = JobStatus.RUNNING
    _FakeSlurmBackend.started_at = datetime.now().astimezone()
    _FakeSlurmBackend.query_calls = []
    monkeypatch.setattr("caddforge.core.status_refresh.SlurmBackend", _FakeSlurmBackend)

    refresh_job_status(job, registry_path=registry)

    recorded = get_job(job.id, registry_path=registry)
    assert recorded is not None
    assert recorded.status == JobStatus.RUNNING
    assert recorded.started_at == _FakeSlurmBackend.started_at
    assert _FakeSlurmBackend.query_calls == [False]


def test_refresh_slurm_prefers_failed_local_result_over_completed_slurm(
    monkeypatch, tmp_path: Path
) -> None:
    registry = tmp_path / "registry.sqlite"
    job = _slurm_job(tmp_path, status=JobStatus.RUNNING)
    record_job(job, registry_path=registry)
    results_dir = Path(job.run_directory) / "results"
    Result(
        job_id=job.id,
        tool_name=job.tool_name,
        status=JobStatus.FAILED,
    ).save(results_dir / "result_record.json")
    _FakeSlurmBackend.status = JobStatus.COMPLETED
    _FakeSlurmBackend.started_at = None
    _FakeSlurmBackend.query_calls = []
    monkeypatch.setattr("caddforge.core.status_refresh.SlurmBackend", _FakeSlurmBackend)

    refresh_job_status(job, registry_path=registry)

    recorded = get_job(job.id, registry_path=registry)
    assert recorded is not None
    assert recorded.status == JobStatus.FAILED


def test_refresh_slurm_uses_local_metadata_terminal_status(monkeypatch, tmp_path: Path) -> None:
    registry = tmp_path / "registry.sqlite"
    job = _slurm_job(tmp_path, status=JobStatus.RUNNING)
    record_job(job, registry_path=registry)
    metadata = job.to_metadata_dict()
    metadata["status"] = JobStatus.COMPLETED.value
    metadata["finished_at"] = datetime.now().astimezone().isoformat()
    (Path(job.run_directory) / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    _FakeSlurmBackend.status = JobStatus.COMPLETED
    _FakeSlurmBackend.started_at = None
    _FakeSlurmBackend.query_calls = []
    monkeypatch.setattr("caddforge.core.status_refresh.SlurmBackend", _FakeSlurmBackend)

    refresh_job_status(job, registry_path=registry)

    recorded = get_job(job.id, registry_path=registry)
    assert recorded is not None
    assert recorded.status == JobStatus.COMPLETED
    assert recorded.finished_at is not None
