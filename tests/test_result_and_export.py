from __future__ import annotations

import json
from pathlib import Path

from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result
from caddforge.core.results_export import export_results, should_auto_export_results


def test_result_serialization_roundtrip(tmp_path: Path) -> None:
    """Round-trip Result through dict and JSON file."""
    result = Result(
        job_id="job-1",
        tool_name="demo",
        status=JobStatus.COMPLETED,
        metrics={"score": 1.5},
        paths={"artifact": tmp_path / "out.txt"},
        extra={"note": "ok"},
    )
    as_dict = result.to_dict()
    assert as_dict["paths"]["artifact"] == str(tmp_path / "out.txt")

    restored = Result.from_dict(as_dict)
    assert restored.job_id == result.job_id
    assert restored.paths["artifact"] == tmp_path / "out.txt"

    out_path = tmp_path / "results.json"
    result.save(out_path)
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["status"] == JobStatus.COMPLETED.value


def test_should_auto_export_results_defaults_to_false(tmp_path: Path) -> None:
    """Automatic export is opt-in."""
    job = Job(id="job-auto-default", tool_name="demo", backend="local", run_directory=tmp_path)
    assert should_auto_export_results(job) is False


def test_should_auto_export_results_reads_job_metadata(tmp_path: Path) -> None:
    """Automatic export can be enabled by persisted job metadata."""
    job = Job(
        id="job-auto-enabled",
        tool_name="demo",
        backend="local",
        run_directory=tmp_path,
        metadata={"export_results": True},
    )
    assert should_auto_export_results(job) is True


def test_export_results_to_submission_dir(tmp_path: Path) -> None:
    """Export results into submission cwd with marker and metadata update."""
    run_dir = tmp_path / "run"
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True)
    (results_dir / "results.json").write_text("{}", encoding="utf-8")
    (run_dir / "stdout.log").write_text("stdout text\n", encoding="utf-8")
    (run_dir / "stderr.log").write_text("stderr text\n", encoding="utf-8")

    submission = tmp_path / "submission"
    submission.mkdir()

    job = Job(
        id="job-2",
        tool_name="demo",
        backend="local",
        run_directory=run_dir,
        metadata={"submission_cwd": str(submission), "section": "utils"},
    )
    job.save_metadata(run_dir / "metadata.json")

    target = export_results(job)
    assert target is not None
    assert target.exists()
    assert (run_dir / "results_export.json").exists()
    assert (target / "stdout.log").exists()
    assert (target / "stderr.log").exists()

    # Second export should remain idempotent and return the existing target.
    assert export_results(job) == target

    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["metadata"]["results_exported"] is True


def test_export_results_with_named_job(tmp_path: Path) -> None:
    """Use job_name to determine export destination."""
    run_dir = tmp_path / "run"
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True)
    (results_dir / "results.json").write_text("{}", encoding="utf-8")
    (run_dir / "stdout.log").write_text("stdout text\n", encoding="utf-8")

    submission = tmp_path / "submission"
    submission.mkdir()

    job = Job(
        id="job-3",
        tool_name="demo",
        backend="local",
        run_directory=run_dir,
        metadata={"submission_cwd": str(submission), "job_name": "my-job"},
    )
    job.save_metadata(run_dir / "metadata.json")

    target = export_results(job)
    assert target is not None
    assert target.name.startswith("my-job")
    assert (target / "stdout.log").exists()


def test_export_results_backfills_logs_for_already_exported_job(tmp_path: Path) -> None:
    """When already exported, re-running export should backfill missing logs."""
    run_dir = tmp_path / "run"
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True)
    (results_dir / "results.json").write_text("{}", encoding="utf-8")
    (run_dir / "stdout.log").write_text("stdout text\n", encoding="utf-8")
    (run_dir / "stderr.log").write_text("stderr text\n", encoding="utf-8")

    submission = tmp_path / "submission"
    submission.mkdir()
    target = submission / "my-export"
    target.mkdir()
    (target / "results.json").write_text("{}", encoding="utf-8")

    (run_dir / "results_export.json").write_text(
        json.dumps({"exported_to": str(target), "exported_at": "2026-01-01T00:00:00+00:00"}),
        encoding="utf-8",
    )

    job = Job(
        id="job-4",
        tool_name="demo",
        backend="local",
        run_directory=run_dir,
        metadata={"submission_cwd": str(submission), "job_name": "my-job"},
    )

    exported = export_results(job)
    assert exported == target
    assert (target / "stdout.log").exists()
    assert (target / "stderr.log").exists()


def test_export_results_syncs_new_artifacts_for_existing_export(tmp_path: Path) -> None:
    """Existing exports should receive newly created results artifacts."""
    run_dir = tmp_path / "run"
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True)
    (results_dir / "results.json").write_text('{"status":"RUNNING"}', encoding="utf-8")
    (run_dir / "stdout.log").write_text("stdout text\n", encoding="utf-8")

    submission = tmp_path / "submission"
    submission.mkdir()
    target = submission / "my-export"
    target.mkdir()
    (target / "results.json").write_text('{"status":"RUNNING"}', encoding="utf-8")

    (run_dir / "results_export.json").write_text(
        json.dumps({"exported_to": str(target), "exported_at": "2026-01-01T00:00:00+00:00"}),
        encoding="utf-8",
    )

    # Simulate detached finalization creating additional artifacts and updated summary.
    (results_dir / "results.json").write_text('{"status":"COMPLETED"}', encoding="utf-8")
    (results_dir / "best_scores.csv").write_text("ligand,best_score\nA,-9.1\n", encoding="utf-8")

    job = Job(
        id="job-6",
        tool_name="demo",
        backend="local",
        run_directory=run_dir,
        metadata={"submission_cwd": str(submission), "job_name": "my-job"},
    )

    exported = export_results(job)
    assert exported == target
    assert (target / "best_scores.csv").exists()
    assert json.loads((target / "results.json").read_text(encoding="utf-8"))["status"] == "COMPLETED"


def test_export_results_recovers_submission_cwd_from_metadata_file(tmp_path: Path) -> None:
    """Export should still work when submission_cwd is missing in registry metadata."""
    run_dir = tmp_path / "run"
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True)
    (results_dir / "results.json").write_text("{}", encoding="utf-8")
    (run_dir / "stdout.log").write_text("stdout text\n", encoding="utf-8")

    submission = tmp_path / "submission"
    submission.mkdir()

    # Simulate a stale registry entry where submission_cwd is absent on the Job object,
    # but present in run metadata.json written during submission.
    metadata_payload = {
        "job_id": "job-5",
        "tool_name": "demo",
        "backend": "local",
        "status": JobStatus.RUNNING.value,
        "created_at": "2026-01-01T00:00:00+00:00",
        "started_at": None,
        "finished_at": None,
        "run_directory": str(run_dir),
        "metadata": {"submission_cwd": str(submission), "job_name": "my-job"},
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    job = Job(
        id="job-5",
        tool_name="demo",
        backend="local",
        run_directory=run_dir,
        metadata={"job_name": "my-job"},
    )

    target = export_results(job)
    assert target is not None
    assert target.exists()
    assert (target / "results.json").exists()


def test_export_results_uses_explicit_fallback_for_gui_submissions(tmp_path: Path) -> None:
    """Manual export should work for jobs that never recorded submission_cwd."""
    run_dir = tmp_path / "run"
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True)
    (results_dir / "results.json").write_text("{}", encoding="utf-8")

    fallback = tmp_path / "manual-export"
    fallback.mkdir()

    job = Job(
        id="job-7",
        tool_name="demo",
        backend="local",
        run_directory=run_dir,
        metadata={"section": "utils", "job_name": "gui-job"},
    )
    job.save_metadata(run_dir / "metadata.json")

    target = export_results(job, submission_cwd_fallback=fallback)
    assert target is not None
    assert target.parent == fallback
    assert (target / "results.json").exists()
