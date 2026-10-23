from __future__ import annotations

import json
from pathlib import Path

from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result
from caddforge.core.results_export import export_results, should_auto_export_results


def family(tmp_path):
    root = tmp_path / "run"
    (root / "results/gamd").mkdir(parents=True)
    (root / "results/gamd/combined.xtc").write_text("combined frames")
    destination = tmp_path / "exports"
    destination.mkdir()
    parent = Job(
        id="parent",
        tool_name="dummy",
        status=JobStatus.COMPLETED,
        run_directory=root,
        metadata={
            "export_results": True,
            "submission_cwd": str(destination),
            "job_name": "ensemble",
            "results_export_include_children": True,
            "child_run_directories": {},
        },
    )
    for name in ("pilot", "replica_0", "replica_1"):
        directory = root / name
        (directory / "results/gamd").mkdir(parents=True)
        (directory / "results/gamd/state.chk").write_text(name)
        (directory / "worker.log").write_text(f"{name} activity")
        child = Job(
            id=name,
            tool_name="dummy",
            run_directory=directory,
            status=JobStatus.FAILED if name == "replica_1" else JobStatus.COMPLETED,
            metadata={"parent_job_id": parent.id, "export_results": False},
        )
        child.save_metadata(directory / "metadata.json")
        parent.metadata["child_run_directories"][name] = str(directory)
    parent.save_metadata(root / "metadata.json")
    return parent, destination


def test_nested_workflows_export_and_discover_declared_replica_logs(tmp_path):
    from caddforge.core.job_logs import iter_job_log_sources
    parent, destination = family(tmp_path)
    owner_root = Path(parent.metadata['child_run_directories']['pilot'])
    owner = Job.from_metadata_dict(json.loads((owner_root/'metadata.json').read_text()))
    nested = owner_root/'replica';(nested/'results').mkdir(parents=True)
    (nested/'results/frame.xtc').write_text('synthetic nested trajectory')
    (nested/'worker.log').write_text('nested replica activity')
    child = Job('nested-replica','dummy',status=JobStatus.COMPLETED,run_directory=nested,metadata={'parent_job_id':owner.id})
    child.save_metadata(nested/'metadata.json')
    owner.metadata['child_run_directories']={child.id:str(nested)}
    owner.save_metadata(owner_root/'metadata.json')
    target=export_results(parent)
    assert (target/'pilot/replica/frame.xtc').read_text()=='synthetic nested trajectory'
    assert any(source.path==nested/'worker.log' for source in iter_job_log_sources(parent))


def test_family_export_has_one_directory_and_removes_only_owned_obsolete_files(
    tmp_path, monkeypatch
):
    import shutil

    parent, destination = family(tmp_path)
    monkeypatch.setattr(
        shutil,
        "copystat",
        lambda *a, **k: (_ for _ in ()).throw(PermissionError("metadata forbidden")),
    )
    target = export_results(parent)
    assert target == destination / "ensemble"
    assert (target / "gamd/combined.xtc").is_file()
    for name in ("pilot", "replica_0", "replica_1"):
        assert (target / name / "gamd/state.chk").read_text() == name
        assert (target / name / "worker.log").is_file()
    index = json.loads((target / "export_index.json").read_text())
    assert index["components"][-1]["status"] == "FAILED"
    (target / "notes.txt").write_text("user notes")
    (target / "pilot/gamd/state.chk").write_text("user modified old artifact")
    (Path(parent.run_directory) / "replica_0/results/gamd/state.chk").unlink()
    (Path(parent.run_directory) / "pilot/results/gamd/state.chk").unlink()
    assert export_results(parent) == target
    assert not (target / "replica_0/gamd/state.chk").exists()
    assert (target / "pilot/gamd/state.chk").read_text() == "user modified old artifact"
    assert (target / "notes.txt").read_text() == "user notes"
    assert len(list(destination.glob("ensemble*"))) == 1


def test_failed_export_reuses_reservation_and_serializes_competing_call(tmp_path, monkeypatch):
    import threading
    import caddforge.core.results_export as module

    parent, destination = family(tmp_path)
    real = module.copy_verified
    started, release = threading.Event(), threading.Event()
    outcome = []

    def blocked(source, target):
        started.set()
        assert release.wait(3)
        raise OSError("synthetic interrupted export")

    monkeypatch.setattr(module, "copy_verified", blocked)
    worker = threading.Thread(target=lambda: outcome.append(export_results(parent)))
    worker.start()
    try:
        assert started.wait(3)
        assert export_results(parent) is None
    finally:
        release.set()
        worker.join(3)
    assert outcome == [None]
    marker = Path(parent.run_directory) / "results_export.json"
    state = json.loads(marker.read_text())
    assert state["complete"] is False
    monkeypatch.setattr(module, "copy_verified", real)
    assert str(export_results(parent)) == state["exported_to"]
    assert json.loads(marker.read_text())["complete"] is True
    assert len(list(destination.glob("ensemble*"))) == 1


def test_family_export_waits_for_parent_and_rejects_foreign_children(tmp_path):
    parent, destination = family(tmp_path)
    parent.status = JobStatus.RUNNING
    assert not should_auto_export_results(parent)
    assert export_results(parent) is None
    parent.status = JobStatus.COMPLETED
    parent.metadata["child_run_directories"]["foreign"] = str(tmp_path / "foreign")
    assert export_results(parent) is None
    assert not list(destination.glob("ensemble*"))


def test_family_export_indexes_dependency_blocked_children_without_copying_live_files(tmp_path):
    parent, _ = family(tmp_path)
    parent.status = JobStatus.FAILED
    metadata = Path(parent.run_directory) / "replica_1/metadata.json"
    payload = json.loads(metadata.read_text())
    payload["status"] = "PENDING"
    metadata.write_text(json.dumps(payload))
    assert export_results(parent, attempts=1) is None
    state = json.loads((Path(parent.run_directory) / "results_export.json").read_text())
    assert state["complete"] is False
    assert state["pending_components"] == ["replica_1"]
    target = Path(state["exported_to"])
    assert (target / "pilot/gamd/state.chk").is_file()
    assert not (target / "replica_1").exists()
    index = json.loads((target / "export_index.json").read_text())
    child = next(item for item in index["components"] if item["job_id"] == "replica_1")
    assert child["available"] is False and child["files"] == []
    assert "no confirmed terminal metadata" in child["unavailable_reason"]


def test_family_refresh_keeps_previous_copies_of_temporarily_unavailable_child(tmp_path):
    parent, _ = family(tmp_path)
    target = export_results(parent)
    metadata = Path(parent.run_directory) / "replica_1/metadata.json"
    payload = json.loads(metadata.read_text())
    payload["status"] = "PENDING"
    metadata.write_text(json.dumps(payload))
    assert export_results(parent, attempts=1) is None
    assert (target / "replica_1/gamd/state.chk").read_text() == "replica_1"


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


def test_export_metadata_outage_does_not_interrupt_result_persistence(tmp_path, monkeypatch):
    import caddforge.core.results_export as module

    job = Job(id="safe", tool_name="dummy", run_directory=tmp_path,
              metadata={"export_results": True})

    def unavailable(path):
        raise OSError("metadata share temporarily offline")

    monkeypatch.setattr(module, "_json", unavailable)
    assert should_auto_export_results(job)
    assert export_results(job) is None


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

    # Old markers without file hashes cannot establish ownership of a changed
    # destination. Preserve it until the user resolves the conflict.
    assert export_results(job) is None
    assert (target / "results.json").read_text() == '{"status":"RUNNING"}'
    (target / "results.json").unlink()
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
