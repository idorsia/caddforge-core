"""Synthetic filesystem outages, replacement commits and controller recovery."""

from __future__ import annotations

import errno
import json
from pathlib import Path

import pytest
from test_result_and_export import family

from caddforge.core.artifact_retirement import plan_retirement, retire_artifacts, retired_paths
from caddforge.core.filesystem import atomic_write_json, file_sha256
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import REGISTRY_DISABLED_ENV, get_job, record_job
from caddforge.core.result import Result
from caddforge.core.results_export import export_results, export_status, request_export


def test_transient_copy_does_not_skip_other_replicas_and_reuses_target(tmp_path, monkeypatch):
    import caddforge.core.results_export as module

    parent, destination = family(tmp_path)
    real = module.copy_verified
    failures = [True]

    def flaky(source, target):
        if "replica_0" in source.parts and failures[0]:
            raise OSError(errno.EIO, "synthetic share outage")
        return real(source, target)

    monkeypatch.setattr(module, "copy_verified", flaky)
    assert export_results(parent, attempts=1) is None
    report = export_status(parent)
    assert report.state == "retrying" and report.next_retry_at
    target = Path(report.destination)
    assert (target / "replica_1/gamd/state.chk").exists()
    failures[0] = False
    delays = []
    assert export_results(parent, sleep=delays.append) == target
    assert not delays
    assert len(list(destination.iterdir())) == 2  # target + destination lock
    assert export_status(parent).state == "complete"


def test_five_passes_are_bounded_and_permissions_need_attention(tmp_path, monkeypatch):
    import caddforge.core.results_export as module

    parent, _ = family(tmp_path)

    def fail(*args):
        raise OSError(errno.EHOSTUNREACH, "outage")

    monkeypatch.setattr(module, "copy_verified", fail)
    delays = []
    assert export_results(parent, sleep=delays.append) is None
    assert delays == [1, 2, 4, 8]
    assert export_status(parent).attempts == 5

    def denied(*args):
        raise PermissionError(errno.EACCES, "permission")

    monkeypatch.setattr(module, "copy_verified", denied)
    assert export_results(parent, sleep=lambda _: pytest.fail("Permanent error retried")) is None
    assert export_status(parent).state == "needs_attention"


def test_committed_child_result_overrides_stale_metadata(tmp_path):
    parent, _ = family(tmp_path)
    directory = Path(parent.run_directory) / "replica_1"
    payload = json.loads((directory / "metadata.json").read_text())
    payload["status"] = "RUNNING"
    atomic_write_json(directory / "metadata.json", payload)
    Result("replica_1", "dummy", JobStatus.COMPLETED).save(directory / "results/result_record.json")
    assert export_results(parent)
    # A newer live attempt makes those older results ineligible.
    atomic_write_json(
        directory / "execution_attempt.json", {"phase": "running", "attempt_id": "new"}
    )
    assert export_results(parent, attempts=1) is None
    assert export_status(parent).pending_components == ["replica_1"]


def test_export_preserves_foreign_and_modified_files(tmp_path):
    parent, _ = family(tmp_path)
    target = export_results(parent)
    (target / "gamd/combined.xtc").write_text("user modification")
    assert export_results(parent, attempts=1) is None
    assert export_status(parent).state == "needs_attention"
    assert (target / "gamd/combined.xtc").read_text() == "user modification"


def test_retirement_requires_verified_replacements_and_retries_owned_files(tmp_path, monkeypatch):
    root = tmp_path / "job/results/archive"
    root.mkdir(parents=True)
    old, replacement = root / "old.npy", root / "trajectory.xtc"
    old.write_bytes(b"owned coordinates")
    replacement.write_bytes(b"verified trajectory")
    plan_retirement(
        root,
        files={old.name: file_sha256(old)},
        replacements={replacement.name: file_sha256(replacement)},
    )
    replacement.write_bytes(b"bad")
    assert retire_artifacts(root)["authorized"] is False
    assert old.exists()
    replacement.write_bytes(b"verified trajectory")
    real = Path.unlink

    def denied(path, *args, **kwargs):
        if path == old:
            raise OSError(errno.EIO, "cleanup outage")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", denied)
    report = retire_artifacts(root)
    assert report["authorized"] and report["state"] == "pending"
    assert "results/archive/old.npy" in retired_paths(tmp_path / "job")
    monkeypatch.setattr(Path, "unlink", real)
    assert retire_artifacts(root)["state"] == "complete"
    assert not old.exists()


def test_controller_adopts_legacy_partial_export_and_worker_never_needs_sqlite(
    tmp_path, monkeypatch
):
    from caddforge.core.maintenance import MaintenanceController

    parent, _ = family(tmp_path)
    registry = tmp_path / "registry.sqlite"
    record_job(parent, registry)
    request_export(parent)
    controller = MaintenanceController(registry)
    controller.tick()
    assert export_status(parent).state == "complete"
    assert get_job(parent.id, registry).status == JobStatus.COMPLETED
    monkeypatch.setenv(REGISTRY_DISABLED_ENV, "1")
    assert export_results(parent)  # Allocated workers rely only on durable files.


def test_scientific_result_commits_before_optional_export_and_survives_exception(
    tmp_path, monkeypatch
):
    import caddforge.core.lifecycle as module
    from caddforge.core.execution import load_result_for_job
    from caddforge.core.execution_state import begin_attempt, read_state

    root = tmp_path / "job"
    root.mkdir()
    job = Job("science", "dummy", run_directory=root, metadata={"export_results": True})
    begin_attempt(job)

    def broken_export(value):
        assert read_state(value)["phase"] == "terminal"
        assert load_result_for_job(value).status == JobStatus.COMPLETED
        raise OSError(errno.EIO, "optional export failed")

    monkeypatch.setattr(module, "export_results", broken_export)
    result = module.persist_result(
        job,
        Result(job.id, "dummy", JobStatus.COMPLETED),
        registry_path=tmp_path / "registry.sqlite",
    )
    assert result.status == JobStatus.COMPLETED
    assert read_state(job)["phase"] == "terminal"


def test_cli_status_is_read_only_and_incomplete_copy_has_nonzero_exit(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from caddforge.cli.main import app

    parent, _ = family(tmp_path)
    monkeypatch.setattr("caddforge.cli.main.get_job", lambda _: parent)
    response = CliRunner().invoke(app, ["export", parent.id, "--status"])
    assert response.exit_code == 0, response.output
    assert json.loads(response.output)["state"] == "not_requested"
    assert not (Path(parent.run_directory) / "results_export.json").exists()
    import caddforge.core.results_export as module

    def denied(*args):
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(module, "copy_verified", denied)
    response = CliRunner().invoke(app, ["export", parent.id])
    assert response.exit_code == 1
    assert "needs_attention" in response.output and "denied" in response.output


def test_resumed_attempt_pauses_existing_export_intent(tmp_path):
    from caddforge.core.execution_state import begin_attempt
    from caddforge.core.maintenance import MaintenanceController

    parent, destination = family(tmp_path)
    registry = tmp_path / "registry.sqlite"
    record_job(parent, registry)
    request_export(parent)
    begin_attempt(parent)
    assert export_results(parent) is None
    MaintenanceController(registry).tick()
    assert export_status(parent).state == "pending"
    assert not (destination / "ensemble").exists()


def test_missing_declared_artifact_is_not_silently_exported_as_complete(tmp_path):
    parent, _ = family(tmp_path)
    child = Path(parent.run_directory) / "replica_0"
    Result(
        "replica_0",
        "dummy",
        JobStatus.COMPLETED,
        paths={"trajectory": child / "results/missing.xtc"},
    ).save(child / "results/result_record.json")
    assert export_results(parent, attempts=1) is None
    report = export_status(parent)
    assert report.state == "needs_attention" and "missing" in report.error
    assert (Path(report.destination) / "replica_1/gamd/state.chk").exists()


def test_transient_metadata_outage_gets_the_same_bounded_retry_policy(tmp_path, monkeypatch):
    from caddforge.core import results_export as module

    parent, _ = family(tmp_path)
    real = module._json
    calls = 0

    def flaky(path):
        nonlocal calls
        if path.name == "metadata.json" and calls < 2:
            calls += 1
            raise OSError(errno.EIO, "metadata outage")
        return real(path)

    monkeypatch.setattr(module, "_json", flaky)
    delays = []
    assert export_results(parent, sleep=delays.append)
    assert delays == [1, 2]


def test_allocated_worker_keeps_optional_export_recovery_without_failing_science(
    tmp_path, monkeypatch
):
    from caddforge.core import lifecycle
    from caddforge.core.runtime_context import RuntimeContext

    root, scratch = tmp_path / "run", tmp_path / "scratch"
    root.mkdir()
    scratch.mkdir()
    job = Job("science", "dummy", run_directory=root, metadata={"export_results": True})
    context = RuntimeContext(
        root,
        root / "results",
        root / "stdout.log",
        root / "stderr.log",
        scratch,
        allocated_runtime=True,
    )
    monkeypatch.setattr(lifecycle, "export_results", lambda _: None)
    result = lifecycle.execute_job(
        job,
        lambda *_: Result(job.id, "dummy", JobStatus.COMPLETED),
        context,
        registry_path=tmp_path / "registry.sqlite",
    )
    assert result.status == JobStatus.COMPLETED
    record = json.loads((scratch / "export-recovery-science.json").read_text())
    assert record["job_id"] == job.id
    assert not (scratch / ".caddforge-retain").exists()
