"""Canonical observability, publication and live CLI behavior without scientific engines."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from caddforge.config import BaseConfig
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_logs import LogCursor, iter_job_log_sources
from caddforge.core.job_registry import query_jobs, record_job
from caddforge.core.lifecycle import execute_job
from caddforge.core.log_sync import LogSync
from caddforge.core.processes import run_streaming
from caddforge.core.reporting import (
    JobReporting,
    current_reporter,
    read_progress,
    reported_workflow,
)
from caddforge.core.runtime_context import context_from_job


def setup_job(tmp_path, name="job", *, allocated=False):
    root = tmp_path / name
    root.mkdir()
    job = Job(
        name,
        "example",
        run_directory=root,
        status=JobStatus.RUNNING,
        metadata={"attempt_id": "attempt-1"},
    )
    context = context_from_job(job, allocated_runtime=allocated, scratch_dir=tmp_path / "scratch")
    return job, context


def test_snapshot_identity_unknown_work_and_resume_eta(tmp_path):
    job, context = setup_job(tmp_path)
    with JobReporting(job, context) as reporter:
        reporter.stage("charges", summary="Assigning charges")
        snapshot = read_progress(job)
        assert snapshot["schema_version"] == 2 and snapshot["job_id"] == job.id
        assert snapshot["attempt_id"] == "attempt-1"
        assert snapshot["percent"] is None and snapshot["eta_seconds"] is None
        assert snapshot["eta_unavailable_reason"] == "Work total is unknown"
        stage = reporter.stage("production", 100, initial=50)
        stage.started -= 4
        reporter.advance(75, force=True)
        snapshot = read_progress(job)
        assert snapshot["percent"] == 75
        assert 3.9 < snapshot["eta_seconds"] < 4.5
        assert "later stages" in snapshot["eta_scope"]
        reporter.finish("completed", stop_reason="converged")
        assert read_progress(job)["percent"] == 75
        assert read_progress(job)["status"] == "completed"


def test_heartbeat_does_not_claim_advancement_or_change_unknown_total(tmp_path):
    job, context = setup_job(tmp_path)
    with JobReporting(job, context) as reporter:
        reporter.stage("minimization")
        before = read_progress(job)
        time.sleep(0.002)
        reporter._heartbeat()
        after = read_progress(job)
        assert after["updated_at"] >= before["updated_at"]
        assert after["last_progress_at"] == before["last_progress_at"]
        assert after["current"] == before["current"] == 0
        assert after["percent"] is None


def test_stale_mismatched_and_terminal_snapshots_never_supply_eta(tmp_path):
    job, context = setup_job(tmp_path)
    with JobReporting(job, context) as reporter:
        reporter.stage("docking", 10)
        reporter._stage.started -= 10
        reporter.advance(5, force=True)
    path = context.results_dir / "progress.json"
    data = json.loads(path.read_text())
    data["updated_at"] = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    path.write_text(json.dumps(data))
    assert read_progress(job)["stale"] and read_progress(job)["eta_seconds"] is None
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(data))
    job.status = JobStatus.CANCELLED
    assert read_progress(job)["eta_seconds"] is None
    assert read_progress(job)["status"] == "cancelled"
    job.metadata["attempt_id"] = "attempt-2"
    assert read_progress(job) is None


def test_fresh_heartbeat_does_not_extend_an_old_measured_eta(tmp_path):
    job, context = setup_job(tmp_path)
    with JobReporting(job, context) as reporter:
        reporter.stage("production", 100)
        reporter._stage.started -= 10
        reporter.advance(50, force=True)
    path = context.results_dir / "progress.json"
    data = json.loads(path.read_text())
    assert data["eta_seconds"] > 0
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    data["last_progress_at"] = (
        datetime.now(timezone.utc) - timedelta(minutes=5)
    ).isoformat()
    path.write_text(json.dumps(data))
    snapshot = read_progress(job)
    assert not snapshot["stale"]
    assert snapshot["eta_seconds"] is None
    assert "No recent measured advancement" in snapshot["eta_unavailable_reason"]


def test_nested_worker_logger_attribution_and_restoration(tmp_path):
    parent, context = setup_job(tmp_path, "parent")
    child, child_context = setup_job(tmp_path, "child")
    logger = logging.getLogger("reporting_fixture")
    original = logger.level, logger.propagate, list(logger.handlers)
    with JobReporting(parent, context) as outer:
        outer.attach_logger(logger.name)
        logger.info("parent message")
        with JobReporting(child, child_context) as inner:
            inner.attach_logger(logger.name)
            logger.warning("child message")
        logger.info("parent returned")
    parent_text = (context.run_dir / "worker.log").read_text()
    child_text = (child_context.run_dir / "worker.log").read_text()
    assert "child message" not in parent_text
    assert "parent message" not in child_text
    assert "parent returned" in parent_text and "job=child" in child_text
    assert (logger.level, logger.propagate, logger.handlers) == original
    assert current_reporter() is None


def test_allocated_progress_outage_recovers_without_interrupting_science(tmp_path, monkeypatch):
    job, context = setup_job(tmp_path, allocated=True)
    real_copy = LogSync._copy_atomically
    unavailable = True

    def copy(source, destination):
        if unavailable:
            raise OSError("temporary share outage")
        return real_copy(source, destination)

    monkeypatch.setattr(LogSync, "_copy_atomically", staticmethod(copy))
    with JobReporting(job, context) as reporter:
        reporter.stage("calculation", 2)
        reporter.advance(1, force=True)
        assert not reporter.flush()
        assert reporter.snapshot_path.is_file()
        unavailable = False
        reporter.advance(2, force=True)
        assert reporter.flush()
    assert read_progress(job)["current"] == 2


def test_unresolved_publication_retains_recovery_and_scratch(tmp_path, monkeypatch):
    job, context = setup_job(tmp_path, allocated=True)
    monkeypatch.setattr(
        LogSync,
        "_copy_atomically",
        staticmethod(lambda *args: (_ for _ in ()).throw(OSError("offline"))),
    )
    with (
        pytest.raises(OSError, match="Reporting publication incomplete"),
        JobReporting(job, context) as reporter,
    ):
        reporter.stage("calculation", 1)
        reporter.advance(1)
    assert (reporter.work / "reporting_recovery.json").is_file()
    assert (context.scratch_dir / ".caddforge-retain").is_file()
    assert current_reporter() is None


def test_session_event_ids_survive_same_attempt_reentry(tmp_path):
    job, context = setup_job(tmp_path)
    for _ in range(2):
        with JobReporting(job, context) as reporter:
            reporter.logger.info("same attempt, new logging session")
    cursor = LogCursor()
    lines = cursor.read(context.run_dir / "worker.log", final=True)
    assert sum("same attempt, new logging session" in line for line in lines) == 2
    assert not cursor.read(context.run_dir / "worker.log", final=True)


def test_declared_engine_logs_scope_and_shared_discovery(tmp_path):
    job, context = setup_job(tmp_path)
    engine = context.results_dir / "openfe_stdout.log"
    engine.write_text("engine output\n")
    with JobReporting(job, context) as reporter:
        reporter.register_log(engine, label="OpenFE", stream="stdout")
        with pytest.raises(ValueError):
            reporter.register_log(tmp_path / "outside.log", label="bad")
    sources = list(iter_job_log_sources(job))
    assert {s.path.name for s in sources} >= {
        "stdout.log",
        "stderr.log",
        "worker.log",
        "openfe_stdout.log",
    }
    assert sum(s.path == engine for s in sources) == 1


def test_live_subprocess_output_is_visible_before_exit_and_timeout_terminates(tmp_path):
    out, err, release = tmp_path / "out", tmp_path / "err", tmp_path / "release"
    command = [
        sys.executable,
        "-c",
        "import sys,time,pathlib;print('started α',flush=True);p=pathlib.Path(sys.argv[1]);\nwhile not p.exists():time.sleep(.01)",
        str(release),
    ]
    errors = []

    def run():
        try:
            run_streaming(command, cwd=tmp_path, stdout_path=out, stderr_path=err)
        except BaseException as error:  # noqa: BLE001 - forward thread failures to the test assertion
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while (
            not out.exists() or "started α" not in out.read_text()
        ) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert "started α" in out.read_text() and thread.is_alive()
    finally:
        release.touch()
        thread.join(5)
    assert not errors and not thread.is_alive()
    with pytest.raises(subprocess.TimeoutExpired):
        run_streaming(
            [sys.executable, "-c", "import time;time.sleep(10)"],
            cwd=tmp_path,
            stdout_path=out,
            stderr_path=err,
            timeout=0.05,
            kill_process_group_on_timeout=True,
        )


def test_managed_failure_preserves_traceback_in_cli_discoverable_activity(tmp_path):
    job, context = setup_job(tmp_path)
    job.metadata.pop("attempt_id")

    class Workflow:
        config = BaseConfig()

        @reported_workflow("reporting_fixture")
        def run(self, job, context=None):
            current_reporter().stage("preparation")
            raise ValueError("scientific failure evidence")

    with pytest.raises(ValueError, match="scientific failure evidence"):
        execute_job(job, Workflow().run, context, registry_path=tmp_path / "registry.sqlite")
    assert job.status == JobStatus.FAILED
    text = (context.run_dir / "worker.log").read_text()
    assert "Traceback" in text and "scientific failure evidence" in text
    assert read_progress(job)["eta_seconds"] is None


def test_cli_follow_keeps_completed_campaign_open_for_live_child_and_custom_registry(
    tmp_path, monkeypatch, capsys
):
    from caddforge.cli import main

    registry = tmp_path / "custom.sqlite"
    parent, _ = setup_job(tmp_path, "campaign")
    child, _ = setup_job(tmp_path, "edge")
    parent.status = JobStatus.COMPLETED
    parent.metadata.update(
        completion_scope="submission",
        child_job_ids=[child.id],
        child_run_directories={child.id: str(child.run_directory)},
    )
    child.metadata["parent_job_id"] = parent.id
    child.status = JobStatus.RUNNING
    for job in (parent, child):
        job.save_metadata(Path(job.run_directory) / "metadata.json")
        record_job(job, registry_path=registry)
    (Path(child.run_directory) / "worker.log").write_text("edge is working\n")
    monkeypatch.setattr(main, "_maybe_refresh_status_from_backend", lambda *args, **kwargs: None)
    sleeps = []

    def complete(_delay):
        sleeps.append(1)
        child.status = JobStatus.COMPLETED
        record_job(child, registry_path=registry)
        with (Path(child.run_directory) / "worker.log").open("a") as handle:
            handle.write("edge finished\n")

    monkeypatch.setattr(main.time, "sleep", complete)
    main._follow_log(
        parent.id,
        Path(parent.run_directory) / "stdout.log",
        poll_interval=0.001,
        registry_path=registry,
    )
    output = capsys.readouterr().out
    assert "edge is working" in output and "edge finished" in output and sleeps
    active, _ = query_jobs(
        registry_path=registry, statuses=["RUNNING"], include_active_campaigns=True
    )
    assert not active
    child.status = JobStatus.RUNNING
    record_job(child, registry_path=registry)
    active, _ = query_jobs(
        registry_path=registry,
        statuses=["RUNNING"],
        include_active_campaigns=True,
        include_children=False,
    )
    assert [job.id for job in active] == [parent.id]


def test_cli_prints_activity_engine_output_and_stderr_from_custom_registry(tmp_path):
    from typer.testing import CliRunner

    from caddforge.cli import main

    job, context = setup_job(tmp_path)
    registry = tmp_path / "elsewhere.sqlite"
    with JobReporting(job, context) as reporter:
        reporter.stage("preparation", summary="Input checking")
        engine = context.results_dir / "engine.log"
        engine.write_text("engine message\n")
        reporter.register_log(engine, label="Engine", stream="stdout")
        (context.run_dir / "stderr.log").write_text("diagnostic message\n")
    record_job(job, registry_path=registry)
    response = CliRunner().invoke(main.app, ["logs", job.id, "--registry-path", str(registry)])
    assert response.exit_code == 0, response.output
    assert "Input checking" in response.output or 'stage="preparation"' in response.output
    assert "engine message" in response.output and "diagnostic message" in response.output


def test_chunked_terminal_logs_preserve_utf8_until_real_eof(tmp_path):
    path = tmp_path / "worker.log"
    text = "first αβγ\nsecond complete\nfinal α"
    path.write_text(text)
    cursor = LogCursor()
    output = []
    while cursor.offset < path.stat().st_size:
        output += cursor.read(path, final=True, max_bytes=3)
    assert "".join(output) == text
    assert "�" not in "".join(output)


def test_reporting_startup_failure_does_not_leak_context(tmp_path, monkeypatch):
    job, context = setup_job(tmp_path)
    original = Path.open

    def fail(path, *args, **kwargs):
        if path.name == "worker.log":
            raise OSError("local log storage unavailable")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail)
    with pytest.raises(OSError, match="local log storage"), JobReporting(job, context):
        pass
    assert current_reporter() is None


def test_resuming_archives_canonical_progress_and_declared_engine_logs(tmp_path):
    from caddforge.core.execution_state import begin_attempt

    job, context = setup_job(tmp_path)
    job.metadata.pop("attempt_id")
    begin_attempt(job)
    attempt = job.metadata["attempt_id"]
    with JobReporting(job, context) as reporter:
        reporter.stage("quickrun")
        engine = context.results_dir / "engine.log"
        engine.write_text("failed attempt engine evidence\n")
        reporter.register_log(engine, label="Engine")
        reporter.finish("failed")
    # Establish a terminal execution before beginning the next attempt.
    from caddforge.core.execution_state import set_phase

    set_phase(job, "terminal", status="FAILED")
    begin_attempt(job)
    archive = context.results_dir / "attempts" / attempt
    assert (archive / "progress.json").is_file()
    assert (archive / "worker.log").is_file()
    assert (archive / "logs/results/engine.log").read_text() == "failed attempt engine evidence\n"
    assert not engine.exists()
    assert read_progress(job) is None


def test_invalid_progress_numbers_are_unavailable_not_fabricated(tmp_path):
    job, context = setup_job(tmp_path)
    with JobReporting(job, context) as reporter:
        reporter.stage("calculation", 10)
        reporter.advance(2, force=True)
    path = context.results_dir / "progress.json"
    record = json.loads(path.read_text())
    record["percent"] = 123
    path.write_text(json.dumps(record))
    assert read_progress(job) is None


def test_rate_limited_advancement_retains_actual_activity_time(tmp_path):
    job, context = setup_job(tmp_path)
    with JobReporting(job, context) as reporter:
        stage = reporter.stage("calculation", 10)
        stage.interval = 1000
        before = read_progress(job)
        time.sleep(0.003)
        reporter.advance(1)
        reporter._heartbeat()
        after = read_progress(job)
        assert after["current"] == 1
        assert after["last_progress_at"] > before["last_progress_at"]
        reporter._heartbeat()
        assert read_progress(job)["last_progress_at"] == after["last_progress_at"]
