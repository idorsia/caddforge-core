"""External measurements remain observational, bounded and GUI-compatible."""

import logging
import subprocess
import sys
from types import SimpleNamespace

import pytest

from caddforge.core import progress
from caddforge.core.engine_progress import EngineProgressReader, EngineTelemetry
from caddforge.core.job import Job, JobStatus
from caddforge.core.processes import run_streaming
from caddforge.core.reporting import JobReporting, read_progress
from caddforge.core.runtime_context import context_from_job


def test_native_clock_excludes_prior_work_and_heartbeats_cannot_refresh_measurement(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    stage = progress.StageProgress(
        "production", 100, initial=50, logger=logging.getLogger(__name__)
    )
    stage.update(75, measured_elapsed_seconds=4, measurement_timeout_seconds=10)
    assert stage.snapshot()["eta_seconds"] == 4
    clock[0] += 7
    assert stage.snapshot()["rate_per_second"] == 6.25
    stage.update(75, measured_elapsed_seconds=4)  # Duplicate polling is not a measurement.
    clock[0] += 4
    assert stage.snapshot()["eta_seconds"] is None
    assert stage.snapshot()["eta_unavailable_reason"] == "No recent engine measurements"
    stage.update(80, measured_elapsed_seconds=8)
    assert stage.snapshot()["eta_seconds"] == pytest.approx(20 / (30 / 8))
    for bad in (-1, float("nan"), float("inf"), 7):
        with pytest.raises(ValueError):
            stage.update(85, measured_elapsed_seconds=bad)
    stage.update(80, status="failed")
    assert stage.snapshot()["eta_seconds"] is None


def reporter_job(tmp_path):
    job = Job(
        "test",
        "test",
        status=JobStatus.RUNNING,
        run_directory=tmp_path / "run",
        metadata={"attempt_id": "a"},
    )
    context = context_from_job(job)
    return job, context, JobReporting(job, context)


def test_reader_handles_partial_lines_attempts_retries_and_gui_snapshot(tmp_path):
    job, _context, reporting = reporter_job(tmp_path)
    path = tmp_path / "events.jsonl"
    writer = EngineTelemetry(path, "invocation", interval_seconds=0)
    with reporting as reporter:
        reader = EngineProgressReader(path, "invocation", reporter)
        reader.poll()  # Not created yet.
        event = {
            "kind": "sample",
            "stage": "Complex · repeat 1 · production",
            "stage_id": "unit/attempt-1/production",
            "initial": 20,
            "current": 30,
            "total": 100,
            "unit": "iterations",
            "elapsed_seconds": 5,
        }
        writer.emit(**event)
        encoded = path.read_bytes()
        path.write_bytes(encoded[:-5])
        reader.poll()
        assert not reader.active
        with path.open("ab") as handle:
            handle.write(encoded[-5:])
        reader.poll()
        snapshot = read_progress(job)
        assert snapshot["schema_version"] == 2
        assert snapshot["percent"] == 30
        assert snapshot["eta_seconds"] == 35
        first_instance = snapshot["stage_instance"]
        writer.emit(**{**event, "current": 29, "elapsed_seconds": 6})
        reader.poll()
        assert reporter.active_stage.current == 30
        # A replaced/truncated sidecar cannot replay an earlier stage/event.
        path.write_bytes(encoded)
        reader.poll()
        assert reporter.active_stage.current == 30
        stale_writer = EngineTelemetry(path, "other-attempt", interval_seconds=0)
        stale_writer.emit(**{**event, "current": 90})
        reader.poll()
        assert reporter.active_stage.current == 30
        writer.emit(
            **{**event, "stage_id": "unit/attempt-2/production", "current": 1, "initial": 0}
        )
        reader.poll()
        assert reporter.active_stage.current == 1
        assert read_progress(job)["stage_instance"] > first_instance
        assert read_progress(job)["eta_seconds"] == 495


def test_bad_or_oversized_telemetry_does_not_destroy_last_valid_snapshot(tmp_path):
    job, _, reporting = reporter_job(tmp_path)
    path = tmp_path / "events"
    with reporting as reporter:
        reader = EngineProgressReader(path, "i", reporter)
        path.write_bytes(b"{broken}\n" + b"x" * 17000)
        reader.poll()
        assert len(reader._buffer) <= 16384
        with path.open("ab") as stream:
            stream.write(b"\n")
        writer = EngineTelemetry(path, "i")
        writer.emit(
            force=True,
            kind="stage",
            stage_id="eq",
            stage="Equilibration",
            reason="Opaque engine call",
        )
        reader.poll()
        assert read_progress(job)["eta_unavailable_reason"] == "Opaque engine call"
        assert read_progress(job)["percent"] is None


def test_telemetry_io_failure_disables_only_reporting(tmp_path):
    path = tmp_path / "directory"
    path.mkdir()
    writer = EngineTelemetry(path, "invocation")
    writer.emit(kind="stage", stage_id="x", stage="x")
    assert writer.disabled
    writer.emit(kind="stage", stage_id="y", stage="y")


def test_observer_exception_does_not_kill_or_rerun_process(tmp_path):
    calls = []
    marker = tmp_path / "marker"

    def broken():
        calls.append(1)
        raise RuntimeError("monitor failed")

    result = run_streaming(
        [
            sys.executable,
            "-c",
            "import pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text('one run'); print('live',flush=True); time.sleep(.05); sys.exit(7)",
            str(marker),
        ],
        cwd=tmp_path,
        stdout_path=tmp_path / "out",
        stderr_path=tmp_path / "err",
        on_poll=broken,
        poll_interval_seconds=0.01,
    )
    assert result.returncode == 7
    assert calls == [1]
    assert marker.read_text() == "one run"
    assert "live" in result.stdout


@pytest.mark.parametrize("group", [False, True])
def test_observed_process_timeout_preserves_diagnostics_and_reaps_child(tmp_path, group):
    pidfile = tmp_path / "pid"
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        run_streaming(
            [
                sys.executable,
                "-c",
                "import os,pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); print('before timeout',flush=True); time.sleep(60)",
                str(pidfile),
            ],
            cwd=tmp_path,
            stdout_path=tmp_path / "out",
            stderr_path=tmp_path / "err",
            timeout=0.5,
            on_poll=lambda: None,
            poll_interval_seconds=0.01,
            kill_process_group_on_timeout=group,
        )
    assert "before timeout" in caught.value.output
    import os

    with pytest.raises(ProcessLookupError):
        os.kill(int(pidfile.read_text()), 0)
