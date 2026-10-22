"""Tests for resilient CLI log following."""

from __future__ import annotations

from pathlib import Path

from caddforge.cli import main
from caddforge.core.job import Job, JobStatus


def test_follow_log_handles_replaced_snapshot_without_duplicate_events(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    log_path = tmp_path / "stdout.log"
    log_path.write_text(
        "[INFO event=1] first " + ("x" * 100) + "\n[INFO event=2] second\n",
        encoding="utf-8",
    )
    job = Job(
        id="job-1",
        tool_name="dummy",
        run_directory=tmp_path,
        status=JobStatus.COMPLETED,
    )
    monkeypatch.setattr(main, "get_job", lambda _job_id: job)
    monkeypatch.setattr(main, "refresh_child_jobs_status", lambda *args, **kwargs: 0)
    monkeypatch.setattr("caddforge.core.job_registry.child_job_counts", lambda *args, **kwargs: {})
    monkeypatch.setattr(main, "_maybe_refresh_status_from_backend", lambda _job, **kwargs: None)
    ticks = iter((0.0, 2.0))
    monkeypatch.setattr(main.time, "monotonic", lambda: next(ticks))

    def replace_snapshot(_seconds: float) -> None:
        log_path.write_text(
            "[INFO event=2] second\n[INFO event=3] third\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(main.time, "sleep", replace_snapshot)

    main._follow_log("job-1", log_path, poll_interval=1.0)

    output = capsys.readouterr().out
    assert output.count("event=1") == 1
    assert output.count("event=2") == 1
    assert output.count("event=3") == 1


def test_parent_follow_combines_live_children_and_parent_with_independent_event_ids(
    tmp_path, monkeypatch, capsys
):
    root, pilot, replica = (tmp_path / name for name in ("parent", "pilot", "replica_0"))
    for directory in (root, pilot, replica):
        directory.mkdir()
    (pilot / "stdout.log").write_text("[event=1] pilot heating\n")
    job = Job(
        id="graph", tool_name="dummy", run_directory=root, status=JobStatus.RUNNING,
        metadata={"child_run_directories": {"pilot": str(pilot), "replica": str(replica)}},
    )
    monkeypatch.setattr(main, "get_job", lambda _: job)
    monkeypatch.setattr(main, "refresh_child_jobs_status", lambda *args, **kwargs: 0)
    monkeypatch.setattr("caddforge.core.job_registry.child_job_counts", lambda *args, **kwargs: {})
    monkeypatch.setattr(main, "_maybe_refresh_status_from_backend", lambda _, **kwargs: None)
    ticks = iter((0.0, 1.0, 2.0))
    monkeypatch.setattr(main.time, "monotonic", lambda: next(ticks))

    def advance(_seconds):
        (replica / "stdout.log").write_text("[event=1] replica production ETA=5s\n")
        (replica / "stderr.log").write_text("[event=1] replica warning\n")
        (root / "stdout.log").write_text("[event=1] parent reduction\n")
        job.status = JobStatus.COMPLETED

    monkeypatch.setattr(main.time, "sleep", advance)
    main._follow_log("graph", root / "stdout.log", poll_interval=1)
    output = capsys.readouterr().out
    for message in ("pilot heating", "replica production", "replica warning", "parent reduction"):
        assert output.count(message) == 1
    assert "replica_0/replica:stderr" in output


def test_graph_logs_can_be_printed_before_parent_log_exists(tmp_path, monkeypatch, capsys):
    child = tmp_path / "child"
    child.mkdir()
    (child / "stdout.log").write_text("child is running\n")
    job = Job(id="parent", tool_name="dummy", run_directory=tmp_path / "parent",
              metadata={"child_run_directories": {"child": str(child)}})
    monkeypatch.setattr(main, "get_job", lambda _: job)
    main.logs("parent", follow=False)
    assert "child is running" in capsys.readouterr().out


def test_graph_follow_keeps_other_streams_live_during_share_outage(tmp_path, monkeypatch, capsys):
    from caddforge.core.job_logs import LogCursor

    slow, fast = tmp_path / "slow", tmp_path / "fast"
    for directory in (slow, fast):
        directory.mkdir()
        (directory / "stdout.log").write_text(f"[event=1] {directory.name} progress\n")
    job = Job(id="parent", tool_name="dummy", run_directory=tmp_path / "parent",
              status=JobStatus.COMPLETED,
              metadata={"child_run_directories": {"slow": str(slow), "fast": str(fast)}})
    monkeypatch.setattr(main, "get_job", lambda _: job)
    monkeypatch.setattr(main, "refresh_child_jobs_status", lambda *args, **kwargs: 0)
    monkeypatch.setattr("caddforge.core.job_registry.child_job_counts", lambda *args, **kwargs: {})
    monkeypatch.setattr(main, "_maybe_refresh_status_from_backend", lambda _, **kwargs: None)
    ticks = iter((0.0, 2.0))
    monkeypatch.setattr(main.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(main.time, "sleep", lambda _, **kwargs: None)
    real_read = LogCursor.read
    failed = False

    def read(cursor, path, **kwargs):
        nonlocal failed
        if path == slow / "stdout.log" and not failed:
            failed = True
            raise OSError("temporary NFS loss")
        return real_read(cursor, path, **kwargs)

    monkeypatch.setattr(LogCursor, "read", read)
    main._follow_log("parent", tmp_path / "parent/stdout.log", poll_interval=1)
    captured = capsys.readouterr()
    assert captured.out.count("fast progress") == 1
    assert captured.out.count("slow progress") == 1
    assert "available again" in captured.err
