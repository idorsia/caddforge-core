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
    monkeypatch.setattr(main, "_maybe_refresh_status_from_backend", lambda _job: None)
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
