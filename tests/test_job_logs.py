"""Worker observability across synchronized snapshots and execution attempts."""

import io
import logging
import re
import time

from caddforge.core.job_logs import LogCursor, worker_logging
from caddforge.core.progress import StageProgress


def test_cursor_preserves_partial_utf8_and_resumed_event_sequences(tmp_path):
    path = tmp_path / "stdout.log"
    cursor = LogCursor()
    line = "[attempt=one event=1] heating α\n".encode()
    path.write_bytes(line[:-2])
    assert cursor.read(path) == []
    with path.open("ab") as handle:
        handle.write(line[-2:])
    assert cursor.read(path) == [line.decode()]
    path.write_text("[attempt=one event=1] heating α\n[attempt=two event=1] resumed\n")
    assert cursor.read(path) == ["[attempt=two event=1] resumed\n"]
    with path.open("a") as handle:
        handle.write("last message without newline")
    assert cursor.read(path) == []
    assert cursor.read(path, final=True) == ["last message without newline"]


def test_cursor_does_not_duplicate_unchanged_prefix_of_replaced_snapshot(tmp_path):
    source = tmp_path / "stdout.log"
    source.write_text("first\n")
    cursor = LogCursor()
    assert cursor.read(source) == ["first\n"]
    replacement = tmp_path / "snapshot"
    replacement.write_text("first\nsecond\n")
    replacement.replace(source)
    assert cursor.read(source) == ["second\n"]


def test_worker_logs_timestamp_events_and_heartbeat_then_restore_logger():
    stream = io.StringIO()
    logger = logging.getLogger("test.caddforge.worker")
    previous = logger.level, logger.propagate, list(logger.handlers)
    with worker_logging(logger.name, stream, heartbeat_seconds=0.01):
        logger.info("minimization starting")
        deadline = time.monotonic() + 1
        while "Still running" not in stream.getvalue() and time.monotonic() < deadline:
            time.sleep(0.005)
    result = stream.getvalue()
    assert re.search(r"\[\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z INFO attempt=\w+ job=unknown session=\w+ event=1 stage=\"\"\]", result)
    assert "Still running" in result
    assert (logger.level, logger.propagate, logger.handlers) == previous


def test_stage_eta_uses_only_work_done_since_resume(monkeypatch):
    import caddforge.core.progress as progress

    ticks = iter((0.0, 0.0, 2.0, 4.0))
    monkeypatch.setattr(progress.time, "monotonic", lambda: next(ticks))
    snapshots = []
    stage = StageProgress("production", 100, initial=50, logger=logging.getLogger(__name__),
                          on_update=snapshots.append)
    stage.update(75, force=True)
    assert snapshots[-1]["eta_seconds"] == 2
    assert snapshots[-1]["percent"] == 75
    stage.update(100)
    assert snapshots[-1]["eta_seconds"] == 0
    assert snapshots[-1]["status"] == "completed"


def test_bounded_stage_can_finish_early_without_claiming_all_work_was_done():
    snapshots = []
    stage = StageProgress("pilot maximum", 100, logger=logging.getLogger(__name__),
                          on_update=snapshots.append)
    stage.update(50, force=True, status="completed", stop_reason="volume_screen_passed")
    assert snapshots[-1]["current"] == 50
    assert snapshots[-1]["percent"] == 50
    assert snapshots[-1]["status"] == "completed"
    assert snapshots[-1]["eta_seconds"] == 0
