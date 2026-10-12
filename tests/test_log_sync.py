"""Property-based tests for the resilient :class:`LogSync` helper.

These tests cover design Property 15 (log-sync failures never change job status,
and the final state is synced), validating Requirements 8.4 and 8.6.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
from itertools import count
from pathlib import Path
from unittest import mock

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from caddforge.core.log_sync import LogSync

# The helper logs a warning (with traceback) for every tolerated copy failure.
# That resilience is exactly what we exercise here, so silence the noise.
import logging

logging.getLogger("caddforge.core.log_sync").setLevel(logging.CRITICAL)

# Capture the genuine implementation before any per-example monkeypatching so
# our fake copy function can delegate to it when it is not scheduled to fail.
_REAL_COPYFILE = shutil.copyfile


# Terminal-ish status values a stage might set; LogSync must never touch these.
_STATUS_VALUES = ["PENDING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"]


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(
    final_contents=st.lists(
        st.text(
            alphabet=st.characters(blacklist_categories=("Cs",)),
            max_size=64,
        ),
        min_size=1,
        max_size=3,
    ),
    fail_pattern=st.lists(st.booleans(), min_size=1, max_size=16),
    observed_status=st.sampled_from(_STATUS_VALUES),
)
def test_log_sync_resilient_and_final_sync(
    final_contents: list[str],
    fail_pattern: list[bool],
    observed_status: str,
) -> None:
    """LogSync tolerates failing copies, leaves status alone, and finally syncs.

    A Hypothesis-drawn sequence of copy operations is forced to raise for some
    of the periodic (in-loop) copies. We assert that:

    * the ``LogSync`` context never propagates an exception (Requirement 8.4),
    * an observed job-status flag it has no reference to is never mutated
      (Requirement 8.4), and
    * after the helper stops, each destination's content equals the final
      content of its paired source, because a final copy is always performed
      (Requirement 8.6).

    **Validates: Requirements 8.4, 8.6**
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        scratch = root / "scratch"
        job_dir = root / "job"
        scratch.mkdir()
        job_dir.mkdir()

        sources = [scratch / f"log_{i}.txt" for i in range(len(final_contents))]
        destinations = [job_dir / f"log_{i}.txt" for i in range(len(final_contents))]

        # Seed the sources with initial (pre-final) content so periodic copies
        # have something to read before the stage writes its final content.
        for src in sources:
            src.write_text("initial")

        helper = LogSync(
            sources=sources,
            destinations=destinations,
            interval_seconds=0,  # tight loop so periodic copies actually run
        )

        call_counter = count()

        def fake_copyfile(src: str, dst: str) -> object:
            """Fail scheduled periodic copies; always let the final copy pass.

            The final copy is performed in ``__exit__`` after the stop event is
            set, so keying failures on ``not stop_event.is_set()`` guarantees
            the final sync succeeds while periodic copies may still fail.
            """
            idx = next(call_counter)
            if not helper._stop_event.is_set() and fail_pattern[idx % len(fail_pattern)]:
                raise OSError(f"forced copy failure #{idx}")
            return _REAL_COPYFILE(src, dst)

        # The observed status flag lives entirely outside LogSync; it should be
        # untouched by any log-sync activity.
        status = {"value": observed_status}

        raised: BaseException | None = None
        with mock.patch(
            "caddforge.core.log_sync.shutil.copyfile",
            side_effect=fake_copyfile,
        ):
            try:
                with helper:
                    # Simulate the running stage: set status and produce final
                    # content, then let a few periodic copy passes attempt.
                    status["value"] = observed_status
                    for src, content in zip(sources, final_contents):
                        src.write_text(content)
                    time.sleep(0.01)
            except BaseException as exc:  # noqa: BLE001 - the test asserts none escapes
                raised = exc

        # Requirement 8.4: no exception ever propagates out of the helper.
        assert raised is None

        # Requirement 8.4: the observed status flag is never changed by LogSync.
        assert status["value"] == observed_status

        # Requirement 8.6: after stop, destinations reflect final source
        # content. Compare raw bytes to avoid universal-newline translation
        # artifacts from reading text back.
        for src, dst in zip(sources, destinations):
            assert dst.exists()
            assert dst.read_bytes() == src.read_bytes()


def test_periodic_copy_happens_while_running_under_scratch() -> None:
    """At least one interval copy occurs during the run, before the final copy.

    While a stage runs under a scratch directory (source != destination),
    ``LogSync`` copies the current log content once per interval. This test uses
    a tight interval and an injected copy function to make the timing
    deterministic and fast, then asserts that at least one periodic (in-loop)
    copy is observed *while still inside* the ``with`` block, i.e. before the
    single final copy performed on exit.

    **Validates: Requirements 8.1**
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        scratch = root / "scratch"
        job_dir = root / "job"
        scratch.mkdir()
        job_dir.mkdir()

        src = scratch / "stdout.log"
        dst = job_dir / "stdout.log"
        src.write_text("progress")

        helper = LogSync(sources=[src], destinations=[dst], interval_seconds=0)

        periodic_started = threading.Event()
        lock = threading.Lock()
        periodic_calls = {"count": 0}

        def fake_copyfile(source: str, destination: str) -> object:
            # Copies performed before the stop event is set are periodic
            # (in-loop) copies; the final copy runs in __exit__ after stop.
            if not helper._stop_event.is_set():
                with lock:
                    periodic_calls["count"] += 1
                periodic_started.set()
            return _REAL_COPYFILE(source, destination)

        with mock.patch(
            "caddforge.core.log_sync.shutil.copyfile",
            side_effect=fake_copyfile,
        ):
            with helper:
                # Wait for the periodic loop to perform at least one copy while
                # the "stage" is still running.
                assert periodic_started.wait(timeout=5.0), (
                    "expected at least one periodic copy while running under scratch"
                )
                with lock:
                    periodic_count_in_block = periodic_calls["count"]

        # Requirement 8.1: a periodic copy happened during the with block,
        # before the final copy on exit.
        assert periodic_count_in_block >= 1
        # The destination reflects the synced content.
        assert dst.read_bytes() == src.read_bytes()


def test_failed_copy_is_retried_on_next_interval() -> None:
    """A copy that fails at interval N is retried at interval N+1.

    The first periodic copy is forced to raise; the helper must swallow the
    error and attempt the next copy at the following interval rather than
    stopping. Using a tight interval and an injected copy function keeps the
    test deterministic and fast.

    **Validates: Requirements 8.5**
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        scratch = root / "scratch"
        job_dir = root / "job"
        scratch.mkdir()
        job_dir.mkdir()

        src = scratch / "stderr.log"
        dst = job_dir / "stderr.log"
        src.write_text("final content")

        helper = LogSync(sources=[src], destinations=[dst], interval_seconds=0)

        first_attempt = threading.Event()
        second_attempt = threading.Event()
        lock = threading.Lock()
        periodic_attempts = {"count": 0}

        def fake_copyfile(source: str, destination: str) -> object:
            # Only track/fail periodic (in-loop) copies; let the final copy on
            # exit succeed so the destination reflects the final state.
            if not helper._stop_event.is_set():
                with lock:
                    periodic_attempts["count"] += 1
                    n = periodic_attempts["count"]
                if n == 1:
                    first_attempt.set()
                    raise OSError("forced failure at interval N")
                second_attempt.set()
            return _REAL_COPYFILE(source, destination)

        with mock.patch(
            "caddforge.core.log_sync.shutil.copyfile",
            side_effect=fake_copyfile,
        ):
            with helper:
                assert first_attempt.wait(timeout=5.0), (
                    "expected a first periodic copy attempt to run and fail"
                )
                # Requirement 8.5: after the failure at interval N, the helper
                # retries at interval N+1.
                assert second_attempt.wait(timeout=5.0), (
                    "expected a retry copy on the next interval after a failure"
                )

        with lock:
            assert periodic_attempts["count"] >= 2
        # The retry (and final copy) leave the destination with the source
        # content, showing the run recovered from the failed interval.
        assert dst.read_bytes() == src.read_bytes()


def test_atomic_copy_preserves_previous_snapshot_and_reports_pending(
    tmp_path: Path,
) -> None:
    """A failed atomic publication never exposes a partial replacement."""
    source = tmp_path / "scratch" / "progress.json"
    destination = tmp_path / "job" / "progress.json"
    source.parent.mkdir()
    destination.parent.mkdir()
    source.write_text('{"state": "new"}', encoding="utf-8")
    destination.write_text('{"state": "old"}', encoding="utf-8")
    helper = LogSync(
        sources=[source],
        destinations=[destination],
        interval_seconds=30,
        atomic=True,
    )

    with mock.patch(
        "caddforge.core.log_sync.os.replace",
        side_effect=OSError("temporary share outage"),
    ):
        helper._copy_all()

    assert destination.read_text(encoding="utf-8") == '{"state": "old"}'
    assert helper.report.copied == ()
    assert helper.report.pending == (destination,)
    assert not helper.report.complete
    assert not list(destination.parent.glob(".*.caddforge-log-sync-*.tmp"))

    helper._copy_all()

    assert destination.read_text(encoding="utf-8") == '{"state": "new"}'
    assert helper.report.copied == (destination,)
    assert helper.report.pending == ()
    assert helper.report.complete
