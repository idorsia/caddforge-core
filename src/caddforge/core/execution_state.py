"""Durable execution attempts and handles, independent of scientific workflows."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import socket
from typing import Any, Iterator
from uuid import uuid4

from .filesystem import atomic_write_json, copy_verified
from .job import Job, JobStatus

TERMINAL = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}


class ExecutionCancelledError(RuntimeError):
    """A worker attempted to advance an execution after cancellation."""


class ExecutionUncertainError(RuntimeError):
    """An attempt may still exist; automatic resubmission would risk duplication."""


@contextmanager
def submission_lock(
    directory: Path, *, lock_name: str = ".execution.lock", observe_only: bool = False
) -> Iterator[None]:
    """Serialize submission/resume/cancellation without blocking a second client."""
    if not observe_only:
        directory.mkdir(parents=True, exist_ok=True)
    with (directory / lock_name).open("rb" if observe_only else "a") as handle:
        try:
            mode = fcntl.LOCK_SH if observe_only else fcntl.LOCK_EX
            fcntl.flock(handle.fileno(), mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ExecutionUncertainError(f"Submission already in progress: {directory}") from error
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_state(job: Job) -> dict[str, Any]:
    """Read the authoritative attempt record; malformed records fail closed."""
    if job.run_directory is None:
        return {}
    path = Path(job.run_directory) / "execution_attempt.json"
    return json.loads(path.read_text()) if path.exists() else {}


def begin_attempt(job: Job) -> None:
    """Pause maintenance before allowing a new scientific execution to mutate files."""
    with submission_lock(Path(job.run_directory), lock_name=".maintenance.lock"):
        _begin_attempt(job)


def _begin_attempt(job: Job) -> None:
    """Archive earlier terminal evidence before preparing a new execution attempt.

    Callers must establish that an earlier execution is no longer active and
    hold the submission lock for graph submissions. A prepared attempt may be
    passed from the graph planner to its backend without creating another ID.
    """
    state = read_state(job)
    if state.get("phase") == "prepared" and state.get("attempt_id") == job.metadata.get(
        "attempt_id"
    ):
        return
    root = Path(job.run_directory)
    old_files = [root / "execution_attempt.json", root / "execution_handle.json"]
    old_files += [root / "results" / name for name in ("result_record.json", "results.json", "progress.json")]
    if any(path.exists() for path in old_files):
        old_files += [
            root / name
            for name in (
                "metadata.json",
                "config.json",
                "stdout.log",
                "stderr.log",
                "worker.log",
                "log_sources.json",
                "slurm_payload.pkl",
                "slurm_job.sh",
                "slurm_array.sh",
                "array-submission.json",
                "local_payload.pkl",
            )
        ]
        archive = root / "results" / "attempts" / str(state.get("attempt_id") or uuid4().hex)
        archive.mkdir(parents=True, exist_ok=True)
        present = [path for path in old_files if path.exists()]
        for path in present:
            copy_verified(path, archive / path.name)
        # Keep declared engine output with the attempt, preserving relative paths.
        declared = list(job.metadata.get("log_sources", []))
        try:
            sidecar = root / "log_sources.json"
            if sidecar.stat().st_size < 256 * 1024:
                declared.extend(json.loads(sidecar.read_text()).get("sources", []))
        except (OSError, ValueError):
            pass
        copied_logs = set()
        for entry in declared:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                continue
            path = (root / entry["path"]).resolve()
            if root.resolve() not in path.parents or path in copied_logs or path in present or not path.is_file():
                continue
            copy_verified(path, archive / "logs" / path.relative_to(root.resolve()))
            copied_logs.add(path)
        for path in copied_logs:
            path.unlink(missing_ok=True)
        # Preserve the old authority and restart configuration until the new
        # attempt is committed. Interrupted archival can be retried safely.
        for path in present:
            if path.name not in {"execution_attempt.json", "metadata.json", "config.json"}:
                path.unlink(missing_ok=True)
    for key in ("slurm_job_id", "slurm_array_job_id", "slurm_array_task_id", "local_pid", "execution_host", "local_start_ticks"):
        job.metadata.pop(key, None)
    job.metadata["attempt_id"] = uuid4().hex
    job.status, job.started_at, job.finished_at = JobStatus.PENDING, None, None
    _publish_state(job, "prepared", {}, {})


def set_phase(job: Job, phase: str, **details: Any) -> None:
    """Atomically advance one attempt, rejecting writes from superseded workers."""
    previous = read_state(job)
    attempt = job.metadata.get("attempt_id")
    if previous.get("phase") == "cancelled" and phase != "cancelled":
        raise ExecutionCancelledError(f"Execution was cancelled: {job.id}")
    if previous.get("attempt_id") and previous["attempt_id"] != attempt:
        raise ExecutionUncertainError(f"Execution attempt was superseded: {job.id}")
    _publish_state(job, phase, previous, details)


def _publish_state(job: Job, phase: str, previous: dict[str, Any], details: dict[str, Any]) -> None:
    """Use one atomic record format for advancing and replacing attempts."""
    atomic_write_json(
        Path(job.run_directory) / "execution_attempt.json",
        {
            **previous,
            "attempt_id": job.metadata.get("attempt_id"),
            "job_id": job.id,
            "phase": phase,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            **details,
        },
    )


def process_start_ticks(pid: int) -> str | None:
    """Return Linux process identity when available, protecting against PID reuse."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, IndexError):
        return None


def save_handle(job: Job, **handle: Any) -> None:
    """Persist handles separately so worker metadata writes cannot erase them."""
    state = read_state(job)
    if state.get("attempt_id") not in {None, job.metadata.get("attempt_id")}:
        raise ExecutionUncertainError(f"Execution attempt was superseded: {job.id}")
    job.metadata.update(handle)
    atomic_write_json(
        Path(job.run_directory) / "execution_handle.json",
        {
            "job_id": job.id,
            "attempt_id": job.metadata.get("attempt_id"),
            **handle,
        },
    )


def restore_handle(job: Job) -> None:
    """Merge the handle for the current attempt into an in-memory job."""
    if job.run_directory is None:
        return
    state = read_state(job)
    if state.get("attempt_id"):
        if job.metadata.get("attempt_id") not in {None, state["attempt_id"]}:
            raise ExecutionUncertainError(f"Execution attempt was superseded: {job.id}")
        job.metadata["attempt_id"] = state["attempt_id"]
    path = Path(job.run_directory) / "execution_handle.json"
    if path.exists():
        handle = json.loads(path.read_text())
        if handle.get("job_id") != job.id or handle.get("attempt_id") != job.metadata.get(
            "attempt_id"
        ):
            raise ExecutionUncertainError(f"Execution handle does not match attempt: {job.id}")
        job.metadata.update({key: value for key, value in handle.items() if key != "job_id"})


def local_process_alive(job: Job) -> bool | None:
    """Reconcile a persisted process identity; another host is not assumed dead."""
    restore_handle(job)
    pid = job.metadata.get("local_pid")
    if not pid:
        return False
    if job.metadata.get("execution_host", socket.gethostname()) != socket.gethostname():
        return None
    try:
        os.kill(int(pid), 0)
        saved = job.metadata.get("local_start_ticks")
        if saved and process_start_ticks(int(pid)) != saved:
            return False
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
            return False
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return None


def reconcile_submission(
    job: Job,
    *,
    handle: dict[str, Any] | None = None,
    confirmed_absent: bool = False,
) -> None:
    """Record an operator-verified handle or confirmed absence after lost acknowledgement.

    Absence must be established outside this helper. A failed/unavailable
    scheduler query is never evidence of absence. This operation preserves
    scientific files and allows the normal graph resume policy to run again.
    """
    if (handle is None) == (not confirmed_absent):
        raise ValueError("Provide exactly one verified handle or confirmed_absent=True")
    with submission_lock(Path(job.run_directory)):
        state = read_state(job)
        if state.get("phase") not in {"submitting", "uncertain", "prepared"}:
            raise ValueError("Only an unacknowledged submission can be reconciled")
        job.metadata["attempt_id"] = state["attempt_id"]
        if handle is not None:
            allowed = {"slurm_job_id", "local_pid", "execution_host", "local_start_ticks"}
            if set(handle) - allowed or not (handle.get("slurm_job_id") or handle.get("local_pid")):
                raise ValueError("Expected a native execution handle")
            save_handle(job, **handle)
            set_phase(job, "submitted")
        else:
            (Path(job.run_directory) / "execution_handle.json").unlink(missing_ok=True)
            for key in ("slurm_job_id", "local_pid", "execution_host", "local_start_ticks"):
                job.metadata.pop(key, None)
            set_phase(job, "rejected", status=JobStatus.FAILED.value, confirmed_absent=True)
