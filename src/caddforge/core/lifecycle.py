"""One worker lifecycle for local execution, detached workers and task graphs."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import logging
from pathlib import Path
import socket
import traceback
from typing import Callable

from .execution_state import (
    begin_attempt,
    read_state,
    restore_handle,
    set_phase,
    ExecutionCancelledError,
    ExecutionUncertainError,
)
from .filesystem import atomic_write_json
from .job import Job, JobStatus
from .job_registry import record_job
from .result import Result
from .results_export import export_results, should_auto_export_results
from .runtime_context import RuntimeContext, invoke_workflow_callable

logger = logging.getLogger(__name__)


class JobExecutionError(RuntimeError):
    """A persisted scientific failure that must produce a nonzero worker exit."""

    def __init__(self, result: Result) -> None:
        self.result = result
        super().__init__(f"Job {result.job_id} finished with {result.status.value}")


def persist_result(job: Job, result: Result, *, registry_path: Path | None = None) -> Result:
    """Atomically publish canonical/compatibility records, then commit the attempt."""
    root = Path(job.run_directory)
    state = read_state(job)
    if state.get("phase") == "cancelled":
        result.status = JobStatus.CANCELLED
    if job.metadata.get("attempt_id"):
        result.extra["execution_attempt"] = job.metadata["attempt_id"]
        set_phase(job, "publishing")
    result.paths.setdefault("result_record", root / "results" / "result_record.json")
    result.save(root / "results" / "result_record.json")
    result.save(root / "results" / "results.json")
    job.status, job.finished_at = result.status, datetime.now(timezone.utc)
    restore_handle(job)
    job.save_metadata(root / "metadata.json")
    record_job(job, registry_path=registry_path)
    if should_auto_export_results(job):
        export_results(job)
    if job.metadata.get("attempt_id"):
        set_phase(job, "terminal", status=result.status.value)
    return result


def execute_job(
    job: Job,
    run: Callable[..., Result],
    context: RuntimeContext,
    *,
    registry_path: Path | None = None,
) -> Result:
    """Execute science once, preserve its result, and finish all persistence before cleanup."""
    context = replace(context, managed_execution=True)
    if not read_state(job):
        begin_attempt(job)
    restore_handle(job)
    job.started_at = datetime.now(timezone.utc)
    job.finished_at, job.status = None, JobStatus.RUNNING
    if context.allocated_runtime:
        context.retain_scratch("Framework execution is not fully persisted")
        # Tools can override this by retaining scratch for unresolved artifacts.
        context.request_scratch_cleanup()
    result: Result | None = None
    science_error: Exception | None = None
    try:
        set_phase(job, "running")
        job.save_metadata(Path(job.run_directory) / "metadata.json")
        record_job(job, registry_path=registry_path)
        try:
            result = invoke_workflow_callable(run, job, context)
            if result.job_id != job.id or result.tool_name != job.tool_name:
                raise ValueError("Worker returned a result belonging to a different job/tool")
        except Exception as error:
            science_error = error
            result = Result(
                job.id,
                job.tool_name,
                JobStatus.FAILED,
                extra={
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                },
            )
        saved = persist_result(job, result, registry_path=registry_path)
        context.finish_persistence()
    except Exception as error:
        # Never let a partially written COMPLETED result authorize reuse.
        job.status = JobStatus.FAILED
        if result is None:
            result = Result(job.id, job.tool_name, JobStatus.FAILED)
        cancelled = False
        try:
            cancelled = read_state(job).get("phase") == "cancelled"
        except OSError:
            # Recovery must not depend on the share that just failed.
            logger.warning("Execution state unavailable during recovery for %s", job.id)
        result.status = JobStatus.CANCELLED if cancelled else JobStatus.FAILED
        result.extra["persistence_error"] = f"{type(error).__name__}: {error}"
        if context.allocated_runtime:
            context.retain_scratch("Framework result/metadata publication failed")
            atomic_write_json(
                context.scratch_dir / f"recovery-{job.id}.json",
                {
                    "hostname": socket.gethostname(),
                    "run_directory": str(context.run_dir),
                    "result": result.to_dict(),
                    "traceback": traceback.format_exc(),
                },
            )
        try:
            set_phase(job, "persistence_failed", status=JobStatus.FAILED.value, error=str(error))
        except (OSError, ExecutionCancelledError, ExecutionUncertainError):
            logger.error("Unable to persist execution failure for %s", job.id, exc_info=True)
        raise
    if science_error is not None:
        raise science_error
    return saved
