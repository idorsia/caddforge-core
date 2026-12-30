"""One worker lifecycle for local execution, detached workers and task graphs."""

from __future__ import annotations

import logging
import socket
import traceback
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from .execution_state import (
    ExecutionCancelledError,
    ExecutionUncertainError,
    begin_attempt,
    read_state,
    restore_handle,
    set_phase,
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


class JobPreparationError(RuntimeError):
    """Preparation failed before any backend submission was attempted."""

    def __init__(self, job: Job, error: Exception) -> None:
        self.job = job
        super().__init__(
            f"Job {job.id} preparation failed before submission: {type(error).__name__}: {error}"
        )


def persist_preparation_failure(
    job: Job, error: Exception, *, registry_path: Path | None = None
) -> None:
    """Retain diagnostics and a terminal record without implying that a worker ran."""
    message = f"{type(error).__name__}: {error}"
    job.status, job.finished_at = JobStatus.FAILED, datetime.now(timezone.utc)
    job.metadata.update(
        preparation_error=message,
        execution_error=message,
        backend_submission_attempted=False,
    )
    try:
        from .job_logs import worker_logging

        logger_name = f"{__name__}.preparation.{job.id}"
        with (
            (Path(job.run_directory) / "worker.log").open("a", encoding="utf-8") as stream,
            worker_logging(logger_name, stream, job_id=job.id, stage_name=lambda: "preparation"),
        ):
            logging.getLogger(logger_name).error(
                "Preparation failed before backend submission: %s",
                message,
                exc_info=(type(error), error, error.__traceback__),
            )
    except OSError:
        logger.warning("Unable to persist preparation log for %s", job.id, exc_info=True)
    try:
        persist_result(
            job,
            Result(
                job.id,
                job.tool_name,
                JobStatus.FAILED,
                metrics={"error": message},
                extra={
                    "failure_phase": "preparation",
                    "backend_submission_attempted": False,
                    "error": message,
                    "traceback": "".join(
                        traceback.format_exception(type(error), error, error.__traceback__)
                    ),
                },
            ),
            registry_path=registry_path,
        )
    except Exception:
        # A failing job directory must not prevent an independent registry from
        # recording the failure. Keep the original preparation exception primary.
        logger.warning("Unable to publish preparation failure for %s", job.id, exc_info=True)
        try:
            job.save_metadata(Path(job.run_directory) / "metadata.json")
        except Exception:
            logger.warning(
                "Unable to save preparation failure metadata for %s", job.id, exc_info=True
            )
        try:
            record_job(job, registry_path=registry_path)
        except Exception:
            logger.exception("Unable to record preparation failure for %s", job.id)


def persist_result(job: Job, result: Result, *, registry_path: Path | None = None) -> Result:
    """Atomically publish canonical/compatibility records, then commit the attempt."""
    root = Path(job.run_directory)
    state = read_state(job)
    if state.get("phase") == "cancelled":
        result.status = JobStatus.CANCELLED
    if job.metadata.get("attempt_id"):
        result.extra["execution_attempt"] = job.metadata["attempt_id"]
        set_phase(job, "publishing")
    if job.metadata.get("host_outputs"):
        from .filesystem import file_sha256

        if job.metadata.get("host_projection"):
            from caddforge.plugins import get_tool

            plugin = get_tool(job.metadata["section"], job.tool_name).plugin
            plugin.publish_host_results(job, result)
        keys = set(job.metadata["host_outputs"]) | set(result.extra.get("host_members", {}))
        result.extra["host_sha256"] = {
            key: file_sha256(path)
            for key in keys
            if key in result.paths
            and (path := (root / result.paths[key]).resolve()).is_file()
            and root.resolve() in path.parents
        }
    if result.status == JobStatus.COMPLETED and "verify_output_collections" in job.metadata:
        from .artifacts import output_checksums

        result.extra["committed_outputs"] = output_checksums(
            result.paths, job.metadata["verify_output_collections"]
        )
    result.paths.setdefault("result_record", root / "results" / "result_record.json")
    result.save(root / "results" / "result_record.json")
    result.save(root / "results" / "results.json")
    job.status, job.finished_at = result.status, datetime.now(timezone.utc)
    restore_handle(job)
    job.save_metadata(root / "metadata.json")
    record_job(job, registry_path=registry_path)
    if job.metadata.get("attempt_id"):
        set_phase(job, "terminal", status=result.status.value)
    # Optional exports must never hide a committed result or rerun science.
    try:
        if should_auto_export_results(job):
            export_results(job)
    except Exception:
        logger.warning("Optional export needs recovery for %s", job.id, exc_info=True)
    return result


def _record_optional_export_recovery(job: Job, context: RuntimeContext) -> None:
    """Keep worker-local diagnostic evidence without retaining scientific scratch."""
    if not context.allocated_runtime:
        return
    try:
        if not should_auto_export_results(job):
            return
        from .results_export import export_status

        try:
            report = export_status(job).to_dict()
        except OSError as error:
            report = {"state": "pending", "error": str(error)}
        if report["state"] != "complete":
            atomic_write_json(
                context.scratch_dir / f"export-recovery-{job.id}.json",
                {
                    "job_id": job.id,
                    "run_directory": str(context.run_dir),
                    "export": report,
                    "metadata": job.metadata,
                },
            )
    except Exception:
        logger.warning("Unable to save optional export recovery for %s", job.id, exc_info=True)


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
        from .reporting import job_reporting

        with job_reporting(job, context) as reporter:
            try:
                result = invoke_workflow_callable(run, job, context)
                if result.job_id != job.id or result.tool_name != job.tool_name:
                    raise ValueError("Worker returned a result belonging to a different job/tool")
            except Exception as error:  # noqa: BLE001 - persist arbitrary scientific failures at the worker boundary.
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
            if result.status == JobStatus.COMPLETED:
                reporter.stage("publication", summary="Publishing execution evidence")
            reporter.finish(result.status.value.lower())
        saved = persist_result(job, result, registry_path=registry_path)
        _record_optional_export_recovery(job, context)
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
            logger.exception("Unable to persist execution failure for %s", job.id)
        raise
    if science_error is not None:
        raise science_error
    return saved
