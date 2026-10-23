"""Backend-neutral job actions shared by interactive and programmatic clients."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from caddforge.config import BaseConfig

from .execution import build_backend, load_result_for_job
from .execution_state import TERMINAL, read_state, set_phase, submission_lock
from .job import Job, JobStatus
from .job_registry import record_job


def cancel_workflow_job(job: Job, config: BaseConfig) -> None:
    """Cancel a durable job or execution graph without inventing result artifacts."""
    if job.metadata.get("job_kind") == "pipeline":
        from .filesystem import atomic_write_json
        from .task_graph import cancel_task_graph
        with submission_lock(Path(job.run_directory), lock_name=".pipeline.lock"):
            atomic_write_json(Path(job.run_directory) / "pipeline-cancelled.json", {"job_id": job.id})
            cancel_task_graph(job, config)
        return
    if job.metadata.get("job_kind") == "execution_graph" or job.metadata.get("child_job_ids"):
        if job.run_directory is None:
            raise ValueError("Cannot cancel tasks without a recorded parent run directory")
        from .task_graph import cancel_task_graph

        cancel_task_graph(job, config)
        return
    if job.status in TERMINAL:
        raise ValueError("Only pending or running jobs can be cancelled")
    if job.run_directory is None:
        raise ValueError("Cannot cancel a job without a recorded run directory")
    with submission_lock(Path(job.run_directory)):
        result = load_result_for_job(job)
        if result is not None and result.status in TERMINAL:
            raise ValueError("The job has already finished; refresh its status")
        backend = build_backend(job.backend, config)
        backend.cancel_job(job)
        committed = load_result_for_job(job)
        if committed is not None and committed.status in TERMINAL:
            raise ValueError("The job finished during cancellation; refresh its status")
        if read_state(job):
            set_phase(job, "cancelled", status=JobStatus.CANCELLED.value)
        job.status = JobStatus.CANCELLED
        job.finished_at = datetime.now(timezone.utc)
        job.save_metadata(Path(job.run_directory) / "metadata.json")
        record_job(job, registry_path=config.registry_path)
