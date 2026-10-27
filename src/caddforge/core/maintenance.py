"""Bounded controller maintenance for recoverable, optional result publication."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from .artifact_retirement import read_retirement, retire_artifacts, retirement_roots
from .execution_state import read_state, submission_lock
from .job import Job, JobStatus
from .job_provenance import restore_recorded_source_job_ids
from .job_registry import due_maintenance, get_job, query_jobs, schedule_maintenance
from .results_export import (
    export_results,
    export_status,
    request_export,
    should_auto_export_results,
)

logger = logging.getLogger(__name__)
TERMINAL = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}


class MaintenanceController:
    """One bounded discovery cursor and one worker per registry/workspace.

    Indexes are disposable; job-side intents remain authoritative. Repeating
    discovery adopts old partial exports and intents written by Slurm workers.
    No directory-wide search for unrelated jobs is performed.
    """

    def __init__(self, registry_path: Path) -> None:
        self.registry_path = registry_path
        self.offset = 0

    def enqueue(self, job: Job, *, fallback: Path | None = None) -> None:
        if job.status not in TERMINAL:
            raise ValueError("Export requires a terminal workflow")
        if job.metadata.get("parent_job_id"):
            raise ValueError("Export the parent workflow to preserve family ownership")
        request_export(job, submission_cwd_fallback=fallback)
        schedule_maintenance(job.id, next_retry_at=0, registry_path=self.registry_path)

    def _adopt(self, job: Job) -> None:
        root = Path(job.run_directory)
        if (root / "maintenance_cancelled.json").exists():
            return
        try:
            restore_recorded_source_job_ids(job, registry_path=self.registry_path)
        except (OSError, ValueError, TypeError, RuntimeError):
            logger.debug("Source provenance repair deferred for %s", job.id, exc_info=True)
        report = export_status(job)
        retirement = any(
            read_retirement(p).get("state") != "complete" for p in retirement_roots(root)
        )
        if report.state == "not_requested" and should_auto_export_results(job):
            request_export(job)
            report = export_status(job)
        if retirement or report.state in {"pending", "running", "retrying"}:
            schedule_maintenance(
                job.id,
                next_retry_at=report.next_retry_at or 0,
                registry_path=self.registry_path,
            )

    def tick(self, *, page_size: int = 25, work_limit: int = 5) -> None:
        """Adopt a registry page, then process a bounded page of due intents."""
        # Across multiple GUI processes this lock elects exactly one worker.
        with submission_lock(self.registry_path.parent, lock_name=".workspace-maintenance.lock"):
            jobs, total = query_jobs(
                registry_path=self.registry_path,
                statuses=[s.value for s in TERMINAL],
                limit=page_size,
                offset=self.offset,
            )
            self.offset = self.offset + len(jobs) if self.offset + len(jobs) < total else 0
            for job in jobs:
                try:
                    if job.run_directory:
                        self._adopt(job)
                except (OSError, ValueError, RuntimeError):
                    logger.warning("Maintenance discovery deferred for %s", job.id, exc_info=True)
            for identifier in due_maintenance(
                registry_path=self.registry_path,
                now=time.time(),
                limit=work_limit,
            ):
                job = get_job(identifier, registry_path=self.registry_path)
                if job is None or not job.run_directory or job.status not in TERMINAL:
                    continue
                try:
                    root = Path(job.run_directory)
                    # Claim the tree while retiring. Export acquires the same lock
                    # itself; never hold it across nested acquisition.
                    with submission_lock(root, lock_name=".maintenance.lock"):
                        state = read_state(job)
                        if (root / "maintenance_cancelled.json").exists():
                            continue
                        if state and state.get("phase") not in {"terminal", "cancelled"}:
                            continue
                        pending = False
                        for path in retirement_roots(root):
                            pending |= retire_artifacts(path).get("state") != "complete"
                    report = export_status(job)
                    if report.state in {"pending", "running", "retrying"}:
                        export_results(job, attempts=1)
                        report = export_status(job)
                    retry = pending or report.state in {"pending", "running", "retrying"}
                    schedule_maintenance(
                        identifier,
                        next_retry_at=report.next_retry_at or time.time() + 30,
                        state="pending" if retry else "done",
                        registry_path=self.registry_path,
                    )
                except (OSError, ValueError, RuntimeError):
                    schedule_maintenance(
                        identifier, next_retry_at=time.time() + 30, registry_path=self.registry_path
                    )
                    logger.warning("Maintenance deferred for %s", identifier, exc_info=True)
