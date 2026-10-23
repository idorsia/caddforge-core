"""Explicit, tool-neutral removal of terminal jobs and optionally their owned files."""

from __future__ import annotations

import copy
import json
import logging
import shutil
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from caddforge.config import BaseConfig

from .execution import build_backend, reconcile_terminal_execution
from .execution_state import TERMINAL, read_state, submission_lock
from .filesystem import atomic_write_json
from .job import Job, JobStatus
from .job_registry import (
    DEFAULT_REGISTRY_PATH,
    delete_job_tree_records,
    get_job,
    get_job_tree,
    registered_run_directories,
)


@dataclass
class JobDeletionPlan:
    """A preview; execution always validates the family again."""

    job_id: str
    jobs: list[Job]
    directories: list[Path]
    file_deletion_error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "job_id": self.job_id,
            "job_count": len(self.jobs),
            "child_count": len(self.jobs) - 1,
            "run_directories": [str(path) for path in self.directories],
            "can_delete_files": self.file_deletion_error is None,
            "file_deletion_error": self.file_deletion_error,
        }


def _read_metadata(job: Job) -> dict[str, object] | None:
    if job.run_directory is None:
        return None
    path = Path(job.run_directory) / "metadata.json"
    if not path.exists():
        return None
    if path.is_symlink() or path.stat().st_size > 1024 * 1024:
        raise ValueError(f"Cannot verify job directory metadata: {path}")
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get("job_id") != job.id:
        raise ValueError(f"Job directory identity does not match {job.id}")
    return data


def _check_stopped(job: Job) -> None:
    if job.status not in TERMINAL:
        raise ValueError(
            f"Job {job.id} is {job.status.value.lower()}; cancel it and wait before deletion"
        )
    data = _read_metadata(job)
    if data is not None and data.get("status") not in {s.value for s in TERMINAL}:
        raise ValueError(f"Job {job.id} still has active execution evidence; refresh its status")
    state = read_state(job)
    # Accepted Slurm jobs can retain a submission phase if cancelled before
    # their worker starts. Verify their current handle before rejecting it.
    uncertain = bool(job.metadata.get("execution_uncertain")) or state.get("phase") in {
        "submitting",
        "uncertain",
    }
    stopped = None
    # Cancellation can be acknowledged before the worker/process group actually exits.
    if (job.status == JobStatus.CANCELLED or uncertain) and job.backend in {"local", "slurm"}:
        observed_job = copy.deepcopy(job)
        backend = build_backend(job.backend, BaseConfig())
        stopped = reconcile_terminal_execution(observed_job, backend)
        if stopped is False:
            raise ValueError(
                f"Execution of cancelled or uncertain job {job.id} has not been verified stopped"
            )
        if stopped is True:
            uncertain = False
    if uncertain:
        raise ValueError(
            f"Execution of {job.id} is uncertain; no acknowledged native execution handle "
            "is available to verify it stopped. Reconcile its submission before deletion"
        )
    if (
        stopped is not True
        and state.get("status")
        and state["status"] not in {s.value for s in TERMINAL}
    ):
        raise ValueError(f"Job {job.id} still has active execution evidence; refresh its status")


def plan_job_deletion(
    job_id: str, *, registry_path: Path | None = None, runs_root: Path
) -> JobDeletionPlan:
    """Validate terminal descendants and identify directories safe for optional removal."""
    jobs = get_job_tree(job_id, registry_path=registry_path)
    root = next((job for job in jobs if job.id == job_id), None)
    if root is None:
        raise LookupError(f"Job not found: {job_id}")
    parent_id = root.metadata.get("parent_job_id")
    if parent_id and get_job(str(parent_id), registry_path=registry_path) is not None:
        raise ValueError("Delete this task from its parent workflow to preserve task dependencies")
    identifiers = {job.id for job in jobs}
    for job in jobs:
        if job is not root and job.metadata.get("parent_job_id") not in {None, *identifiers}:
            raise ValueError(f"Declared task {job.id} belongs to another workflow")
        _check_stopped(job)
        for declared_id in job.metadata.get("child_job_ids", []):
            if declared_id not in identifiers:
                raise ValueError(
                    f"Cannot verify declared task {declared_id}; reconcile the workflow before deletion"
                )

    directories: set[Path] = set()
    file_error = None
    try:
        boundary = runs_root.expanduser().resolve()
        registry = Path(registry_path or DEFAULT_REGISTRY_PATH).resolve()
        for job in jobs:
            if job.run_directory is None:
                continue
            original = Path(job.run_directory)
            directory = original.resolve()
            if not original.exists() and not original.is_symlink():
                continue
            if (
                original.is_symlink()
                or not original.is_dir()
                or directory == boundary
                or not directory.is_relative_to(boundary)
                or registry.is_relative_to(directory)
                or Path.cwd().resolve().is_relative_to(directory)
            ):
                raise ValueError(
                    f"Files cannot be safely removed from {original}; keep files instead"
                )
            if _read_metadata(job) is None:
                raise ValueError(f"Missing ownership metadata in {directory}; keep files instead")
            directories.add(directory)
        for other_id, other_directory in registered_run_directories(registry_path=registry_path):
            if other_id not in identifiers and any(
                Path(other_directory).resolve().is_relative_to(directory)
                for directory in directories
            ):
                raise ValueError(
                    "A job directory also contains another workflow; keep files instead"
                )
    except (OSError, ValueError) as error:
        file_error = str(error)
    # Removing a parent directory already includes any nested task directories.
    top = sorted(path for path in directories if not any(p in directories for p in path.parents))
    return JobDeletionPlan(job_id, jobs, top, file_error)


def delete_workflow_job(
    job_id: str,
    *,
    registry_path: Path | None = None,
    runs_root: Path,
    delete_files: bool = False,
) -> dict[str, object]:
    """Remove a stopped job family; quarantine files before the atomic registry change.

    Files are kept unless explicitly requested. Rename failures or concurrent record
    changes restore quarantined directories. Slow recursive cleanup runs after the
    registry transaction and reports any retained cleanup paths to the caller.
    """
    plan = plan_job_deletion(job_id, registry_path=registry_path, runs_root=runs_root)
    staged: list[tuple[Path, Path]] = []
    cancelled_maintenance: list[Path] = []
    with ExitStack() as locks:
        # Share submission/resume locks. Existing directories only: never create a
        # missing job directory merely to delete its registry entry.
        for directory in sorted({Path(j.run_directory) for j in plan.jobs if j.run_directory}):
            if directory.is_dir() and not directory.is_symlink():
                locks.enter_context(submission_lock(directory))
                locks.enter_context(submission_lock(directory, lock_name=".maintenance.lock"))
        plan = plan_job_deletion(job_id, registry_path=registry_path, runs_root=runs_root)
        if delete_files and plan.file_deletion_error:
            raise ValueError(plan.file_deletion_error)
        try:
            if delete_files:
                for original in plan.directories:
                    quarantine = original.with_name(f".caddforge-deleting-{uuid4().hex}")
                    original.rename(quarantine)
                    staged.append((original, quarantine))
                    atomic_write_json(
                        quarantine / "deletion_recovery.json",
                        {
                            "job_id": job_id,
                            "job_ids": [j.id for j in plan.jobs],
                            "original_directory": str(original),
                            "registry_path": str(
                                Path(registry_path or DEFAULT_REGISTRY_PATH).resolve()
                            ),
                        },
                    )
            for job in plan.jobs:
                if job.run_directory and Path(job.run_directory).is_dir():
                    marker = Path(job.run_directory) / "maintenance_cancelled.json"
                    if not marker.exists():
                        atomic_write_json(marker, {"job_id": job.id})
                        cancelled_maintenance.append(marker)
            delete_job_tree_records(job_id, plan.jobs, registry_path=registry_path)
        except Exception as error:
            for marker in cancelled_maintenance:
                try:
                    marker.unlink(missing_ok=True)
                except OSError:
                    logging.getLogger(__name__).warning("Could not restore maintenance after failed deletion: %s", marker)
            recovery_paths = []
            for original, quarantine in reversed(staged):
                try:
                    if original.exists():
                        raise OSError(f"Directory was recreated: {original}")
                    quarantine.rename(original)
                except OSError:
                    recovery_paths.append(str(quarantine))
            if recovery_paths:
                raise RuntimeError(
                    "Deletion did not complete. Job records were retained; recover files from: "
                    + ", ".join(recovery_paths)
                ) from error
            raise
    cleanup_paths = []
    for _, quarantine in staged:
        try:
            shutil.rmtree(quarantine)
        except OSError:
            cleanup_paths.append(str(quarantine))
    return {
        "deleted": True,
        "job_id": job_id,
        "deleted_job_ids": [j.id for j in plan.jobs],
        "files_deleted": delete_files and not cleanup_paths,
        "cleanup_paths": cleanup_paths,
    }
