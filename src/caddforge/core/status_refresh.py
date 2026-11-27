"""Shared status-refresh helpers for CLI and GUI surfaces."""

from __future__ import annotations

from datetime import datetime
import importlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Iterable

from .backends.slurm import SlurmBackend, SlurmJobHandle
from .job import Job, JobStatus
from .job_registry import get_job, get_job_tree, record_job, update_status
from .result import Result

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}


def refresh_job_status(
    job: Job,
    *,
    registry_path: Path | None = None,
    allow_legacy_finalizer: bool = True,
) -> Job:
    """Refresh one job status from backend/external systems.

    Args:
        job: Job to refresh.
        registry_path: Optional registry path override.

    Returns:
        Job: Updated job object.
    """
    # Handle parent jobs that orchestrate children (e.g., repeat_parent).
    from .execution_family import reconcile_family
    reconcile_family(job, registry_path)
    metadata = job.metadata or {}
    from .execution_state import read_state

    if metadata.get("job_kind") == "execution_graph":
        _refresh_attempt_job(job, registry_path=registry_path)
        if job.status == JobStatus.PENDING:
            for child_id in metadata.get("child_job_ids", []):
                child = get_job(child_id, registry_path=registry_path)
                if child is not None:
                    refresh_job_status(child, registry_path=registry_path, allow_legacy_finalizer=allow_legacy_finalizer)
                    if child.status == JobStatus.RUNNING:
                        job.status = JobStatus.RUNNING
                        break
        job.save_metadata(Path(job.run_directory) / "metadata.json")
        record_job(job, registry_path=registry_path)
        return job
    if job.run_directory is not None and read_state(job):
        _refresh_attempt_job(job, registry_path=registry_path)
        return job
    if metadata.get("job_kind") == "repeat_parent" and job.status not in _TERMINAL_STATUSES:
        _refresh_repeat_parent(job, registry_path=registry_path, allow_finalizer=allow_legacy_finalizer)
        return job

    if job.backend == "slurm":
        _refresh_slurm_job(job, registry_path=registry_path)
        return job

    _refresh_external_job(job, registry_path=registry_path)
    return job


def refresh_job_family_status(
    job: Job, *, registry_path: Path | None = None, allow_legacy_finalizer: bool = True
) -> Job:
    """Explicitly reconcile every registered descendant, then the parent.

    Include terminal children: cancellation can leave unresolved native execution
    evidence even when all displayed outcomes are already terminal.
    """
    for child in get_job_tree(job.id, registry_path=registry_path):
        if child.id != job.id:
            refresh_job_status(
                child, registry_path=registry_path,
                allow_legacy_finalizer=allow_legacy_finalizer,
            )
    return refresh_job_status(
        job, registry_path=registry_path, allow_legacy_finalizer=allow_legacy_finalizer
    )


def _refresh_attempt_job(job: Job, *, registry_path: Path | None) -> None:
    """Reconcile worker evidence and durable handles without executing tool code."""
    from caddforge.config import BaseConfig

    from .execution import build_backend, load_result_for_job, reconcile_terminal_execution
    from .execution_state import read_state, restore_handle

    local = _load_job_metadata(job)
    if local is not None:
        job.status, job.started_at, job.finished_at = (
            local.status,
            local.started_at,
            local.finished_at,
        )
        job.metadata.update(local.metadata)
    restore_handle(job)
    state = read_state(job)
    if job.metadata.get("slurm_job_id") and job.metadata.get("submission_phase") == "preparing":
        job.metadata["submission_phase"] = "submitted"
    result = load_result_for_job(job)
    if result is not None:
        job.status = result.status
    elif state.get("status") in {s.value for s in _TERMINAL_STATUSES}:
        job.status = JobStatus(state["status"])
        if job.status == JobStatus.COMPLETED:
            job.status = JobStatus.FAILED
            job.metadata["execution_error"] = (
                "Committed result is missing or does not match its attempt"
            )
    elif job.status == JobStatus.CANCELLED:
        # Older queued jobs may have only a cancelled metadata/registry record.
        # Keep that outcome while checking whether native execution has stopped.
        pass
    else:
        backend = build_backend(job.backend, BaseConfig(registry_path=registry_path))
        if backend.restore_handle(job) is not None:
            observed = backend.observe_status(job)
            if observed is None:
                job.metadata["execution_uncertain"] = True
            else:
                job.status = JobStatus.FAILED if observed == JobStatus.COMPLETED else observed
                job.metadata.pop("execution_uncertain", None)
        elif state.get("phase") in {"submitting", "uncertain"}:
            job.metadata["execution_uncertain"] = True
    if job.status in _TERMINAL_STATUSES:
        if job.status == JobStatus.CANCELLED or job.metadata.get("execution_uncertain"):
            backend = build_backend(job.backend, BaseConfig(registry_path=registry_path))
            reconcile_terminal_execution(job, backend, repair_cancelled_attempt=True)
        job.finished_at = job.finished_at or datetime.now().astimezone()
    job.save_metadata(Path(job.run_directory) / "metadata.json")
    record_job(job, registry_path=registry_path)


def refresh_jobs_status(
    jobs: Iterable[Job],
    *,
    registry_path: Path | None = None,
) -> list[Job]:
    """Refresh multiple jobs and return updated objects.

    Args:
        jobs: Jobs to refresh.
        registry_path: Optional registry path override.

    Returns:
        list[Job]: Updated jobs.
    """
    refreshed: list[Job] = []
    for job in jobs:
        refreshed.append(refresh_job_status(job, registry_path=registry_path))
    return refreshed


def _refresh_slurm_job(job: Job, *, registry_path: Path | None) -> None:
    from .execution_state import restore_handle

    restore_handle(job)
    slurm_job_id = job.metadata.get("slurm_job_id") if job.metadata else None
    if not slurm_job_id:
        return

    backend = SlurmBackend(registry_path=registry_path)
    handle = SlurmJobHandle(job.id, str(slurm_job_id))
    status = backend.query_status(handle, persist=False)
    previous_status = job.status
    previous_started_at = job.started_at
    previous_finished_at = job.finished_at

    local_job = _load_job_metadata(job)
    if local_job is not None:
        job.started_at = job.started_at or local_job.started_at
        job.finished_at = job.finished_at or local_job.finished_at

    if status == JobStatus.RUNNING and job.started_at is None:
        started_at = backend.query_start_time(handle)
        if started_at:
            job.started_at = started_at

    result_status = _load_local_result_status(job)
    if result_status in _TERMINAL_STATUSES:
        status = result_status
    elif local_job is not None and local_job.status in _TERMINAL_STATUSES:
        status = local_job.status

    job.status = status
    if status in _TERMINAL_STATUSES and job.finished_at is None:
        if local_job is not None and local_job.finished_at is not None:
            job.finished_at = local_job.finished_at
        else:
            job.finished_at = datetime.now().astimezone()
    changed = (
        job.status != previous_status
        or job.started_at != previous_started_at
        or job.finished_at != previous_finished_at
    )
    if changed or status in _TERMINAL_STATUSES:
        if job.run_directory is not None:
            job.save_metadata(Path(job.run_directory) / "metadata.json")
        record_job(job, registry_path=registry_path)


def _refresh_repeat_parent(job: Job, *, registry_path: Path | None, allow_finalizer: bool = True) -> None:
    """Refresh a repeat-parent job by checking all child job statuses.

    When all children have reached a terminal status and no result_record.json
    exists yet for the parent, this function triggers lazy aggregation via the
    tool's registered finalizer (if available) or produces a minimal parent result.
    """
    metadata = job.metadata or {}
    if metadata.get("coordinator_managed"):
        local = _load_job_metadata(job)
        if local is not None:
            job.status, job.finished_at = local.status, local.finished_at
            record_job(job, registry_path=registry_path)
        return
    child_job_ids = metadata.get("child_job_ids")
    if not child_job_ids:
        logger.debug("repeat_parent %s: no child_job_ids in metadata, skipping", job.id)
        return

    # Refresh each child and collect statuses
    all_terminal = True
    child_statuses: dict[str, JobStatus] = {}
    for child_id in child_job_ids:
        child_job = get_job(child_id, registry_path=registry_path)
        if child_job is None:
            logger.debug("repeat_parent %s: child %s not found in registry", job.id, child_id)
            all_terminal = False
            continue
        # Recursively refresh child (they are normal Slurm jobs)
        if child_job.status not in _TERMINAL_STATUSES:
            refresh_job_status(child_job, registry_path=registry_path, allow_legacy_finalizer=allow_finalizer)
            # Re-fetch in case refresh updated it
            child_job = get_job(child_id, registry_path=registry_path) or child_job
        child_statuses[child_id] = child_job.status
        logger.debug(
            "repeat_parent %s: child %s status=%s", job.id, child_id, child_job.status.value
        )
        if child_job.status not in _TERMINAL_STATUSES:
            all_terminal = False

    if not all_terminal:
        logger.debug("repeat_parent %s: not all children terminal yet", job.id)
        return

    # All children are done — check if parent already has a result
    if _load_local_result_status(job) in _TERMINAL_STATUSES:
        # Already aggregated (e.g., by a previous refresh call)
        job.status = _load_local_result_status(job)
        job.finished_at = job.finished_at or datetime.now().astimezone()
        if job.run_directory is not None:
            job.save_metadata(Path(job.run_directory) / "metadata.json")
        record_job(job, registry_path=registry_path)
        logger.debug("repeat_parent %s: already aggregated, status=%s", job.id, job.status.value)
        return

    if not allow_finalizer:
        return  # Interactive monitoring must never run scientific aggregation.

    # Attempt to call the tool-specific aggregation finalizer
    logger.info("repeat_parent %s: all children done, aggregating results", job.id)
    _finalize_repeat_parent(job, child_statuses=child_statuses, registry_path=registry_path)


def _finalize_repeat_parent(
    job: Job,
    *,
    child_statuses: dict[str, JobStatus],
    registry_path: Path | None,
) -> None:
    """Produce the aggregated parent result after all children are done.

    Tries to load and invoke the tool's repeat-parent finalizer. Falls back to
    a minimal result if the tool module is not available.
    """
    metadata = job.metadata or {}
    child_job_ids = metadata.get("child_job_ids", [])
    seeds = metadata.get("seeds", [])
    run_dir = Path(job.run_directory) if job.run_directory else None
    if run_dir is None:
        return

    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Collect per-child info
    completed_count = 0
    failed_replicas: list[str] = []
    replica_results: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, Any]] = []

    for i, child_id in enumerate(child_job_ids):
        child_job = get_job(child_id, registry_path=registry_path)
        status = child_statuses.get(child_id, JobStatus.FAILED)
        seed = seeds[i] if i < len(seeds) else None

        output_dir = ""
        result_path = ""
        if child_job and child_job.run_directory:
            child_run = Path(child_job.run_directory)
            # Try to find the output dir name from child config
            config_path = child_run / "config.json"
            output_dir_name = "output"
            if config_path.exists():
                try:
                    cfg_data = json.loads(config_path.read_text(encoding="utf-8"))
                    output_dir_name = cfg_data.get("output_dir_name", "output")
                except Exception:
                    pass
            output_dir = str(child_run / "results" / output_dir_name)
            for fname in ("result_record.json", "results.json"):
                candidate = child_run / "results" / fname
                if candidate.exists():
                    result_path = str(candidate)
                    break

        replica_results.append(
            {
                "job_id": child_id,
                "seed": seed,
                "status": status.value,
                "output_dir": output_dir,
            }
        )
        manifest_entries.append(
            {
                "replica_index": i,
                "job_id": child_id,
                "result_path": result_path,
            }
        )

        if status == JobStatus.COMPLETED:
            completed_count += 1
        else:
            failed_replicas.append(child_id)

    # Write replicas manifest
    manifest_path = results_dir / "replicas_manifest.json"
    manifest_path.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")

    # Determine parent status
    parent_status = JobStatus.COMPLETED if not failed_replicas else JobStatus.FAILED

    # Build parent result
    result_data: dict[str, Any] = {
        "job_id": job.id,
        "tool_name": job.tool_name,
        "status": parent_status.value,
        "metrics": {
            "repeats_total": len(child_job_ids),
            "repeats_completed": completed_count,
        },
        "paths": {
            "replicas_manifest": str(manifest_path),
        },
        "extra": {
            "replica_results": replica_results,
        },
    }
    if failed_replicas:
        result_data["extra"]["failed_replicas"] = failed_replicas

    result = Result.from_dict(result_data)
    result.save(results_dir / "result_record.json")

    # Update parent job
    job.status = parent_status
    job.finished_at = datetime.now().astimezone()
    if job.run_directory is not None:
        job.save_metadata(Path(job.run_directory) / "metadata.json")
    record_job(job, registry_path=registry_path)


def _load_job_metadata(job: Job) -> Job | None:
    """Load job-local metadata written by a worker, if present."""
    if job.run_directory is None:
        return None
    metadata_path = Path(job.run_directory) / "metadata.json"
    if not metadata_path.exists():
        return None
    try:
        return Job.from_metadata_dict(json.loads(metadata_path.read_text(encoding="utf-8")))
    except Exception:
        return None


def _load_local_result_status(job: Job) -> JobStatus | None:
    """Load terminal status from job-local result files, if present."""
    from .execution import load_result_for_job

    try:
        result = load_result_for_job(job)
        return result.status if result is not None else None
    except (OSError, ValueError, KeyError):
        return None


def _refresh_external_job(job: Job, *, registry_path: Path | None) -> None:
    metadata = job.metadata or {}
    external_system = str(metadata.get("external_system") or "").strip().lower()
    external_job_id = metadata.get("external_job_id")
    if not external_system or not external_job_id:
        return
    if external_system != "schrodinger":
        return

    _refresh_schrodinger_job(
        job,
        metadata=metadata,
        external_job_id=str(external_job_id),
        registry_path=registry_path,
    )


def _refresh_schrodinger_job(
    job: Job,
    *,
    metadata: dict[str, Any],
    external_job_id: str,
    registry_path: Path | None,
) -> None:
    jsc_exe = _resolve_jsc_executable(metadata)
    try:
        result = subprocess.run(
            [str(jsc_exe), "info", external_job_id],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return

    if result.returncode != 0:
        return

    parsed_status = _parse_schrodinger_status(result.stdout or "")
    if parsed_status is None:
        return

    if parsed_status != job.status:
        job.status = parsed_status
        update_status(job.id, parsed_status, registry_path=registry_path)

    if parsed_status == JobStatus.COMPLETED:
        _finalize_external_job(job, metadata=metadata, registry_path=registry_path)


def _resolve_jsc_executable(metadata: dict[str, Any]) -> Path:
    schrodinger_home = metadata.get("external_home") or metadata.get("schrodinger_home")
    if schrodinger_home:
        candidate = Path(str(schrodinger_home)).expanduser().resolve() / "jsc"
        if candidate.exists():
            return candidate
    env_home = os.environ.get("SCHRODINGER")
    if env_home:
        candidate = Path(env_home).expanduser().resolve() / "jsc"
        if candidate.exists():
            return candidate
    return Path("jsc")


def _parse_schrodinger_status(output: str) -> JobStatus | None:
    text = output or ""
    if not text.strip():
        return None

    # Prefer explicit Status/State fields from jsc output to avoid false positives
    # from incidental words elsewhere in the report (e.g., "failed tasks: 0").
    for line in text.splitlines():
        match = re.search(r"\b(?:JOB\s+)?(?:STATUS|STATE)\b\s*[:=]\s*([A-Z_ -]+)", line.upper())
        if not match:
            continue
        token = match.group(1).strip()
        if re.search(r"\b(COMPLETED|DONE|FINISHED|SUCCESS)\b", token):
            return JobStatus.COMPLETED
        if re.search(r"\b(CANCELLED|CANCELED|STOPPED)\b", token):
            return JobStatus.CANCELLED
        if re.search(r"\b(RUNNING|EXECUTING)\b", token):
            return JobStatus.RUNNING
        if re.search(r"\b(PENDING|WAITING|QUEUED|SUBMITTED)\b", token):
            return JobStatus.PENDING
        if re.search(r"\b(FAILED|ERROR|KILLED|CRASHED|ABORTED)\b", token):
            return JobStatus.FAILED

    upper_text = text.upper()
    if re.search(r"\b(COMPLETED|DONE|FINISHED|SUCCESS)\b", upper_text):
        return JobStatus.COMPLETED
    if re.search(r"\b(RUNNING|EXECUTING)\b", upper_text):
        return JobStatus.RUNNING
    if re.search(r"\b(PENDING|WAITING|QUEUED|SUBMITTED)\b", upper_text):
        return JobStatus.PENDING
    if re.search(r"\b(CANCELLED|CANCELED|STOPPED)\b", upper_text):
        return JobStatus.CANCELLED
    if re.search(
        r"\b(?:STATUS|STATE)\b\s*[:=]\s*\b(FAILED|ERROR|KILLED|CRASHED|ABORTED)\b", upper_text
    ):
        return JobStatus.FAILED
    return None


def _finalize_external_job(
    job: Job,
    *,
    metadata: dict[str, Any],
    registry_path: Path | None,
) -> None:
    finalizer_spec = metadata.get("external_finalizer")
    if not finalizer_spec:
        return

    finalizer = _load_finalizer_callable(str(finalizer_spec))
    if finalizer is None:
        return
    if _is_job_already_finalized(job):
        return

    try:
        result_obj = finalizer(job)
    except Exception:
        return

    if not isinstance(result_obj, Result):
        return

    job.status = result_obj.status  # type: ignore[assignment]
    if result_obj.status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
        job.finished_at = datetime.now().astimezone()

    if job.run_directory is not None:
        job.save_metadata(Path(job.run_directory) / "metadata.json")
    record_job(job, registry_path=registry_path)
    update_status(
        job.id,
        result_obj.status,
        finished_at=job.finished_at,
        registry_path=registry_path,
    )

    if result_obj.status == JobStatus.COMPLETED:
        try:
            from .results_export import export_results, should_auto_export_results

            if should_auto_export_results(job):
                export_results(job)
        except Exception:
            pass


def _load_finalizer_callable(spec: str):
    module_name, separator, callable_path = spec.partition(":")
    if not module_name or not separator or not callable_path:
        return None
    try:
        module = importlib.import_module(module_name)
    except Exception:
        return None

    obj = module
    for attr in callable_path.split("."):
        if not hasattr(obj, attr):
            return None
        obj = getattr(obj, attr)
    if not callable(obj):
        return None
    return obj


def _is_job_already_finalized(job: Job) -> bool:
    results_dir = Path(job.run_directory or ".") / "results"
    result_record = results_dir / "result_record.json"
    if not result_record.exists():
        return False
    try:
        payload = json.loads(result_record.read_text(encoding="utf-8"))
    except Exception:
        return False
    return payload.get("status") == JobStatus.COMPLETED.value


def get_refreshed_job(job_id: str, *, registry_path: Path | None = None) -> Job | None:
    """Load and refresh one job by id from registry."""
    job = get_job(job_id, registry_path=registry_path)
    if job is None:
        return None
    return refresh_job_status(job, registry_path=registry_path)


def refresh_child_jobs_status(
    job: Job, *, registry_path: Path | None = None, offset: int = 0, limit: int = 25
) -> int:
    """Bound child reconciliation for CLI monitoring without scientific finalizers."""
    from .job_registry import query_jobs

    children, total = query_jobs(
        registry_path=registry_path,
        parent_job_id=job.id,
        statuses=["PENDING", "RUNNING"],
        limit=limit,
        offset=offset,
    )
    if not children and not total:
        ids = job.metadata.get("child_job_ids", [])
        total = len(ids)
        children = [
            child
            for identifier in ids[offset : offset + limit]
            if (child := get_job(identifier, registry_path=registry_path)) is not None
        ]
    for child in children:
        if child.status not in _TERMINAL_STATUSES:
            refresh_job_status(child, registry_path=registry_path, allow_legacy_finalizer=False)
    return offset + limit if offset + limit < total else 0
