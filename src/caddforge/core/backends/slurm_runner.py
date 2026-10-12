"""Helper executed inside Slurm jobs to run a serialized workflow callable."""

from __future__ import annotations

import argparse
import os
import sys
import types
from datetime import datetime
from pathlib import Path

from caddforge.core.job import JobStatus
from caddforge.core.job_registry import REGISTRY_DISABLED_ENV, update_status
from caddforge.core.results_export import export_results, should_auto_export_results
from caddforge.core.result import Result
from caddforge.core.runtime_context import (
    allocated_runtime_context,
    invoke_workflow_callable,
    local_runtime_context,
)

try:  # pragma: no cover - optional dependency
    import cloudpickle as pickle  # type: ignore
except Exception:  # pragma: no cover - fallback if cloudpickle is unavailable
    import pickle  # type: ignore


def _load_payload(path: Path):
    """Load a serialized payload from disk.

    Args:
        path: Path to the serialized payload file.

    Returns:
        Any: Deserialized payload object.
    """
    if "pathlib._local" not in sys.modules:
        import pathlib

        shim = types.ModuleType("pathlib._local")
        shim.Path = pathlib.Path
        shim.PosixPath = pathlib.PosixPath
        shim.WindowsPath = pathlib.WindowsPath
        sys.modules["pathlib._local"] = shim
    with path.open("rb") as handle:
        return pickle.load(handle)


def _best_effort_update_status(job_id: str, status: JobStatus, **kwargs) -> None:
    """Update the registry without letting registry I/O abort payload execution."""
    try:
        update_status(job_id, status, **kwargs)
    except Exception as exc:
        print(
            f"[caddforge][registry] Failed to update job {job_id} to {status.value}: {exc}",
            file=sys.stderr,
        )


def _persist_failure(job, run_dir: Path, registry_path: Path | None, error: Exception) -> None:
    """Record failure information even if the callable raises.

    Args:
        job: Job metadata object.
        run_dir: Run directory to write results and metadata.
        registry_path: Optional registry path for status updates.
        error: Raised exception captured from execution.
    """
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    result = Result(
        job_id=job.id,
        tool_name=job.tool_name,
        status=JobStatus.FAILED,
        metrics={},
        paths={},
        extra={"error": str(error)},
    )
    result.save(results_dir / "results.json")

    job.status = JobStatus.FAILED
    job.finished_at = datetime.now().astimezone()
    job.save_metadata(run_dir / "metadata.json")
    if registry_path:
        _best_effort_update_status(
            job.id,
            JobStatus.FAILED,
            finished_at=job.finished_at,
            registry_path=registry_path,
        )


def run_payload(payload_path: Path) -> None:
    """Execute a serialized payload produced by SlurmBackend.

    Args:
        payload_path: Path to the serialized payload file.
    """
    payload = _load_payload(payload_path)
    raw_job = payload["job"]
    if isinstance(raw_job, dict):
        from caddforge.core.job import Job

        job = Job.from_metadata_dict(raw_job)
    else:
        job = raw_job
    run_callable = payload["run_callable"]
    registry_path = payload.get("registry_path")
    if isinstance(registry_path, str):
        registry_path = Path(registry_path)
    previous_registry_disabled = os.environ.get(REGISTRY_DISABLED_ENV)
    os.environ[REGISTRY_DISABLED_ENV] = "1"
    try:
        run_dir = Path(job.run_directory or Path.cwd())
        if not run_dir.is_absolute():
            run_dir = payload_path.parent
        run_dir = run_dir.resolve()
        job.run_directory = run_dir
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        job.started_at = datetime.now().astimezone()
        job.status = JobStatus.RUNNING
        job.save_metadata(run_dir / "metadata.json")
        if registry_path:
            _best_effort_update_status(
                job.id,
                JobStatus.RUNNING,
                started_at=job.started_at,
                registry_path=registry_path,
            )

        try:
            context = (
                allocated_runtime_context(job)
                if "SLURM_JOB_ID" in os.environ
                else local_runtime_context(job)
            )
            result: Result = invoke_workflow_callable(run_callable, job, context)
            job.status = result.status
            result.save(results_dir / "results.json")
        except Exception as exc:  # pragma: no cover - defensive persistence
            _persist_failure(job, run_dir, registry_path, exc)
            raise
        finally:
            job.finished_at = datetime.now().astimezone()
            if should_auto_export_results(job):
                export_results(job)
            if registry_path:
                # Respect external cancellation updates.
                try:
                    from caddforge.core.job_registry import get_job

                    existing = get_job(job.id, registry_path=registry_path)
                except Exception:
                    existing = None
                status_to_set = job.status
                if existing and existing.status == JobStatus.CANCELLED:
                    status_to_set = JobStatus.CANCELLED
                    job.status = JobStatus.CANCELLED
                _best_effort_update_status(
                    job.id,
                    status_to_set,
                    finished_at=job.finished_at,
                    registry_path=registry_path,
                )
            job.save_metadata(run_dir / "metadata.json")
    finally:
        if previous_registry_disabled is None:
            os.environ.pop(REGISTRY_DISABLED_ENV, None)
        else:
            os.environ[REGISTRY_DISABLED_ENV] = previous_registry_disabled


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for running a Slurm payload.

    Args:
        argv: Optional list of CLI arguments (defaults to sys.argv).
    """
    parser = argparse.ArgumentParser(description="Execute caddforge Slurm payload.")
    parser.add_argument("--payload", required=True, help="Path to the serialized payload file.")
    args = parser.parse_args(argv)
    run_payload(Path(args.payload))


if __name__ == "__main__":  # pragma: no cover
    main()
