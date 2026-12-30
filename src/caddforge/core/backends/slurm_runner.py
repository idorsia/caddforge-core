"""Helper executed inside Slurm jobs to run a serialized workflow callable."""

from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

from caddforge.core.job import JobStatus
from caddforge.core.job_registry import REGISTRY_DISABLED_ENV, update_status
from caddforge.core.runtime_context import (
    allocated_runtime_context,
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
    # Only explicitly declared local controllers create dynamic registered stages.
    # Scientific workers, including all allocated Slurm workers, remain file-only.
    os.environ[REGISTRY_DISABLED_ENV] = "0" if payload.get("registry_coordinator") and job.backend == "local" else "1"
    try:
        from caddforge.core.execution_state import (
            begin_attempt,
            read_state,
            save_handle,
            process_start_ticks,
        )
        from caddforge.core.lifecycle import execute_job, JobExecutionError
        import socket

        run_dir = Path(job.run_directory or payload_path.parent)
        if not run_dir.is_absolute():
            run_dir = payload_path.parent
        job.run_directory = run_dir.resolve()
        if not read_state(job):
            begin_attempt(job)
        if job.backend == "slurm" and "SLURM_JOB_ID" in os.environ:
            array_id = os.environ.get("SLURM_ARRAY_JOB_ID")
            task_id = os.environ.get("SLURM_ARRAY_TASK_ID")
            if array_id is not None and task_id is not None:
                save_handle(job, slurm_job_id=f"{array_id}_{task_id}",
                            slurm_array_job_id=array_id, slurm_array_task_id=int(task_id))
            else:
                save_handle(job, slurm_job_id=os.environ["SLURM_JOB_ID"])
            context = allocated_runtime_context(job)
        else:
            save_handle(
                job,
                local_pid=os.getpid(),
                execution_host=socket.gethostname(),
                local_start_ticks=process_start_ticks(os.getpid()),
            )
            context = local_runtime_context(job)
        if job.backend=="slurm" and job.metadata.get("host_compute"):
            from caddforge.host.scheduler import probe
            probe(job.run_directory,job.metadata["attempt_id"],job.metadata["host_compute"])
        result = execute_job(job, run_callable, context, registry_path=registry_path)
        if result.status != JobStatus.COMPLETED:
            raise JobExecutionError(result)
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
