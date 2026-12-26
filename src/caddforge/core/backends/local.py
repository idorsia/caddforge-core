"""Local backend that runs workflows in-process and captures logs."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable
import os
import subprocess
import sys
import socket
import signal

from ..execution_state import (
    begin_attempt,
    restore_handle,
    save_handle,
    process_start_ticks,
    local_process_alive,
)
from ..lifecycle import execute_job

from ..backend import Backend, JobHandle
from ..job import Job, JobStatus
from ..result import Result
from ..job_registry import record_job, update_status
from ..results_export import export_results, should_auto_export_results
from ..runtime_context import invoke_workflow_callable, local_runtime_context


class LocalJobHandle:
    """Simple handle for local jobs.

    Args:
        job_id: CADDForge job identifier.
        pid: Optional process id for async runs.
    """

    def __init__(self, job_id: str, pid: int | None = None):
        """Initialize a LocalJobHandle.

        Args:
            job_id: CADDForge job identifier.
            pid: Optional process id for async runs.
        """
        self.job_id = job_id
        self.pid = pid


class LocalBackend(Backend):
    """Backend that executes workflows synchronously in the current process."""

    name = "local"

    def __init__(
        self,
        runs_root: Path | str = Path("runs"),
        *,
        async_mode: bool = False,
        registry_path: Path | None = None,
        python_executable: str | None = None,
    ) -> None:
        """Initialize a local backend.

        Args:
            runs_root: Root directory for run outputs.
            async_mode: Whether to launch runs in a subprocess.
            registry_path: Optional path to job registry SQLite file.
            python_executable: Python executable to use for async subprocesses.
        """
        self.runs_root = Path(runs_root)
        self.async_mode = async_mode
        self.registry_path = registry_path
        self.python_executable = python_executable or sys.executable
        self._statuses: dict[str, JobStatus] = {}
        self._processes: dict[str, subprocess.Popen] = {}

    def submit(self, job: Job, run_callable: Callable[[Job], Result]) -> JobHandle:
        """Run a job and write logs to the run directory.

        Args:
            job: Job metadata to execute.
            run_callable: Callable that performs the work and returns a Result.

        Returns:
            JobHandle: Handle for tracking the job.
        """
        if self.async_mode:
            return self._submit_async(job, run_callable)

        handle = LocalJobHandle(job.id)
        run_dir = self._prepare_run_directory(job).resolve()
        job.run_directory = run_dir
        stdout_path = run_dir / "stdout.log"
        stderr_path = run_dir / "stderr.log"
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        job.backend = self.name
        begin_attempt(job)
        with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr_file, redirect_stdout(stdout_file), redirect_stderr(stderr_file):
            try:
                execute_job(
                    job, run_callable, local_runtime_context(job), registry_path=self.registry_path
                )
            finally:
                self._statuses[job.id] = job.status

        return handle

    def submit_shell_commands(self, job: Job, commands: Iterable[str]) -> JobHandle:
        """Run shell commands locally under the standard job layout."""
        run_dir = self._prepare_run_directory(job).resolve()
        job.run_directory = run_dir
        stdout_path = run_dir / "stdout.log"
        stderr_path = run_dir / "stderr.log"
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        job.started_at = datetime.now().astimezone()
        job.status = JobStatus.RUNNING
        self._statuses[job.id] = JobStatus.RUNNING
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.registry_path)

        command_list = list(commands)
        return_code = 0
        with stdout_path.open("a", encoding="utf-8") as out, stderr_path.open(
            "a", encoding="utf-8"
        ) as err:
            env = dict(os.environ)
            env["CADD_FORGE_SCRATCH_DIR"] = str(run_dir)
            for command in command_list:
                proc = subprocess.run(
                    command,
                    shell=True,
                    cwd=run_dir,
                    env=env,
                    stdout=out,
                    stderr=err,
                    text=True,
                )
                return_code = proc.returncode
                if return_code != 0:
                    break

        job.finished_at = datetime.now().astimezone()
        job.status = JobStatus.COMPLETED if return_code == 0 else JobStatus.FAILED
        self._statuses[job.id] = job.status
        Result(
            job_id=job.id,
            tool_name=job.tool_name,
            status=job.status,
            metrics={"return_code": return_code},
            paths={"stdout_log": stdout_path, "stderr_log": stderr_path},
            extra={"commands": command_list},
        ).save(results_dir / "results.json")
        job.save_metadata(run_dir / "metadata.json")
        update_status(
            job.id, job.status, finished_at=job.finished_at, registry_path=self.registry_path
        )
        record_job(job, registry_path=self.registry_path)
        if should_auto_export_results(job):
            export_results(job)
        return LocalJobHandle(job.id)

    def query_status(self, handle: JobHandle) -> JobStatus:
        """Return the latest known status for a job.

        Args:
            handle: Backend-specific job handle.

        Returns:
            JobStatus: Current status for the job.
        """
        if handle.job_id in self._processes:
            proc = self._processes[handle.job_id]
            if proc.poll() is None:
                return JobStatus.RUNNING
            return JobStatus.COMPLETED if proc.returncode == 0 else JobStatus.FAILED
        return self._statuses.get(handle.job_id, JobStatus.PENDING)

    def cancel(self, handle: JobHandle) -> None:
        """Cancel a running async job if supported.

        Args:
            handle: Backend-specific job handle.

        Raises:
            NotImplementedError: If the job is not tracked as async.
        """
        pid = getattr(handle, "pid", None)
        if pid is None:
            raise NotImplementedError("LocalBackend does not support cancellation for sync jobs")
        try:
            os.killpg(int(pid), signal.SIGTERM)
        except ProcessLookupError:
            return
        if handle.job_id in self._processes:
            self._processes[handle.job_id].wait(timeout=10)

    def restore_handle(self, job: Job) -> LocalJobHandle | None:
        restore_handle(job)
        pid = job.metadata.get("local_pid")
        return LocalJobHandle(job.id, int(pid)) if pid else None

    def observe_status(self, job: Job) -> JobStatus | None:
        alive = local_process_alive(job)
        if alive is None:
            return None
        if alive:
            return JobStatus.RUNNING
        return (
            job.status
            if job.status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}
            else JobStatus.FAILED
        )

    def cancel_job(self, job: Job) -> None:
        alive = local_process_alive(job)
        if alive is None:
            raise RuntimeError(f"Cannot verify local process identity for {job.id}")
        if alive:
            super().cancel_job(job)

    def _prepare_run_directory(self, job: Job) -> Path:
        """Determine and create the run directory for a job.

        Args:
            job: Job metadata object.

        Returns:
            Path: Run directory path.
        """
        if job.run_directory:
            run_dir = Path(job.run_directory)
        else:
            date_prefix = datetime.now().astimezone().strftime("%Y-%m-%d")
            run_dir = self.runs_root / date_prefix / job.id
        run_dir.mkdir(parents=True, exist_ok=True)
        job.run_directory = run_dir.resolve()
        return run_dir

    def _submit_async(self, job: Job, run_callable: Callable[[Job], Result]) -> JobHandle:
        """Launch the job in a subprocess and return immediately.

        Args:
            job: Job metadata to execute.
            run_callable: Callable that performs the work and returns a Result.

        Returns:
            JobHandle: Handle for tracking the async job.
        """
        proc = None
        try:
            run_dir = self._prepare_run_directory(job).resolve()
            job.run_directory = run_dir
            stdout_path = run_dir / "stdout.log"
            stderr_path = run_dir / "stderr.log"
            results_dir = run_dir / "results"
            results_dir.mkdir(parents=True, exist_ok=True)

            payload_path = (run_dir / "local_payload.pkl").resolve()
            try:  # pragma: no cover
                import cloudpickle as pickle  # type: ignore
            except Exception:  # pragma: no cover
                import pickle  # type: ignore

            job.backend = self.name
            begin_attempt(job)
            payload = {
                "job": job.to_metadata_dict(),
                "run_callable": run_callable,
                "registry_path": str(self.registry_path) if self.registry_path else None,
                "registry_coordinator": bool(getattr(getattr(run_callable, "__self__", None), "registry_coordinator", False)),
            }
            with payload_path.open("wb") as handle:
                pickle.dump(payload, handle)

            job.status = JobStatus.PENDING
            job.save_metadata(run_dir / "metadata.json")
            record_job(job, registry_path=self.registry_path)

            with stdout_path.open("w", encoding="utf-8") as out, stderr_path.open(
                "w", encoding="utf-8"
            ) as err:
                proc = subprocess.Popen(
                    [
                        self.python_executable,
                        "-m",
                        "caddforge.core.backends.slurm_runner",
                        "--payload",
                        str(payload_path),
                    ],
                    cwd=run_dir,
                    stdout=out,
                    stderr=err,
                    text=True,
                    start_new_session=True,
                )
        except Exception as exc:
            if proc is not None:
                # A stream close failed after Popen returned. Preserve the live attempt.
                raise
            from ..lifecycle import JobPreparationError, persist_preparation_failure

            persist_preparation_failure(job, exc, registry_path=self.registry_path)
            raise JobPreparationError(job, exc) from exc
        save_handle(
            job,
            local_pid=proc.pid,
            execution_host=socket.gethostname(),
            local_start_ticks=process_start_ticks(proc.pid),
        )
        # The worker owns lifecycle metadata after launch; never overwrite it
        # with this submitter's earlier PENDING snapshot.
        record_job(job, registry_path=self.registry_path)
        handle = LocalJobHandle(job.id, pid=proc.pid)
        self._processes[job.id] = proc
        return handle
