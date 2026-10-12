"""Utility workflow to test backends with simple commands."""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import Field

from caddforge.config import BaseConfig
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow


class BackendCheckConfig(BaseConfig):
    """Configuration for backend connectivity checks."""

    commands: list[str] = Field(default_factory=lambda: ["hostname", "python -V"])

    def resolved_commands(self) -> list[str]:
        """Return commands to execute.

        Returns:
            list[str]: Commands to execute for the backend check.
        """
        if self.commands:
            return list(self.commands)
        return ["hostname", "python -V"]


class BackendCheckWorkflow(Workflow):
    """Workflow that runs lightweight commands to validate a backend."""

    tool_name = "backend-check"
    section = "utility"

    def __init__(self, config: BackendCheckConfig):
        """Initialize the backend check workflow.

        Args:
            config: Backend check configuration.
        """
        self.config = config
        self.backend_name = config.backend or "local"

    def prepare_job(self) -> Job:
        """Prepare a job entry for the backend check workflow.

        Returns:
            Job: Prepared job instance.
        """
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            backend=self.backend_name,
            run_directory=run_dir,
            metadata={"commands": self.config.resolved_commands(), "section": self.section},
        )
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def run(self, job: Job) -> Result:
        """Execute the backend check commands.

        Args:
            job: Job metadata for the run.

        Returns:
            Result: Result object containing command outputs.
        """
        run_dir = job.run_directory or self._default_run_directory(job.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(job.id, JobStatus.RUNNING, started_at=started_at, registry_path=self.config.registry_path)

        command_results: list[dict[str, Any]] = []
        any_failures = False

        for cmd in self.config.resolved_commands():
            completed = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
            )
            result_entry = {
                "command": cmd,
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            }
            command_results.append(result_entry)
            if completed.returncode != 0:
                any_failures = True

        status = JobStatus.FAILED if any_failures else JobStatus.COMPLETED
        metrics = {
            "commands_total": len(command_results),
            "commands_failed": sum(1 for entry in command_results if entry["returncode"] != 0),
        }
        result_obj = Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=status,
            metrics=metrics,
            paths={"results_json": results_dir / "results.json"},
            extra={"commands": command_results},
        )
        result_obj.save(results_dir / "results.json")

        job.status = status
        job.finished_at = datetime.now().astimezone()
        job.save_metadata(run_dir / "metadata.json")
        update_status(
            job.id,
            status,
            finished_at=job.finished_at,
            registry_path=self.config.registry_path,
        )
        return result_obj

    def _default_run_directory(self, job_id: str) -> Path:
        """Compute the default run directory for a job.

        Args:
            job_id: Job identifier.

        Returns:
            Path: Run directory path.
        """
        if self.config.run_directory:
            return Path(self.config.run_directory)
        date_folder = datetime.now().astimezone().date().isoformat()
        return Path("runs") / date_folder / job_id
