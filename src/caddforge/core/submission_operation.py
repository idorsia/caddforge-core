"""Short-lived preparation workers for durable GUI submission intents."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .job import Job, JobStatus
from .result import Result
from .job_registry import record_job


@dataclass
class SubmissionOperation:
    workflow: Any
    config: Any
    parent: Job
    options: Any
    cwd: Path | None
    ports: tuple
    registry_coordinator = True

    def run(self, job: Job, context: Any = None) -> Result:
        from .execution import submit_prepared_workflow_job
        from .lifecycle import persist_preparation_failure
        from .execution_state import read_state
        try:
            submit_prepared_workflow_job(self.workflow, self.config, self.parent,
                backend_name="slurm", backend_options=self.options,
                submission_cwd=self.cwd, input_ports=self.ports)
            import json
            latest = Job.from_metadata_dict(json.loads((Path(self.parent.run_directory) / "metadata.json").read_text()))
            latest.metadata["submission_phase"] = "submitted"
            latest.save_metadata(Path(latest.run_directory) / "metadata.json")
            record_job(latest, registry_path=self.config.registry_path)
            return Result(job.id, job.tool_name, JobStatus.COMPLETED)
        except Exception as error:
            # A possibly accepted scheduler call must never become a retryable
            # pre-submission failure.
            root = Path(self.parent.run_directory)
            if not (root / "distribution-plan.json").exists() and read_state(self.parent).get("phase") not in {
                "submitting", "uncertain",
            }:
                from .job_registry import get_job_tree
                family = get_job_tree(self.parent.id, registry_path=self.config.registry_path)
                if not any(
                    read_state(child).get("phase") in {"submitting", "uncertain", "submitted", "running", "publishing"}
                    for child in family if child.id not in {job.id, self.parent.id}
                ):
                    persist_preparation_failure(self.parent, error, registry_path=self.config.registry_path)
            raise


def defer_workflow_submission(workflow: Any, config: Any, parent: Job, *, backend_options: Any,
                       submission_cwd: Path | None, input_ports: tuple) -> Job:
    from .backends.local import LocalBackend
    parent.metadata["submission_phase"] = "preparing"
    operation = Job(parent.id + "-submission", "submission", backend="local",
        run_directory=Path(parent.run_directory) / "submission",
        metadata={"parent_job_id": parent.id, "export_results": False})
    parent.metadata["submission_operation_id"] = operation.id
    parent.metadata.setdefault("child_job_ids", []).append(operation.id)
    parent.metadata.setdefault("child_run_directories", {})[operation.id] = str(operation.run_directory)
    parent.save_metadata(Path(parent.run_directory) / "metadata.json")
    record_job(parent, registry_path=config.registry_path)
    LocalBackend(async_mode=True, registry_path=config.registry_path).submit(operation,
        SubmissionOperation(workflow, config, parent, backend_options, submission_cwd, input_ports).run)
    return parent


# Keep the original internal entry point for existing callers.
defer_distribution = defer_workflow_submission
