"""Dependent callable jobs using the shared backend and worker lifecycle."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from caddforge.config import BaseConfig

from .artifacts import InputPort
from .execution import BackendOptions, build_backend, persist_config, prepare_callable_job, prepare_runtime_callable
from .execution_state import (
    TERMINAL,
    ExecutionUncertainError,
    begin_attempt,
    read_state,
    restore_handle,
    set_phase,
    submission_lock,
)
from .filesystem import atomic_write_json
from .job import Job, JobStatus
from .job_registry import get_job, record_job
from .lifecycle import persist_result
from .result import Result
from .runtime_context import RuntimeContext, invoke_workflow_callable

logger = logging.getLogger(__name__)


@dataclass
class Task:
    """A callable job and its predecessor success/all-done policy."""

    job: Job
    config: BaseConfig
    run: Callable[..., Result]
    dependencies: tuple[Job, ...] = ()
    require_success: bool = True
    input_ports: tuple[InputPort, ...] = ()


def read_task_result(job: Job) -> Result | None:
    """Read committed result evidence without worker-side registry access."""
    from .execution import load_result_for_job

    return load_result_for_job(job)


@dataclass
class TaskRunner:
    """Apply the same dependency and input-staging policy on every backend."""

    task: Task
    slurm_nodes: int | None = None

    def __call__(self, job: Job, context: RuntimeContext | None = None) -> Result:
        if self.task.require_success:
            for dependency in self.task.dependencies:
                result = read_task_result(dependency)
                if result is None or result.status != JobStatus.COMPLETED:
                    return Result(
                        job.id,
                        job.tool_name,
                        JobStatus.FAILED,
                        extra={
                            "blocked_by": dependency.id,
                            "error": f"Required predecessor {dependency.id} did not complete",
                        },
                    )
        run = prepare_runtime_callable(
            self.task.run,
            self.task.config,
            self.task.input_ports,
            backend_name=job.backend,
            slurm_nodes=self.slurm_nodes,
        )
        return invoke_workflow_callable(run, job, context)


@dataclass
class LocalGraphRunner:
    """One detachable coordinator with serial children and an explicit finalizer."""

    tasks: list[Task]
    finalizer: Task
    registry_path: Path | None
    slurm_nodes: int | None = None

    def __call__(self, job: Job, context: RuntimeContext | None = None) -> Result:
        from .backends.local import LocalBackend

        backend = LocalBackend(registry_path=self.registry_path)
        for task in self.tasks:
            if read_state(job).get("phase") == "cancelled":
                return Result(job.id, job.tool_name, JobStatus.CANCELLED)
            previous = read_task_result(task.job)
            if previous is not None and previous.status == JobStatus.COMPLETED:
                continue
            try:
                backend.submit(task.job, TaskRunner(task, self.slurm_nodes))
            except Exception:
                # The backend has recorded the exception. Other independent
                # nodes and the all-done finalizer still need to execute.
                logger.exception("Graph child %s failed", task.job.id)
        return TaskRunner(self.finalizer, self.slurm_nodes)(job, context)


def _reload(job: Job) -> None:
    path = Path(job.run_directory) / "metadata.json"
    if path.exists():
        latest = Job.from_metadata_dict(json.loads(path.read_text()))
        job.status, job.started_at, job.finished_at = (
            latest.status,
            latest.started_at,
            latest.finished_at,
        )
        job.metadata.update(latest.metadata)
    state = read_state(job)
    if state.get("attempt_id"):
        job.metadata["attempt_id"] = state["attempt_id"]
    restore_handle(job)


def _task_active(job: Job, config: BaseConfig, options: BackendOptions | None) -> bool:
    """Reconcile durable handles without treating uncertain observations as absence."""
    backend = build_backend(job.backend, config, options=options)
    handle = backend.restore_handle(job)
    state = read_state(job)
    if handle is not None:
        status = backend.observe_status(job)
        if status is None:
            raise ExecutionUncertainError(
                f"Cannot determine whether execution {job.id} is still active"
            )
        return status in {JobStatus.PENDING, JobStatus.RUNNING}
    if state.get("phase") in {"submitting", "running", "publishing", "uncertain"}:
        raise ExecutionUncertainError(
            f"Execution {job.id} has no acknowledged handle; reconcile its submission before resuming"
        )
    return False


def submit_task_graph(
    parent: Job,
    tasks: list[Task],
    finalizer: Task,
    *,
    backend_options: BackendOptions | None = None,
    local_async: bool = False,
    emit: Callable[[str], None] | None = None,
    bulk_options: dict[str, Any] | None = None,
    bulk_config: BaseConfig | None = None,
) -> Job:
    """Validate, lock and submit all nodes with a backend-owned dependency policy.

    A bulk worker profile may differ from the finalizer's profile.
    """
    if parent.backend == "unsubmitted":
        parent.backend = finalizer.config.backend
    if finalizer.job.id != parent.id:
        raise ValueError("Finalizer must use the parent job identity")
    seen: set[str] = set()
    for task in [*tasks, finalizer]:
        if task.job.id in seen or any(d.id not in seen for d in task.dependencies):
            raise ValueError("Tasks must be unique and topologically ordered")
        seen.add(task.job.id)
    if {d.id for d in finalizer.dependencies} != {t.job.id for t in tasks}:
        raise ValueError("Terminal finalizer must depend on every child task")
    with submission_lock(Path(parent.run_directory)):
        _reload(parent)
        from .job_resume import check_resume_guard
        check_resume_guard()
        previous = read_task_result(parent)
        if previous is not None and previous.status == JobStatus.COMPLETED:
            return parent
        if _task_active(parent, finalizer.config, backend_options):
            return parent
        operation = parent.metadata.get("submission_operation_id")
        operation_directories = {key: value for key, value in parent.metadata.get("child_run_directories", {}).items()
                                 if key == operation}
        parent.metadata.update(
            job_kind="execution_graph",
            child_job_ids=[*operation_directories, *[t.job.id for t in tasks]],
            child_run_directories={**operation_directories, **{t.job.id: str(t.job.run_directory) for t in tasks}},
        )
        atomic_write_json(
            Path(parent.run_directory) / "execution_graph.json",
            {
                "parent_job_id": parent.id,
                "nodes": [
                    {
                        "job_id": t.job.id,
                        "run_directory": str(t.job.run_directory),
                        "dependencies": [d.id for d in t.dependencies],
                        "require_success": t.require_success,
                    }
                    for t in [*tasks, finalizer]
                ],
            },
        )
        active: set[str] = set()
        for task in [*tasks, finalizer]:
            if parent.metadata.get("host_compute"):
                task.job.metadata["host_compute"]=parent.metadata["host_compute"]
            task.job.backend = parent.backend
            _reload(task.job)
            if task.job.id != parent.id and parent.metadata.get("results_export_include_children"):
                task.config = task.config.model_copy(update={"export_results": False})
                task.job.metadata["export_results"] = False
                task.job.save_metadata(Path(task.job.run_directory) / "metadata.json")
                persist_config(task.config, Path(task.job.run_directory))
                record_job(task.job, registry_path=task.config.registry_path)
            previous = read_task_result(task.job)
            if previous is not None and previous.status == JobStatus.COMPLETED:
                continue
            if _task_active(task.job, task.config, backend_options):
                active.add(task.job.id)
                continue
            begin_attempt(task.job)
            if task.job.id != parent.id:
                task.job.metadata["parent_job_id"] = parent.id
            if parent.backend == "local" and task.job.id != parent.id:
                # These tasks execute synchronously inside the coordinator's process group.
                task.job.metadata["local_coordinator_job_id"] = parent.id
            else:
                task.job.metadata.pop("local_coordinator_job_id", None)
            prepare_callable_job(
                task.job,
                task.config,
                backend_name=parent.backend,
                submission_cwd=Path(parent.metadata.get("submission_cwd") or Path.cwd()),
            )
        if parent.backend == "local" and active:
            raise ExecutionUncertainError(
                "Active local children have no live coordinator; wait for their completion before resuming: "
                + ", ".join(sorted(active))
            )
        effective_nodes = backend_options.slurm_nodes if backend_options else None
        if parent.backend == "local":
            backend = build_backend(
                "local", finalizer.config, options=backend_options, local_async=local_async
            )
            backend.submit(
                parent,
                LocalGraphRunner(tasks, finalizer, finalizer.config.registry_path, effective_nodes),
            )
        else:
            handles: dict[str, Any] = {}
            if bulk_options is not None:
                if any(task.dependencies for task in tasks):
                    raise ValueError("Bulk graph tasks must be independent")
                profile = (bulk_config or finalizer.config).model_copy(
                    update={"registry_path": finalizer.config.registry_path}
                )
                backend = build_backend(parent.backend, profile, options=backend_options)
                array_nodes = effective_nodes or profile.slurm_nodes
                entries = []
                for task in tasks:
                    previous = read_task_result(task.job)
                    if previous is not None and previous.status == JobStatus.COMPLETED:
                        continue
                    if task.job.id in active:
                        handles[task.job.id] = backend.restore_handle(task.job)
                    else:
                        entries.append((task.job, TaskRunner(task, array_nodes)))
                if entries:
                    handles.update(backend.submit_bulk(entries, **bulk_options))
            for task in [*tasks, finalizer]:
                if task.job.id in handles:
                    continue
                previous = read_task_result(task.job)
                if previous is not None and previous.status == JobStatus.COMPLETED:
                    continue
                backend = build_backend(parent.backend, task.config, options=backend_options)
                if task.job.id in active:
                    handles[task.job.id] = backend.restore_handle(task.job)
                    continue
                blocked = next(
                    (
                        d
                        for d in task.dependencies
                        if (r := read_task_result(d)) is not None
                        and r.status != JobStatus.COMPLETED
                    ),
                    None,
                )
                if task.require_success and blocked is not None:
                    persist_result(
                        task.job,
                        Result(
                            task.job.id,
                            task.job.tool_name,
                            JobStatus.FAILED,
                            extra={"blocked_by": blocked.id},
                        ),
                        registry_path=task.config.registry_path,
                    )
                    continue
                dependencies = tuple(handles[d.id] for d in task.dependencies if d.id in handles)
                try:
                    handles[task.job.id] = backend.submit_dependent(
                        task.job,
                        TaskRunner(task, effective_nodes),
                        dependencies,
                        require_success=task.require_success,
                    )
                except Exception as error:
                    state = read_state(task.job)
                    if state.get("phase") in {"submitting", "uncertain"}:
                        set_phase(task.job, "uncertain", error=str(error))
                        raise ExecutionUncertainError(
                            f"Submission acknowledgement uncertain for {task.job.id}; reconcile before resuming"
                        ) from error
                    persist_result(
                        task.job,
                        Result(
                            task.job.id,
                            task.job.tool_name,
                            JobStatus.FAILED,
                            extra={"submission_error": str(error)},
                        ),
                        registry_path=task.config.registry_path,
                    )
        if emit:
            emit(f"Submitted execution graph {parent.id}: {len(tasks)} child jobs")
    return parent


def cancel_task_graph(parent: Job, config: BaseConfig) -> None:
    """Stop the coordinator first, then cancel every remaining durable child handle."""
    with submission_lock(Path(parent.run_directory)):
        _reload(parent)
        paths = [
            str(parent.run_directory),
            *parent.metadata.get("child_run_directories", {}).values(),
        ]
        # Legacy coordinators declare child IDs without a directory map.
        for identifier in parent.metadata.get("child_job_ids", []):
            child = get_job(identifier, registry_path=config.registry_path)
            if child is not None and child.run_directory is not None:
                paths.append(str(child.run_directory))
        from .job_registry import get_job_tree

        paths.extend(
            str(child.run_directory)
            for child in get_job_tree(parent.id, registry_path=config.registry_path)
            if child.id != parent.id
        )
        cancelled_coordinators: set[str] = set()

        def already_finished(job: Job) -> bool:
            """Mirror a concurrent worker's outcome before returning to the caller."""
            # A coordinator can observe the cancellation marker and publish its own
            # terminal metadata before persist_result reaches the registry write.
            if job.status not in TERMINAL:
                result = read_task_result(job)
                if result is None or result.status not in TERMINAL:
                    return False
                if result.job_id != job.id:
                    raise ExecutionUncertainError(f"Result identity mismatch for {job.id}")
                job.status = result.status
            if job.id == parent.id:
                current = get_job(job.id, registry_path=config.registry_path)
                if current and current.status not in TERMINAL:
                    if current.metadata.get("attempt_id") not in {
                        None, job.metadata.get("attempt_id")
                    }:
                        raise ExecutionUncertainError(f"Execution attempt was superseded: {job.id}")
                    record_job(job, registry_path=config.registry_path)
                parent.status, parent.finished_at = job.status, job.finished_at
            if job.status == JobStatus.CANCELLED:
                cancelled_coordinators.add(job.id)
            return True

        # Stop enclosing handles before evaluating their synchronous inner tasks.
        for path in sorted(dict.fromkeys(paths), key=lambda value: len(Path(value).parts)):
            metadata = Path(path) / "metadata.json"
            if not metadata.exists():
                continue
            job = Job.from_metadata_dict(json.loads(metadata.read_text()))
            restore_handle(job)
            if already_finished(job):
                continue
            backend = build_backend(job.backend, config)
            if backend.restore_handle(job) is not None:
                backend.cancel_job(job)
            elif (
                job.backend == "local"
                and job.metadata.get("local_coordinator_job_id") in cancelled_coordinators
                and job.metadata.get("parent_job_id")
                == job.metadata.get("local_coordinator_job_id")
            ):
                # The verified coordinator handle owns this synchronous child.
                pass
            elif job.status == JobStatus.RUNNING or read_state(job).get("phase") in {
                "running",
                "submitting",
                "uncertain",
            }:
                raise RuntimeError(f"Cannot verify a cancellable process handle for {job.id}")
            # A worker may have published its outcome while the backend stopped it.
            latest = Job.from_metadata_dict(json.loads(metadata.read_text()))
            if latest.id != job.id or latest.run_directory != job.run_directory:
                raise ExecutionUncertainError(f"Execution identity changed: {job.id}")
            restore_handle(latest)
            if latest.metadata.get("attempt_id") != job.metadata.get("attempt_id"):
                raise ExecutionUncertainError(f"Execution attempt was superseded: {job.id}")
            job = latest
            if already_finished(job):
                continue
            if read_state(job):
                set_phase(job, "cancelled", status=JobStatus.CANCELLED.value)
            job.status, job.finished_at = JobStatus.CANCELLED, datetime.now(timezone.utc)
            job.save_metadata(metadata)
            record_job(job, registry_path=config.registry_path)
            cancelled_coordinators.add(job.id)
            if job.id == parent.id:
                parent.status, parent.finished_at = job.status, job.finished_at


def aggregate_repeat_results(
    parent: Job,
    children: list[Job],
    seeds: list[int],
    *,
    registry_path: Path | None,
    output_dir_name: str = "output",
    metrics: dict[str, Any] | None = None,
    persist: bool = True,
) -> Result:
    """Generic repeat result collection preserving the established manifest schema."""
    root = Path(parent.run_directory)
    directory = root / "results"
    directory.mkdir(parents=True, exist_ok=True)
    entries, outcomes, failed = [], [], []
    completed = 0
    for i, child in enumerate(children):
        result = read_task_result(child)
        status = result.status if result else child.status
        path = next(
            (
                Path(child.run_directory) / "results" / name
                for name in ("result_record.json", "results.json")
                if (Path(child.run_directory) / "results" / name).exists()
            ),
            None,
        )
        entries.append(
            {"replica_index": i, "job_id": child.id, "result_path": str(path) if path else ""}
        )
        outcomes.append(
            {
                "job_id": child.id,
                "seed": seeds[i],
                "status": status.value,
                "output_dir": str(Path(child.run_directory) / "results" / output_dir_name),
            }
        )
        if status == JobStatus.COMPLETED:
            completed += 1
        else:
            failed.append(child.id)
    manifest = directory / "replicas_manifest.json"
    atomic_write_json(manifest, entries)
    status = JobStatus.FAILED if failed else JobStatus.COMPLETED
    extra: dict[str, Any] = {"replica_results": outcomes}
    if failed:
        extra["failed_replicas"] = failed
    result = Result(
        parent.id,
        parent.tool_name,
        status,
        {**(metrics or {}), "repeats_total": len(children), "repeats_completed": completed},
        {"replicas_manifest": manifest},
        extra,
    )
    if persist:
        from .lifecycle import persist_result

        return persist_result(parent, result, registry_path=registry_path)
    return result
