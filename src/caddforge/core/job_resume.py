"""Reusable, reviewed continuation of registered executions and execution graphs.

Plugins supply scientific checkpoint policy. Core owns stopped-execution checks,
attempt guards, locking and durable acknowledgement. This module imports no tools.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from caddforge.config import BaseConfig

from .execution_state import ExecutionUncertainError, read_state, restore_handle, submission_lock
from .filesystem import atomic_write_json
from .job import Job, JobStatus

_GUARD: ContextVar[Callable[[], None] | None] = ContextVar("resume_guard", default=None)
_TERMINAL = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}


@dataclass(frozen=True)
class ResumeTask:
    """One plugin-reviewed recovery action; journal hashes bind the review."""

    job_id: str
    label: str
    action: str
    checkpoint: str | None = None
    advancement: str | None = None
    evidence: str | None = None
    warnings: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolResumeSpec:
    """Optional capability for existing tools; flat jobs and graphs share core policy."""

    inspect: Callable[[Job, BaseConfig], list[ResumeTask]] = field(repr=False)
    prepare_config: Callable[[Job, BaseConfig], BaseConfig] = field(repr=False)
    execution_graph: bool = False
    coordinator_only: bool = False


@dataclass(frozen=True)
class ResumePlan:
    job_id: str
    eligible: bool
    fingerprint: str
    tasks: tuple[ResumeTask, ...]
    blockers: tuple[str, ...]
    compute: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_resume_guard() -> None:
    """Called inside the execution graph's existing submission lock."""
    callback = _GUARD.get()
    if callback is not None:
        callback()


def _registered_job(job: Job, registry_path: Path, runs_root: Path) -> Job:
    """Resolve the owned registry entry before reading its resume intents."""
    from .job_registry import get_job

    current = get_job(job.id, registry_path=registry_path)
    if current is None or current.run_directory is None:
        raise LookupError("Job is unavailable or has been deleted")
    root = Path(current.run_directory).resolve()
    if not root.is_relative_to(runs_root.resolve()) or root == runs_root.resolve():
        raise ValueError("Resume source is outside the workspace")
    return current


def _inputs(current: Job, registry_path: Path):
    from caddforge.plugins import get_tool

    from .job_registry import get_job_tree
    from .job_restart import load_recorded_config

    root = Path(current.run_directory).resolve()
    tool = get_tool(current.metadata.get("section", ""), current.tool_name)
    spec = getattr(tool.plugin, "resume_spec", None)
    if (current.metadata.get("distribution_stage") or current.metadata.get("distribution_requested")) and (Path(current.run_directory) / "distribution-plan.json").is_file():
        from .distribution import resume_spec
        spec = resume_spec()
    if spec is None:
        raise ValueError("This tool does not expose checkpoint resume")
    jobs = get_job_tree(current.id, registry_path=registry_path)
    if not jobs:
        raise LookupError("The execution family is unavailable")
    identifiers = {j.id for j in jobs}
    for item in jobs:
        directory = Path(item.run_directory).resolve()
        if not directory.is_relative_to(root):
            raise ValueError("Resume child escapes its workflow")
        path = directory / "metadata.json"
        if path.is_symlink() or path.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("Job metadata exceeds the resume inspection budget")
        latest = Job.from_metadata_dict(json.loads(path.read_text()))
        if latest.id != item.id or (
            item.id != current.id and latest.metadata.get("parent_job_id") not in identifiers
        ):
            raise ValueError("Cannot verify resume family ownership")
        item.status, item.metadata = latest.status, latest.metadata
        state = read_state(item)
        if state.get("attempt_id"):
            item.metadata["attempt_id"] = state["attempt_id"]
        restore_handle(item)
        if item.id == current.id:
            current = item
    directories = {item.id: Path(item.run_directory).resolve() for item in jobs}
    for item in jobs:
        declared = set(item.metadata.get("child_job_ids", ()))
        declared.update(item.metadata.get("child_run_directories", {}))
        if declared - identifiers:
            raise ValueError(
                "Declared recovery jobs are missing from the registry; reconcile the workflow"
            )
        for identifier, raw in item.metadata.get("child_run_directories", {}).items():
            if Path(raw).resolve() != directories[identifier]:
                raise ValueError("Declared recovery directory differs from registered ownership")
    cfg = load_recorded_config(current, tool.config_cls)
    cfg.registry_path = registry_path.resolve()
    cfg.run_directory = root
    cfg.backend = current.backend
    return current, jobs, cfg, spec, tool


def _prepare_config(spec: ToolResumeSpec, job: Job, config: BaseConfig) -> BaseConfig:
    before = {
        k: v for k, v in config.model_dump(mode="json").items() if k in BaseConfig.model_fields
    }
    prepared = spec.prepare_config(job, config)
    after = {
        k: v for k, v in prepared.model_dump(mode="json").items() if k in BaseConfig.model_fields
    }
    if before != after:
        raise ValueError("Resume policy must preserve the reviewed backend and compute settings")
    return prepared


def plan_job_resume(job: Job, *, registry_path: Path, runs_root: Path,
                    owner_job_id: str | None = None) -> ResumePlan:
    """Inspect bounded records and native handles; never execute scientific work."""
    from .execution import build_backend

    current = _registered_job(job, registry_path, runs_root)
    current, jobs, cfg, spec, _ = _inputs(current, registry_path)
    blockers = []
    versions = []
    if owner_job_id is not None:
        from .job_registry import get_job
        owner = get_job(owner_job_id, registry_path=registry_path)
        if owner is None or current.metadata.get("parent_job_id") != owner.id or not Path(current.run_directory).resolve().is_relative_to(Path(owner.run_directory).resolve()):
            raise ValueError("Cannot verify owned resume stage")
    if current.metadata.get("parent_job_id") and owner_job_id is None:
        blockers.append("Resume from the parent workflow")
    if current.status == JobStatus.COMPLETED:
        blockers.append("This workflow is already complete")
    backends = {name: build_backend(name, cfg) for name in {j.backend for j in jobs}}
    observations = {}
    for name, backend in backends.items():
        group = [j for j in jobs if j.backend == name]
        if callable(getattr(backend, "observe_statuses", None)):
            observations.update(backend.observe_statuses(group))
        else:
            observations.update(
                {
                    j.id: backend.observe_status(j)
                    for j in group
                    if backend.restore_handle(j) is not None
                }
            )
    for item in jobs:
        state = read_state(item)
        phase = state.get("phase")
        observed = observations.get(item.id)
        # Reattaching a coordinator can monitor genuinely active children.
        # A child publishing or holding a terminal outcome must exit before
        # the coordinator can review reuse or retry of that outcome.
        monitoring = (
            spec.coordinator_only
            and item.id != current.id
            and observed in {JobStatus.PENDING, JobStatus.RUNNING}
            and item.status not in _TERMINAL
            and phase not in {"publishing", "terminal", "cancelled", "rejected"}
        )
        versions.append((item.id, state.get("attempt_id"),
                         "active" if monitoring else phase,
                         "active" if monitoring else item.status.value))
        if (Path(item.run_directory) / "maintenance_cancelled.json").exists():
            blockers.append(f"Maintenance was cancelled by deletion: {item.id}")
        backend = backends[item.backend]
        handle = backend.restore_handle(item)
        if handle is not None:
            if observed not in _TERMINAL and not monitoring:
                blockers.append(
                    f"Execution of {item.id} is active or uncertain; reconcile before resuming"
                )
        elif item.status not in _TERMINAL and phase != "prepared":
            blockers.append(f"Execution of {item.id} has no confirmed stopped handle")
        elif phase in {"submitting", "running", "publishing", "uncertain"}:
            blockers.append(f"Execution of {item.id} is uncertain; reconcile before resuming")
    tasks = tuple(spec.inspect(current, cfg))
    if any(task.job_id not in {item.id for item in jobs} for task in tasks):
        raise ValueError("Recovery actions reference an unverified job")
    blockers.extend(reason for task in tasks for reason in task.blockers)
    prepared = _prepare_config(spec, current, cfg.model_copy(deep=True))
    compute = {
        k: v
        for k, v in cfg.model_dump(mode="json").items()
        if k in BaseConfig.model_fields and k not in {"registry_path", "run_directory"}
    }
    if spec.coordinator_only and hasattr(cfg, "pipeline"):
        compute["stages"] = {stage.id: {k: v for k, v in (stage.config or {}).items()
            if k in BaseConfig.model_fields and k not in {"run_directory", "registry_path"}}
            for stage in cfg.pipeline.stages if isinstance(stage.config, dict)}
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "job_id": current.id,
                "versions": sorted(versions),
                "tasks": [asdict(t) for t in tasks],
                "config": prepared.model_dump(mode="json"),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return ResumePlan(
        current.id, not blockers, fingerprint, tasks, tuple(dict.fromkeys(blockers)), compute
    )


def resume_recorded_job(
    job: Job,
    *,
    registry_path: Path,
    runs_root: Path,
    idempotency_key: str,
    expected_fingerprint: str,
    local_async: bool = True,
    owner_job_id: str | None = None,
) -> Job:
    """Resume exactly once, binding an intent to reviewed execution evidence."""
    from .execution import submit_prepared_workflow_job
    from .job_registry import get_job

    if not 16 <= len(idempotency_key) <= 200:
        raise ValueError("Resume requires an idempotency key of 16..200 characters")
    current = _registered_job(job, registry_path, runs_root)
    root = Path(current.run_directory)
    with submission_lock(root, lock_name=".resume.lock"):
        intent = (
            root
            / ".resume-intents"
            / (hashlib.sha256(idempotency_key.encode()).hexdigest() + ".json")
        )
        record = json.loads(intent.read_text()) if intent.exists() else {}
        if record.get("job_id", current.id) != current.id:
            raise ValueError("Resume key belongs to a different job")
        if record and record.get("fingerprint") != expected_fingerprint:
            raise ValueError("Resume key belongs to a different review")
        if record.get("phase") == "submitted":
            return get_job(current.id, registry_path=registry_path) or current
        if record.get("phase") in {"submitting", "uncertain"}:
            raise ExecutionUncertainError(
                "Previous resume acknowledgement is uncertain; reconcile before retrying"
            )
        # A submitted attempt may already be declaring new children. Only a
        # new submission needs a consistent snapshot of the execution family.
        current, _, cfg, spec, tool = _inputs(current, registry_path)
        checked = False

        def guard() -> None:
            nonlocal checked
            plan = plan_job_resume(current, registry_path=registry_path, runs_root=runs_root, owner_job_id=owner_job_id)
            if not plan.eligible:
                raise ValueError("; ".join(plan.blockers))
            if plan.fingerprint != expected_fingerprint:
                raise ValueError("Resume plan changed; review the current plan again")
            record.update(fingerprint=expected_fingerprint, phase="submitting", job_id=current.id)
            atomic_write_json(intent, record)
            checked = True

        # Validate before preparation too. Graph submission repeats this guard
        # under its own lock before changing any execution attempts.
        plan = plan_job_resume(current, registry_path=registry_path, runs_root=runs_root, owner_job_id=owner_job_id)
        if not plan.eligible or plan.fingerprint != expected_fingerprint:
            raise ValueError("; ".join(plan.blockers) or "Resume plan changed; review again")
        record.update(fingerprint=expected_fingerprint, phase="preparing", job_id=current.id)
        atomic_write_json(intent, record)
        cfg = _prepare_config(spec, current, cfg)
        workflow = tool.workflow_cls(cfg)
        token = _GUARD.set(guard if spec.execution_graph else None)
        try:
            if spec.execution_graph:
                prepared = current if current.metadata.get("distribution_stage") else workflow.prepare_job()
                if prepared.id != current.id:
                    raise ValueError("Resume must retain the original job identity")
                resumed = submit_prepared_workflow_job(
                    workflow,
                    workflow.config,
                    prepared,
                    backend_name=cfg.backend if spec.coordinator_only else current.backend,
                    local_async=local_async,
                    input_ports=tuple(getattr(tool.plugin, "input_ports", ())),
                )
                if not checked:
                    raise ExecutionUncertainError(
                        "Tool did not execute the shared graph resume guard"
                    )
            else:
                with submission_lock(root):
                    guard()
                    from .execution_state import begin_attempt

                    begin_attempt(current)
                    resumed = submit_prepared_workflow_job(
                        workflow,
                        cfg,
                        current,
                        backend_name=cfg.backend if spec.coordinator_only else current.backend,
                        local_async=local_async,
                        input_ports=tuple(getattr(tool.plugin, "input_ports", ())),
                    )
            record.update(phase="submitted", attempt_id=resumed.metadata.get("attempt_id"))
            atomic_write_json(intent, record)
            return resumed
        except Exception as error:
            record.update(phase="uncertain" if checked else "preparation_failed", error=str(error))
            atomic_write_json(intent, record)
            raise
        finally:
            _GUARD.reset(token)
