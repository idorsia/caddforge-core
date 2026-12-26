"""Shared workflow submission and lifecycle helpers."""

from __future__ import annotations

import json
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

from caddforge.config import BaseConfig

from .artifacts import InputPort
from .backend import Backend
from .backends import LocalBackend
from .filesystem import atomic_write_json
from .job import Job
from .job_registry import record_job
from .result import Result
from .runtime_helpers import build_slurm_backend_from_config, normalize_registry_path
from .runtime_inputs import build_runtime_input_plan, wrap_runtime_inputs

EmitFn = Callable[[str], None]
_PREPARATION_RUNS_ROOT: ContextVar[Path | None] = ContextVar("preparation_runs_root", default=None)


@dataclass(frozen=True)
class BackendOptions:
    """Backend-specific options supplied by CLI or GUI callers."""

    slurm_partition: str | None = None
    slurm_time: str | None = None
    slurm_account: str | None = None
    slurm_nodes: int | None = None
    slurm_ntasks: int | None = None
    slurm_cpus_per_task: int | None = None
    slurm_setup: list[str] = field(default_factory=list)
    slurm_env_pack: Path | None = None
    slurm_wheelhouse: Path | None = None
    slurm_requirements: Path | None = None
    extra_sbatch_options: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ShellChildJobSpec:
    """Backend-neutral specification for a child shell-command job."""

    id: str
    tool_name: str
    run_directory: Path
    metadata: dict[str, Any]
    commands: list[str]


def default_run_directory(runs_root: Path | str, job_id: str) -> Path:
    """Return the standard dated run directory for a job id."""
    configured_root = _PREPARATION_RUNS_ROOT.get()
    if Path(runs_root) == Path("runs") and configured_root is not None:
        runs_root = configured_root
    date_prefix = datetime.now().astimezone().strftime("%Y-%m-%d")
    return Path(runs_root) / date_prefix / job_id


def persist_config(cfg: BaseConfig, run_dir: Path) -> Path:
    """Persist a workflow config to the canonical restart path."""
    config_path = run_dir / "config.json"
    atomic_write_json(config_path, cfg.model_dump(), default=str)
    return config_path


def resolve_existing_config_paths(cfg: BaseModel, *, base_dir: Path | None = None) -> None:
    """Resolve existing relative Path values in a config-like model in place.

    Slurm jobs execute from the run directory. Input paths that were relative
    to the submission directory must therefore be serialized as absolute paths.
    Only paths that already exist are resolved, so relative output locations can
    remain workflow-relative.
    """
    root = Path(base_dir or Path.cwd()).expanduser().resolve()

    def _resolve_value(value: Any) -> Any:
        if isinstance(value, Path):
            if value.is_absolute():
                return value
            candidate = (root / value).expanduser()
            if candidate.exists():
                return candidate.resolve()
            return value
        if isinstance(value, BaseModel):
            _resolve_model(value)
            return value
        if isinstance(value, list):
            return [_resolve_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(_resolve_value(item) for item in value)
        if isinstance(value, dict):
            return {key: _resolve_value(item) for key, item in value.items()}
        return value

    def _resolve_model(model: BaseModel) -> None:
        for field_name in type(model).model_fields:
            try:
                value = getattr(model, field_name)
            except AttributeError:
                continue
            resolved = _resolve_value(value)
            if resolved is not value:
                setattr(model, field_name, resolved)

    _resolve_model(cfg)


def _resolve_submission_paths(workflow, cfg: BaseConfig, submission_cwd: Path | None) -> None:
    """Resolve existing relative paths on the runtime config and workflow config."""
    base_dir = Path(submission_cwd or Path.cwd()).expanduser().resolve()
    resolve_existing_config_paths(cfg, base_dir=base_dir)
    workflow_cfg = getattr(workflow, "config", None)
    if isinstance(workflow_cfg, BaseModel) and workflow_cfg is not cfg:
        resolve_existing_config_paths(workflow_cfg, base_dir=base_dir)


def prepare_workflow_job(
    workflow,
    cfg: BaseConfig,
    *,
    backend_name: str,
    runs_root: Path | str = Path("runs"),
    job_name: str | None = None,
    submission_cwd: Path | None = None,
) -> Job:
    """Prepare and persist a job before backend submission."""
    _resolve_submission_paths(workflow, cfg, submission_cwd)
    token = _PREPARATION_RUNS_ROOT.set(Path(runs_root).expanduser().resolve())
    try:
        job = workflow.prepare_job()
    finally:
        _PREPARATION_RUNS_ROOT.reset(token)
    job.backend = backend_name
    runs_root_path = Path(runs_root)
    if cfg.run_directory is None and runs_root_path != Path("runs"):
        run_dir = default_run_directory(runs_root_path, job.id)
    else:
        run_dir = (
            Path(job.run_directory)
            if job.run_directory
            else default_run_directory(runs_root_path, job.id)
        )
    run_dir = run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    job.run_directory = run_dir

    metadata = job.metadata if isinstance(job.metadata, dict) else {}
    metadata["backend"] = backend_name
    metadata["submission_cwd"] = str(Path(submission_cwd or Path.cwd()).resolve())
    metadata["export_results"] = bool(getattr(cfg, "export_results", False))
    if cfg.distribution.enabled:
        metadata["distribution_requested"] = True
    from .reporting import reporting_settings
    metadata["reporting"] = reporting_settings(cfg)
    resolved_job_name = job_name or getattr(cfg, "job_name", None)
    if resolved_job_name:
        metadata["job_name"] = str(resolved_job_name)
    job.metadata = metadata

    persist_config(cfg, run_dir)
    job.save_metadata(run_dir / "metadata.json")
    record_job(job, registry_path=cfg.registry_path)
    return job


def build_backend(
    backend_name: str,
    cfg: BaseConfig,
    *,
    options: BackendOptions | None = None,
    local_async: bool = False,
) -> Backend:
    """Create a backend instance from normalized runtime config."""
    opts = options or BackendOptions()
    if backend_name == "slurm":
        cfg_for_backend = cfg.model_copy(deep=True)
        setup_commands = opts.slurm_setup or getattr(cfg, "slurm_setup_commands", []) or []
        env_pack = opts.slurm_env_pack or getattr(cfg, "slurm_env_pack_path", None)
        wheelhouse = opts.slurm_wheelhouse or getattr(cfg, "slurm_wheelhouse_path", None)
        requirements = opts.slurm_requirements or getattr(cfg, "slurm_requirements_path", None)
        if setup_commands and (env_pack or wheelhouse or requirements):
            raise ValueError(
                "slurm_setup is mutually exclusive with slurm_env_pack or wheelhouse/requirements."
            )
        if env_pack and (wheelhouse or requirements):
            raise ValueError("slurm_env_pack is mutually exclusive with wheelhouse/requirements.")
        if (wheelhouse is None) ^ (requirements is None):
            raise ValueError("slurm_wheelhouse and slurm_requirements must be provided together.")

        cfg_for_backend.slurm_partition = opts.slurm_partition or getattr(
            cfg, "slurm_partition", None
        )
        cfg_for_backend.slurm_time = opts.slurm_time or getattr(cfg, "slurm_time", None)
        cfg_for_backend.slurm_account = opts.slurm_account or getattr(cfg, "slurm_account", None)
        cfg_for_backend.slurm_nodes = (
            opts.slurm_nodes if opts.slurm_nodes is not None else getattr(cfg, "slurm_nodes", 1)
        )
        cfg_for_backend.slurm_ntasks = (
            opts.slurm_ntasks if opts.slurm_ntasks is not None else getattr(cfg, "slurm_ntasks", 1)
        )
        cfg_for_backend.slurm_cpus_per_task = (
            opts.slurm_cpus_per_task
            if opts.slurm_cpus_per_task is not None
            else getattr(cfg, "slurm_cpus_per_task", 1)
        )
        cfg_for_backend.sbatch_options = [
            *list(opts.extra_sbatch_options),
            *(getattr(cfg, "sbatch_options", []) or []),
        ]
        if env_pack:
            cfg_for_backend.slurm_env_pack_path = Path(env_pack)
            cfg_for_backend.slurm_wheelhouse_path = None
            cfg_for_backend.slurm_requirements_path = None
            cfg_for_backend.slurm_setup_commands = []
        elif wheelhouse and requirements:
            cfg_for_backend.slurm_env_pack_path = None
            cfg_for_backend.slurm_wheelhouse_path = Path(wheelhouse)
            cfg_for_backend.slurm_requirements_path = Path(requirements)
            cfg_for_backend.slurm_setup_commands = []
        else:
            cfg_for_backend.slurm_setup_commands = list(setup_commands)
            cfg_for_backend.slurm_env_pack_path = None
            cfg_for_backend.slurm_wheelhouse_path = None
            cfg_for_backend.slurm_requirements_path = None

        normalize_registry_path(cfg_for_backend)
        return build_slurm_backend_from_config(
            cfg_for_backend,
            runs_root=cfg_for_backend.run_directory or Path("runs"),
        )

    return LocalBackend(
        runs_root=cfg.run_directory or Path("runs"),
        async_mode=local_async,
        registry_path=cfg.registry_path,
    )


def reconcile_terminal_execution(
    job: Job, backend: Backend, *, repair_cancelled_attempt: bool = False
) -> bool | None:
    """Check whether a terminal job's native execution has actually stopped.

    Cancellation acknowledgement is not proof of worker exit. Return None when
    there is no native handle, False for active/unobservable execution and True
    only for a terminal backend observation. Clear stale uncertainty only with
    that proof. Explicit status refresh may close an old cancelled attempt after
    verification, retaining its earlier phase/status as reconciliation evidence.
    Preview/deletion callers leave attempt files untouched. Scientific results
    are never fabricated or modified. Callers persist the updated job metadata.
    """
    from .execution_state import TERMINAL, read_state, set_phase, submission_lock
    from .job import JobStatus

    repair = (
        repair_cancelled_attempt
        and job.status == JobStatus.CANCELLED
        and job.run_directory is not None
    )
    lock = submission_lock(Path(job.run_directory)) if repair else nullcontext()
    with lock:
        if backend.restore_handle(job) is None:
            return None
        try:
            observed = backend.observe_status(job)
        except (OSError, RuntimeError):
            observed = None
        if observed is None or observed not in TERMINAL:
            job.metadata["execution_uncertain"] = True
            return False
        state = read_state(job)
        if repair and state and state.get("phase") not in {"cancelled", "terminal"}:
            set_phase(
                job,
                "cancelled",
                status=JobStatus.CANCELLED.value,
                stop_verification={
                    "previous_phase": state.get("phase"),
                    "previous_status": state.get("status"),
                    "backend_status": observed.value,
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                },
            )
        job.metadata.pop("execution_uncertain", None)
        return True


def load_result_for_job(job: Job) -> Result | None:
    """Load the canonical result for a job if it exists."""
    if not job.run_directory:
        return None
    from .execution_state import read_state

    state = read_state(job)
    if state and state.get("phase") != "terminal":
        return None
    results_dir = Path(job.run_directory) / "results"
    for filename in ("result_record.json", "results.json"):
        result_path = results_dir / filename
        if result_path.exists():
            result = Result.from_dict(json.loads(result_path.read_text(encoding="utf-8")))
            if state and result.extra.get("execution_attempt") != state.get("attempt_id"):
                return None
            return result
    return None


def prepare_runtime_callable(
    run_callable,
    cfg: BaseConfig,
    input_ports: tuple[InputPort, ...],
    *,
    backend_name: str,
    slurm_nodes: int | None = None,
):
    """Apply declared runtime input handling to a workflow callable."""
    runtime_plan = build_runtime_input_plan(cfg, input_ports)
    effective_nodes = int(
        slurm_nodes if slurm_nodes is not None else getattr(cfg, "slurm_nodes", 1)
    )
    staging_mode = (
        "shared"
        if backend_name == "slurm" and effective_nodes > 1
        else "node_local" if backend_name == "slurm" else "local"
    )
    return wrap_runtime_inputs(run_callable, runtime_plan, staging_mode=staging_mode)


def submit_workflow(
    workflow,
    cfg: BaseConfig,
    *,
    backend_name: str,
    runs_root: Path | str = Path("runs"),
    registry_path: Path | None = None,
    job_name: str | None = None,
    submission_cwd: Path | None = None,
    local_async: bool = False,
    backend_options: BackendOptions | None = None,
    emit: EmitFn | None = None,
    prepared_job_callback: Callable[[Job], None] | None = None,
    input_ports: tuple[InputPort, ...] = (),
    defer_submission: bool = False,
    prepared_job_committed: Callable[[Job], None] | None = None,
) -> Job:
    """Prepare a workflow job and submit it through the selected backend."""
    if registry_path is not None:
        cfg.registry_path = Path(registry_path).expanduser().resolve()
    normalize_registry_path(cfg)
    normalize = getattr(workflow, "normalize_submission", None)
    if callable(normalize):
        normalize(submission_cwd=submission_cwd, backend_options=backend_options)
        backend_name = cfg.backend
        backend_options = None  # Pipeline options describe science, not its coordinator.
    if cfg.distribution.enabled:
        from .distribution import resolve_contract
        resolve_contract(workflow, cfg)
    job = prepare_workflow_job(
        workflow,
        cfg,
        backend_name=backend_name,
        runs_root=runs_root,
        job_name=job_name,
        submission_cwd=submission_cwd,
    )
    if prepared_job_callback is not None or prepared_job_committed is not None:
        try:
            if prepared_job_callback is not None:
                prepared_job_callback(job)
            persist_config(cfg, Path(job.run_directory))
            job.save_metadata(Path(job.run_directory) / "metadata.json")
            record_job(job, registry_path=cfg.registry_path)
            if prepared_job_committed is not None:
                prepared_job_committed(job)
        except Exception as error:
            from .lifecycle import JobPreparationError, persist_preparation_failure

            persist_preparation_failure(job, error, registry_path=cfg.registry_path)
            raise JobPreparationError(job, error) from error

    if defer_submission and cfg.backend == "slurm" and (
        cfg.distribution.enabled or getattr(workflow, "defer_slurm_submission", False)
    ):
        from .submission_operation import defer_workflow_submission
        return defer_workflow_submission(
            workflow, cfg, job, backend_options=backend_options,
            submission_cwd=submission_cwd, input_ports=input_ports,
        )
    return submit_prepared_workflow_job(
        workflow,
        cfg,
        job,
        backend_name=backend_name,
        local_async=local_async,
        backend_options=backend_options,
        emit=emit,
        submission_cwd=submission_cwd,
        input_ports=input_ports,
    )


def prepare_callable_job(
    job: Job,
    cfg: BaseConfig,
    *,
    backend_name: str,
    submission_cwd: Path | None = None,
) -> None:
    """Apply the shared preparation contract to an already identified callable job."""
    normalize_registry_path(cfg)
    resolve_existing_config_paths(cfg, base_dir=submission_cwd)
    if job.run_directory is None:
        job.run_directory = default_run_directory(cfg.run_directory or Path("runs"), job.id)
    job.run_directory = Path(job.run_directory).expanduser().resolve()
    job.run_directory.mkdir(parents=True, exist_ok=True)
    job.backend = backend_name
    job.metadata.setdefault("backend", backend_name)
    job.metadata.setdefault("submission_cwd", str(Path(submission_cwd or Path.cwd()).resolve()))
    job.metadata["export_results"] = bool(getattr(cfg, "export_results", False))
    from .reporting import reporting_settings
    job.metadata["reporting"] = reporting_settings(cfg)
    persist_config(cfg, job.run_directory)
    job.save_metadata(job.run_directory / "metadata.json")
    record_job(job, registry_path=cfg.registry_path)


def submit_prepared_workflow_job(
    workflow,
    cfg: BaseConfig,
    job: Job,
    *,
    backend_name: str,
    local_async: bool = False,
    backend_options: BackendOptions | None = None,
    emit: EmitFn | None = None,
    submission_cwd: Path | None = None,
    input_ports: tuple[InputPort, ...] = (),
) -> Job:
    """Persist and submit an already prepared job through the selected backend."""
    _resolve_submission_paths(workflow, cfg, submission_cwd)
    prepare_callable_job(job, cfg, backend_name=backend_name, submission_cwd=submission_cwd)

    if cfg.distribution.enabled:
        from .distribution import coordinator, submit_distribution
        if job.metadata.get("distribution_stage") or backend_name == "slurm":
            job.metadata["distribution_stage"] = True
            job.backend = backend_name
            return submit_distribution(workflow, cfg, job, backend_options=backend_options,
                                       local_async=local_async, emit=emit)
        workflow, cfg = coordinator(workflow, cfg, job)
        cfg.backend_options = backend_options
        backend_name = "local"
        input_ports = ()
        prepare_callable_job(job, cfg, backend_name=backend_name, submission_cwd=submission_cwd)

    if emit is not None:
        emit(f"Job created: {job.id} (run dir: {job.run_directory})")
        emit(f"Monitor progress: caddforge logs {job.id} --follow")

    legacy_submit = getattr(workflow, "submit_prepared_job", None)
    if callable(legacy_submit):
        submit_kwargs = {
            "emit": emit,
            "submission_cwd": submission_cwd,
            "local_async": local_async,
            "backend_options": backend_options,
        }
        if input_ports:
            submit_kwargs["runtime_input_ports"] = input_ports
        return legacy_submit(job, **submit_kwargs)

    backend = build_backend(
        backend_name,
        cfg,
        options=backend_options,
        local_async=local_async,
    )
    run_callable = workflow.run
    submission_callable = getattr(workflow, "run_submission_job", None)
    if backend_name != "local" and callable(submission_callable):
        run_callable = submission_callable
    slurm_nodes = (
        backend_options.slurm_nodes
        if backend_options is not None and backend_options.slurm_nodes is not None
        else getattr(cfg, "slurm_nodes", 1)
    )
    run_callable = prepare_runtime_callable(
        run_callable,
        cfg,
        input_ports,
        backend_name=backend_name,
        slurm_nodes=slurm_nodes,
    )
    handle = backend.submit(job, run_callable)

    if emit is not None:
        if backend_name == "slurm":
            slurm_id = getattr(handle, "slurm_job_id", None)
            emit(f"Submitted to Slurm as job {slurm_id}")
            emit("Use `caddforge status` and `caddforge logs` to track progress.")
        elif local_async:
            emit("Submitted to local backend in background mode.")
            emit("Use `caddforge status` and `caddforge logs` to track progress.")
        else:
            result = load_result_for_job(job)
            if result is not None:
                emit(f"Job completed with status {result.status.value}")
                emit(f"Results: {json.dumps(result.to_dict(), indent=2)}")
    return job


def submit_shell_child_jobs(
    parent_job: Job,
    cfg: BaseConfig,
    specs: list[ShellChildJobSpec],
    *,
    backend_options: BackendOptions | None = None,
) -> list[Job]:
    """Submit child shell jobs through the parent's backend."""
    backend = build_backend(parent_job.backend, cfg, options=backend_options)
    child_jobs: list[Job] = []
    for spec in specs:
        child_job = Job(
            id=spec.id,
            tool_name=spec.tool_name,
            backend=parent_job.backend,
            run_directory=spec.run_directory,
            metadata=dict(spec.metadata),
        )
        handle = backend.submit_shell_commands(child_job, spec.commands)
        backend_job_id = getattr(handle, "slurm_job_id", None) or getattr(handle, "pid", None)
        if backend_job_id is not None:
            child_job.metadata["backend_job_id"] = backend_job_id
            if hasattr(handle, "slurm_job_id"):
                child_job.metadata["slurm_job_id"] = backend_job_id
        child_job.save_metadata(spec.run_directory / "metadata.json")
        record_job(child_job, registry_path=cfg.registry_path)
        child_jobs.append(child_job)
    parent_job.metadata.setdefault("child_run_directories", {}).update(
        {child.id: str(child.run_directory) for child in child_jobs}
    )
    return child_jobs


@dataclass(frozen=True)
class CallableChildJobSpec:
    """Backend-neutral independent child using the ordinary callable worker lifecycle."""

    id: str
    tool_name: str
    run_directory: Path
    metadata: dict[str, Any]
    run: Callable


def submit_callable_child_jobs(
    parent_job: Job,
    cfg: BaseConfig,
    specs: list[CallableChildJobSpec],
    *,
    backend_options: BackendOptions | None = None,
) -> list[Job]:
    """Submit every independent worker without a scheduler-side scientific monitor."""
    backend = build_backend(parent_job.backend, cfg, options=backend_options)
    children = []
    for spec in specs:
        child = Job(
            id=spec.id,
            tool_name=spec.tool_name,
            backend=parent_job.backend,
            run_directory=spec.run_directory,
            metadata={**spec.metadata, "parent_job_id": parent_job.id},
        )
        child_cfg = cfg.model_copy(deep=True, update={"run_directory": spec.run_directory})
        prepare_callable_job(child, child_cfg, backend_name=parent_job.backend)
        # Publish the tree before launching a potentially long-running local child.
        parent_job.metadata.setdefault("child_run_directories", {})[child.id] = str(
            child.run_directory
        )
        identifiers = parent_job.metadata.setdefault("child_job_ids", [])
        if child.id not in identifiers:
            identifiers.append(child.id)
        parent_job.save_metadata(Path(parent_job.run_directory) / "metadata.json")
        record_job(parent_job, registry_path=cfg.registry_path)
        handle = backend.submit(child, spec.run)
        identifier = getattr(handle, "slurm_job_id", None) or getattr(handle, "pid", None)
        if identifier is not None:
            child.metadata["backend_job_id"] = identifier
            if hasattr(handle, "slurm_job_id"):
                child.metadata["slurm_job_id"] = identifier
        child.save_metadata(spec.run_directory / "metadata.json")
        record_job(child, registry_path=cfg.registry_path)
        children.append(child)
    parent_job.metadata.setdefault("child_run_directories", {}).update(
        {child.id: str(child.run_directory) for child in children}
    )
    return children
