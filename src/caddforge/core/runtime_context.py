"""Backend-neutral runtime context passed to workflows."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable

from .job import Job
from .result import Result
from .filesystem import atomic_write_json


@dataclass
class _ScratchState:
    cleanup_requested: bool = False


@dataclass(frozen=True)
class RuntimeContext:
    """Execution details supplied by a backend without exposing backend identity."""

    run_dir: Path
    results_dir: Path
    stdout_path: Path
    stderr_path: Path
    scratch_dir: Path
    cpus_per_task: int = 1
    allocated_runtime: bool = False
    submission_cwd: Path | None = None
    environment: dict[str, str] = field(default_factory=dict)
    managed_execution: bool = False
    _scratch_state: _ScratchState = field(default_factory=_ScratchState, repr=False, compare=False)

    def scratch_subdir(self, name: str) -> Path:
        """Return a backend-provided scratch subdirectory for this job."""
        return self.scratch_dir / name

    def retain_scratch(self, reason: str) -> None:
        """Protect allocated scratch until its outer execution is safely persisted."""
        self._scratch_state.cleanup_requested = False
        if self.allocated_runtime:
            atomic_write_json(
                self.scratch_dir / ".caddforge-retain",
                {
                    "run_directory": str(self.run_dir),
                    "reason": reason,
                },
            )

    def request_scratch_cleanup(self) -> None:
        """Declare tool output persistence complete; managed workers defer release."""
        self._scratch_state.cleanup_requested = True
        if not self.managed_execution:
            self.finish_persistence()

    def finish_persistence(self) -> None:
        """Release scratch protection after all framework persistence succeeds."""
        if self.allocated_runtime and self._scratch_state.cleanup_requested:
            (self.scratch_dir / ".caddforge-retain").unlink(missing_ok=True)


def context_from_job(
    job: Job,
    *,
    allocated_runtime: bool | None = None,
    scratch_dir: Path | None = None,
    cpus_per_task: int | None = None,
    environment: dict[str, str] | None = None,
) -> RuntimeContext:
    """Build a default runtime context for a job."""
    run_dir = Path(job.run_directory or Path.cwd()).resolve()
    env = dict(environment or os.environ)
    if allocated_runtime is None:
        allocated_runtime = bool(
            env.get("CADD_FORGE_SCRATCH_DIR") or env.get("SLURM_JOB_ID") or env.get("SLURM_TMPDIR")
        )
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    if scratch_dir is None and allocated_runtime:
        scratch_raw = (
            env.get("CADD_FORGE_SCRATCH_DIR") or env.get("SLURM_TMPDIR") or env.get("TMPDIR")
        )
        if scratch_raw:
            scratch_dir = Path(scratch_raw)
        else:
            executable = Path(sys.executable).resolve()
            if executable.parent.name == "bin" and executable.parent.parent.name == "caddforge_env":
                scratch_dir = executable.parent.parent.parent
            else:
                scratch_dir = Path(tempfile.gettempdir())
    resolved_scratch = Path(scratch_dir or run_dir).expanduser().resolve()
    resolved_scratch.mkdir(parents=True, exist_ok=True)
    if cpus_per_task is None:
        try:
            cpus_per_task = int(env.get("SLURM_CPUS_PER_TASK") or "") if allocated_runtime else 0
        except ValueError:
            cpus_per_task = 0
        if cpus_per_task <= 0:
            cpus_per_task = max(1, os.cpu_count() or 1)
    submission_cwd = None
    if isinstance(job.metadata, dict) and job.metadata.get("submission_cwd"):
        submission_cwd = Path(str(job.metadata["submission_cwd"])).expanduser().resolve()
    return RuntimeContext(
        run_dir=run_dir,
        results_dir=results_dir,
        stdout_path=run_dir / "stdout.log",
        stderr_path=run_dir / "stderr.log",
        scratch_dir=resolved_scratch,
        cpus_per_task=max(1, int(cpus_per_task)),
        allocated_runtime=allocated_runtime,
        submission_cwd=submission_cwd,
        environment=env,
    )


def local_runtime_context(job: Job) -> RuntimeContext:
    """Build the runtime context for local execution."""
    return context_from_job(job, allocated_runtime=False, scratch_dir=job.run_directory)


def allocated_runtime_context(job: Job) -> RuntimeContext:
    """Build a runtime context from an allocated batch/cluster environment."""
    env = dict(os.environ)
    scratch_raw = env.get("SLURM_TMPDIR") or env.get("TMPDIR") or tempfile.gettempdir()
    cpus_raw = env.get("SLURM_CPUS_PER_TASK")
    try:
        cpus = int(cpus_raw) if cpus_raw else 1
    except ValueError:
        cpus = 1
    return context_from_job(
        job,
        allocated_runtime=True,
        scratch_dir=Path(scratch_raw),
        cpus_per_task=max(1, cpus),
        environment=env,
    )


def invoke_workflow_callable(
    run_callable: Callable[..., Result],
    job: Job,
    context: RuntimeContext,
) -> Result:
    """Call a workflow run function with context when the callable accepts it."""
    try:
        signature = inspect.signature(run_callable)
    except (TypeError, ValueError):
        return run_callable(job, context)

    params = list(signature.parameters.values())
    accepts_context = any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in params)
    accepts_context = accepts_context or any(param.name == "context" for param in params)
    positional_params = [
        param
        for param in params
        if param.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    accepts_context = accepts_context or len(positional_params) >= 2
    if accepts_context:
        return run_callable(job, context)
    return run_callable(job)


def invoke_with_optional_context(
    callable_obj: Callable[..., Any], *args: Any, context: RuntimeContext
) -> Any:
    """Call a helper with context when its signature accepts it."""
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return callable_obj(*args, context)
    params = list(signature.parameters.values())
    accepts_context = any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in params)
    accepts_context = accepts_context or any(param.name == "context" for param in params)
    positional_params = [
        param
        for param in params
        if param.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    accepts_context = accepts_context or len(positional_params) > len(args)
    if accepts_context:
        return callable_obj(*args, context)
    return callable_obj(*args)
