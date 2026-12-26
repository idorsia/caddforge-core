"""Typer-based CLI for CADDForge."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import shutil
import time
from pathlib import Path
from typing import Annotated, Callable, List, Optional

from pydantic import BaseModel as PydanticModel
import typer
import yaml

from caddforge.cli.extensions import register_cli_commands
from caddforge.config import BaseConfig
from caddforge.core.backends import SlurmBackend
from caddforge.core.backends.slurm import SlurmJobHandle
from caddforge.core.execution import (
    BackendOptions,
    build_backend as build_backend_shared,
    persist_config as persist_config_shared,
    submit_workflow,
)
from caddforge.core.env_pack import create_env_pack
from caddforge.core.job_registry import DEFAULT_REGISTRY_PATH, record_job
from caddforge.core.status_refresh import refresh_job_status, refresh_child_jobs_status
from caddforge.core.runtime_helpers import normalize_registry_path as normalize_registry_path_shared
from caddforge.plugins import discover_tools, get_tool
from caddforge.core.job import JobStatus
from caddforge.core.job_registry import get_job, list_jobs
from caddforge.core.job_logs import LogCursor, job_log_sources, iter_job_log_sources
from caddforge.core.job_restart import rebase_restart_bound_paths as _rebase_restart_bound_paths
from caddforge.core.lifecycle import JobPreparationError
from caddforge.tools.backend_check import BackendCheckConfig, BackendCheckWorkflow

app = typer.Typer(help="CADDForge CLI (skeleton).")
pipeline_app = typer.Typer(help="Run and inspect chained workflow pipelines.")
app.add_typer(pipeline_app, name="pipeline")
_CONFIG_CANDIDATES = ("config.json", "config.yaml", "config.yml")


@app.command(name="pack-env")
def pack_env(
    output: Path = typer.Option(..., "--output", "-o", help="Output .tar.gz archive path."),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Conda environment name."),
    prefix: Optional[Path] = typer.Option(None, "--prefix", "-p", help="Conda environment prefix."),
    force: bool = typer.Option(False, "--force", help="Replace an existing archive and sidecar."),
    ignore_missing_files: bool = typer.Option(
        False,
        "--ignore-missing-files",
        help="Skip checks for missing files recorded in Conda package metadata.",
    ),
    threads: int = typer.Option(
        1, "--threads", "-j", help="Compression threads passed to conda-pack (at least 1)."
    ),
) -> None:
    """Create a conda-pack archive and its managed SHA-256 sidecar."""
    progress_width = 0

    def emit_progress(message: str) -> None:
        nonlocal progress_width
        progress_width = max(progress_width, len(message))
        typer.echo(f"\r{message.ljust(progress_width)}", nl=False)

    def finish_progress() -> None:
        nonlocal progress_width
        typer.echo()
        progress_width = 0

    try:
        create_env_pack(
            output,
            env_name=name,
            env_prefix=prefix,
            force=force,
            ignore_missing_files=ignore_missing_files,
            threads=threads,
            emit=typer.echo,
            emit_progress=emit_progress,
            finish_progress=finish_progress,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        typer.echo(f"pack-env failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="inspect-env")
def inspect_env(
    archive: Path,
    package: Optional[List[str]] = typer.Option(None, "--package", help="Include package version. Repeat for tools and engines."),
) -> None:
    """Report archive compatibility metadata without extracting the environment."""
    import tarfile

    from caddforge.core.pack_info import inspect_env_pack

    try:
        report = inspect_env_pack(archive, package or ())
    except (OSError, EOFError, ValueError, tarfile.TarError):
        typer.echo("Cannot verify environment. Check the archive, checksum and package records.", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(json.dumps(report, sort_keys=True))


@app.command(name="list-tools")
def list_tools() -> None:
    """List registered tools grouped by section."""
    tools = discover_tools()
    if not tools:
        typer.echo("No tools registered.")
        raise typer.Exit(code=1)
    for section in sorted(tools):
        typer.echo(f"[{section}]")
        for name in sorted(tools[section]):
            typer.echo(f"  - {name}")


@app.command(name="show-config")
def show_config(section: str, tool: str) -> None:
    """Show example config for a tool.

    Args:
        section: Tool section/group name.
        tool: Tool name within the section.
    """
    spec = get_tool(section, tool)
    config_dict = spec.config_cls.example_dict()
    typer.echo(yaml.safe_dump(config_dict, sort_keys=False))


@app.command()
def run(
    section: str,
    tool: str,
    config: str = typer.Option(..., "--config", "-c"),
    backend: Optional[str] = typer.Option(
        None, "--backend", "-b", help="Backend to use (local or slurm). Defaults to config backend."
    ),
    slurm_partition: Optional[str] = typer.Option(None, help="Slurm partition for sbatch."),
    slurm_time: Optional[str] = typer.Option(None, help="Slurm time limit, e.g. 01:00:00."),
    slurm_account: Optional[str] = typer.Option(None, help="Slurm account for billing."),
    slurm_nodes: Optional[int] = typer.Option(
        None, "--slurm-nodes", help="Number of nodes for sbatch."
    ),
    slurm_ntasks: Optional[int] = typer.Option(
        None, "--slurm-ntasks", help="Number of tasks for sbatch."
    ),
    slurm_cpus_per_task: Optional[int] = typer.Option(
        None, "--slurm-cpus-per-task", help="CPUs per task for sbatch."
    ),
    slurm_setup: List[str] = typer.Option(
        None,
        "--slurm-setup",
        help="Shell command to run in the Slurm job script before execution (repeatable).",
    ),
    slurm_env_pack: Optional[Path] = typer.Option(
        None, "--slurm-env-pack", help="Path to a conda-pack tarball to unpack on the node."
    ),
    slurm_wheelhouse: Optional[Path] = typer.Option(
        None, "--slurm-wheelhouse", help="Path to a pip wheelhouse directory."
    ),
    slurm_requirements: Optional[Path] = typer.Option(
        None, "--slurm-requirements", help="Path to a requirements.txt for the wheelhouse."
    ),
    job_name: Optional[str] = typer.Option(
        None, "--job-name", help="Optional name used when exporting results to the submission directory."
    ),
    sbatch_option: List[str] = typer.Option(
        None, "--sbatch-option", help="Additional sbatch option (can be passed multiple times)."
    ),
) -> None:
    """Run a workflow using the provided config file.

    Args:
        section: Tool section/group name.
        tool: Tool name within the section.
        config: Path to the config file.
        backend: Backend override (local or slurm).
        slurm_partition: Slurm partition for sbatch.
        slurm_time: Slurm time limit.
        slurm_account: Slurm account for billing.
        slurm_setup: Shell commands to run before execution on Slurm.
        slurm_env_pack: Path to a conda-pack tarball.
        slurm_wheelhouse: Path to a pip wheelhouse directory.
        slurm_requirements: Path to a requirements.txt for the wheelhouse.
        job_name: Optional name used when exporting results.
        sbatch_option: Extra sbatch options (repeatable).

    Raises:
        typer.BadParameter: If the config file cannot be found.
    """
    spec = get_tool(section, tool)
    config_path = Path(config)
    if not config_path.exists():
        raise typer.BadParameter(f"Config file not found: {config}")

    loaded_cfg = _load_config(spec.config_cls, config_path)
    backend_name = backend or getattr(loaded_cfg, "backend", "local")
    runtime_cfg = _prepare_runtime_config(loaded_cfg, backend_name=backend_name)
    workflow = _instantiate_workflow(spec.workflow_cls, runtime_cfg, backend_name)
    _submit_prepared_workflow(
        workflow,
        runtime_cfg,
        input_ports=getattr(getattr(spec, "plugin", None), "input_ports", ()) or (),
        backend_name=backend_name,
        job_name=job_name,
        slurm_partition=slurm_partition,
        slurm_time=slurm_time,
        slurm_account=slurm_account,
        slurm_nodes=slurm_nodes,
        slurm_ntasks=slurm_ntasks,
        slurm_cpus_per_task=slurm_cpus_per_task,
        slurm_setup=slurm_setup or [],
        slurm_env_pack=slurm_env_pack,
        slurm_wheelhouse=slurm_wheelhouse,
        slurm_requirements=slurm_requirements,
        extra_sbatch_options=sbatch_option or [],
    )


@app.command()
def restart(
    job_id: str,
    registry: Optional[Path] = typer.Option(
        None,
        "--registry",
        help="Registry SQLite path used to look up the original job. Also used for the restarted job when provided.",
    ),
    backend: Optional[str] = typer.Option(
        None,
        "--backend",
        "-b",
        help="Backend override for the restarted job (local or slurm). Defaults to the saved config backend.",
    ),
    run_directory: Optional[Path] = typer.Option(
        None,
        "--run-directory",
        help="Optional fresh run directory for the restarted job. By default, any saved run_directory is ignored for safety.",
    ),
    slurm_partition: Optional[str] = typer.Option(None, help="Slurm partition for sbatch."),
    slurm_time: Optional[str] = typer.Option(None, help="Slurm time limit, e.g. 01:00:00."),
    slurm_account: Optional[str] = typer.Option(None, help="Slurm account for billing."),
    slurm_nodes: Optional[int] = typer.Option(
        None, "--slurm-nodes", help="Number of nodes for sbatch."
    ),
    slurm_ntasks: Optional[int] = typer.Option(
        None, "--slurm-ntasks", help="Number of tasks for sbatch."
    ),
    slurm_cpus_per_task: Optional[int] = typer.Option(
        None, "--slurm-cpus-per-task", help="CPUs per task for sbatch."
    ),
    slurm_setup: List[str] = typer.Option(
        None,
        "--slurm-setup",
        help="Shell command to run in the Slurm job script before execution (repeatable).",
    ),
    slurm_env_pack: Optional[Path] = typer.Option(
        None, "--slurm-env-pack", help="Path to a conda-pack tarball to unpack on the node."
    ),
    slurm_wheelhouse: Optional[Path] = typer.Option(
        None, "--slurm-wheelhouse", help="Path to a pip wheelhouse directory."
    ),
    slurm_requirements: Optional[Path] = typer.Option(
        None, "--slurm-requirements", help="Path to a requirements.txt for the wheelhouse."
    ),
    job_name: Optional[str] = typer.Option(
        None, "--job-name", help="Optional name used when exporting results to the submission directory."
    ),
    sbatch_option: List[str] = typer.Option(
        None, "--sbatch-option", help="Additional sbatch option (can be passed multiple times)."
    ),
) -> None:
    """Restart a job from its saved config using a fresh CADDForge job id."""
    lookup_registry = Path(registry).expanduser().resolve() if registry is not None else None
    job = get_job(job_id, registry_path=lookup_registry)
    if job is None:
        typer.echo(f"No job found with id {job_id}")
        raise typer.Exit(code=1)

    try:
        _restart_recorded_job(
            job,
            registry_path_override=lookup_registry,
            backend_override=backend,
            run_directory_override=run_directory,
            job_name=job_name,
            slurm_partition=slurm_partition,
            slurm_time=slurm_time,
            slurm_account=slurm_account,
            slurm_nodes=slurm_nodes,
            slurm_ntasks=slurm_ntasks,
            slurm_cpus_per_task=slurm_cpus_per_task,
            slurm_setup=slurm_setup or [],
            slurm_env_pack=slurm_env_pack,
            slurm_wheelhouse=slurm_wheelhouse,
            slurm_requirements=slurm_requirements,
            extra_sbatch_options=sbatch_option or [],
        )
    except (LookupError, FileNotFoundError, typer.BadParameter) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="backend-check")
def backend_check(
    backend: str = typer.Option("local", "--backend", "-b", help="Backend to test (local or slurm)."),
    command: List[str] = typer.Option(
        None,
        "--command",
        "-C",
        help="Command to run (can be provided multiple times). Defaults to hostname and python -V.",
    ),
    run_directory: Optional[Path] = typer.Option(
        None, "--run-directory", help="Run directory to use (defaults to runs/<date>/<job-id>)."
    ),
    registry_path: Optional[Path] = typer.Option(
        None, "--registry", help="Path to job registry SQLite (defaults to runs/job_registry.sqlite)."
    ),
    slurm_partition: Optional[str] = typer.Option(None, help="Slurm partition for sbatch."),
    slurm_time: Optional[str] = typer.Option(None, help="Slurm time limit, e.g. 00:10:00."),
    slurm_account: Optional[str] = typer.Option(None, help="Slurm account for billing."),
    slurm_nodes: Optional[int] = typer.Option(
        None, "--slurm-nodes", help="Number of nodes for sbatch."
    ),
    slurm_ntasks: Optional[int] = typer.Option(
        None, "--slurm-ntasks", help="Number of tasks for sbatch."
    ),
    slurm_cpus_per_task: Optional[int] = typer.Option(
        None, "--slurm-cpus-per-task", help="CPUs per task for sbatch."
    ),
    slurm_setup: List[str] = typer.Option(
        None,
        "--slurm-setup",
        help="Shell command to run in the Slurm job script before execution (repeatable).",
    ),
    slurm_env_pack: Optional[Path] = typer.Option(
        None, "--slurm-env-pack", help="Path to a conda-pack tarball to unpack on the node."
    ),
    slurm_wheelhouse: Optional[Path] = typer.Option(
        None, "--slurm-wheelhouse", help="Path to a pip wheelhouse directory."
    ),
    slurm_requirements: Optional[Path] = typer.Option(
        None, "--slurm-requirements", help="Path to a requirements.txt for the wheelhouse."
    ),
    job_name: Optional[str] = typer.Option(
        None, "--job-name", help="Optional name used when exporting results to the submission directory."
    ),
    export_results: bool = typer.Option(
        False,
        "--export-results/--no-export-results",
        help="Copy backend-check results/logs back to the submission directory when the job finishes.",
    ),
    sbatch_option: List[str] = typer.Option(
        None, "--sbatch-option", help="Additional sbatch option (can be passed multiple times)."
    ),
    wait: bool = typer.Option(
        True,
        "--wait/--no-wait",
        help="For slurm backend-check, wait for completion and export results/logs automatically.",
    ),
    wait_timeout_seconds: int = typer.Option(
        600,
        "--wait-timeout-seconds",
        help="Maximum wait time for --wait mode before returning control.",
    ),
    poll_interval_seconds: int = typer.Option(
        2,
        "--poll-interval-seconds",
        help="Status polling interval used with --wait.",
    ),
) -> None:
    """Submit a lightweight backend test job (hostname/python -V by default).

    Args:
        backend: Backend to test (local or slurm).
        command: Commands to execute (repeatable).
        run_directory: Optional run directory to use.
        registry_path: Optional registry SQLite path.
        slurm_partition: Slurm partition for sbatch.
        slurm_time: Slurm time limit.
        slurm_account: Slurm account for billing.
        slurm_setup: Shell commands to run before execution on Slurm.
        slurm_env_pack: Path to a conda-pack tarball.
        slurm_wheelhouse: Path to a pip wheelhouse directory.
        slurm_requirements: Path to a requirements.txt for the wheelhouse.
        job_name: Optional name used when exporting results.
        export_results: Whether to export backend-check results automatically.
        sbatch_option: Extra sbatch options (repeatable).
        wait: Whether to wait for Slurm backend-check completion.
        wait_timeout_seconds: Maximum wait time when wait mode is enabled.
        poll_interval_seconds: Polling interval for wait mode.
    """
    cfg = BackendCheckConfig(
        backend=backend,
        commands=command or BackendCheckConfig().commands,
        run_directory=run_directory,
        registry_path=registry_path,
        slurm_partition=slurm_partition,
        slurm_time=slurm_time,
        slurm_account=slurm_account,
        slurm_setup_commands=slurm_setup or [],
        sbatch_options=sbatch_option or [],
        export_results=export_results,
    )
    _normalize_registry_path(cfg)
    workflow = BackendCheckWorkflow(cfg)
    job = workflow.prepare_job()
    job.metadata.setdefault("submission_cwd", str(Path.cwd().resolve()))
    job.metadata["export_results"] = bool(getattr(cfg, "export_results", False))
    resolved_job_name = job_name or getattr(cfg, "job_name", None)
    if resolved_job_name:
        job.metadata.setdefault("job_name", resolved_job_name)
    record_job(job, registry_path=cfg.registry_path)
    typer.echo(f"Backend check job created: {job.id} (run dir: {job.run_directory})")
    backend_obj = _build_backend(
        backend,
        cfg,
        slurm_partition=slurm_partition,
        slurm_time=slurm_time,
        slurm_account=slurm_account,
        slurm_nodes=slurm_nodes,
        slurm_ntasks=slurm_ntasks,
        slurm_cpus_per_task=slurm_cpus_per_task,
        slurm_setup=slurm_setup or [],
        slurm_env_pack=slurm_env_pack,
        slurm_wheelhouse=slurm_wheelhouse,
        slurm_requirements=slurm_requirements,
        extra_sbatch_options=sbatch_option or [],
    )
    if backend == "slurm":
        if not isinstance(backend_obj, SlurmBackend):
            raise typer.BadParameter("Internal error: expected SlurmBackend for --backend slurm.")
        handle = backend_obj.submit_shell_commands(job, cfg.resolved_commands())
        typer.echo(f"Submitted to Slurm as job {handle.slurm_job_id}")
        if wait:
            _wait_for_slurm_completion_and_export(
                job_id=job.id,
                backend=backend_obj,
                handle=handle,
                registry_path=cfg.registry_path,
                timeout_seconds=max(1, int(wait_timeout_seconds)),
                poll_interval_seconds=max(1, int(poll_interval_seconds)),
            )
        else:
            typer.echo("Use `caddforge status` to query live status; logs under run directory.")
    else:
        result = workflow.run(job)
        typer.echo(f"Backend check completed with status {result.status.value}")
        typer.echo(f"Results: {json.dumps(result.to_dict(), indent=2)}")


@app.command()
def status(job_id: str) -> None:
    """Query job status.

    Args:
        job_id: Job identifier to query.
    """
    job = get_job(job_id)
    if job is None:
        typer.echo(f"No job found with id {job_id}")
        raise typer.Exit(code=1)

    _maybe_refresh_status_from_backend(job)
    if job.status in {JobStatus.COMPLETED, JobStatus.FAILED}:
        try:
            from caddforge.core.results_export import export_results, should_auto_export_results

            if should_auto_export_results(job):
                export_results(job)
        except Exception:
            pass
    typer.echo(json.dumps(job.to_metadata_dict(), indent=2))


@app.command()
def logs(
    job_id: str,
    registry_path: Optional[Path] = None,
    follow: bool = typer.Option(
        False,
        "--follow",
        "-f",
        help="Follow the job and its task-graph child logs until the job is terminal.",
    ),
    poll_interval: float = typer.Option(
        1.0,
        "--poll-interval",
        min=0.1,
        help="Seconds between log checks in follow mode.",
    ),
) -> None:
    """Stream or print logs for a job.

    Args:
        job_id: Job identifier to query.
    """
    job = get_job(job_id, registry_path=registry_path) if registry_path else get_job(job_id)
    if job is None:
        typer.echo(f"No job found with id {job_id}")
        raise typer.Exit(code=1)
    if not job.run_directory:
        typer.echo("Job has no run directory recorded.")
        raise typer.Exit(code=1)
    log_path = Path(job.run_directory) / "stdout.log"
    if not follow:
        found = False
        for source, label in job_log_sources(job).items():
            try:
                with source.open(encoding="utf-8", errors="replace") as handle:
                    for line in handle:
                        rendered = f"[{label}] {line}" if label else line
                        typer.echo(rendered, nl=not line.endswith(("\n", "\r")))
                found = True
            except FileNotFoundError:
                continue
            except OSError as exc:
                typer.echo(f"Could not read log file {source}: {exc}", err=True)
        if not found:
            typer.echo(f"No log files available for job {job_id}")
            raise typer.Exit(code=1)
        return

    _follow_log(job_id, log_path, poll_interval=poll_interval, registry_path=registry_path)


def _follow_log(job_id: str, log_path: Path, *, poll_interval: float, registry_path: Path | None = None) -> None:
    """Use the parent as a live driver stream for every declared child log."""
    cursors: dict[Path, LogCursor] = {}
    unavailable: set[Path] = set()
    terminal_since: float | None = None
    last_activity: float | None = None
    sources = {log_path: ""}
    terminal_sources = set()
    backlog = False
    child_refresh_offset = 0

    try:
        while True:
            terminal, current = False, None
            try:
                current = get_job(job_id, registry_path=registry_path) if registry_path else get_job(job_id)
                if current is not None:
                    declared = list(iter_job_log_sources(current))
                    sources = {source.path: source.label for source in declared}
                    terminal_sources = {source.path for source in declared if source.terminal}
                    if not backlog:
                        _maybe_refresh_status_from_backend(current, registry_path=registry_path, allow_legacy_finalizer=False)
                    terminal = current.status in {
                        JobStatus.COMPLETED,
                        JobStatus.FAILED,
                        JobStatus.CANCELLED,
                    }
                    if current.metadata.get("child_run_directories") or current.metadata.get("child_job_ids"):
                        if not backlog:
                            child_refresh_offset = refresh_child_jobs_status(current, registry_path=registry_path, offset=child_refresh_offset)
                        from caddforge.core.job_registry import child_job_counts
                        counts = child_job_counts(current, registry_path=registry_path)
                        terminal = terminal and not (counts.get("PENDING", 0) + counts.get("RUNNING", 0))
            except Exception as exc:  # noqa: BLE001 - monitoring must be resilient
                if not unavailable:
                    typer.echo(
                        f"Job status temporarily unavailable ({exc}); continuing to follow logs.",
                        err=True,
                    )

            read_succeeded, emitted = False, False
            read_failed = False
            backlog = False
            for source, label in sources.items():
                try:
                    lines = cursors.setdefault(source, LogCursor()).read(source, final=terminal or source in terminal_sources, max_bytes=64 * 1024)
                    backlog |= cursors[source].offset < source.stat().st_size
                    read_succeeded = True
                    if source in unavailable:
                        typer.echo(f"Log share available again: {source}", err=True)
                        unavailable.remove(source)
                    for line in lines:
                        rendered = f"[{label}] {line}" if label else line
                        typer.echo(rendered, nl=not line.endswith(("\n", "\r")))
                        emitted = True
                except FileNotFoundError:
                    # Pending/dependency-cancelled graph nodes may have no logs.
                    continue
                except OSError as exc:
                    read_failed = True
                    if source not in unavailable:
                        typer.echo(
                            f"Log temporarily unavailable ({exc}); waiting for recovery.", err=True
                        )
                        unavailable.add(source)
            read_succeeded = read_succeeded and not read_failed
            if backlog:
                continue  # Drain bounded chunks before polling the scheduler again.
            now = time.monotonic()
            if emitted:
                last_activity = now
            elif not terminal and (last_activity is None or now - last_activity >= 30):
                state = current.status.value if current is not None else "UNKNOWN"
                timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                typer.echo(
                    f"[{timestamp} driver] Parent {job_id}: {state}; waiting for stage output "
                    f"({len(sources)} log streams)."
                )
                last_activity = now
            if terminal:
                if terminal_since is None:
                    terminal_since = now
                elif read_succeeded and now - terminal_since >= poll_interval:
                    return
                elif now - terminal_since >= 30.0:
                    typer.echo(
                        "Job is terminal, but final log synchronization could not be confirmed; "
                        "the shared log may update later.",
                        err=True,
                    )
                    return
            else:
                terminal_since = None
            time.sleep(poll_interval)
    except KeyboardInterrupt:
        typer.echo("Stopped following logs.", err=True)


@app.command()
def export(
    job_id: str,
    status: Annotated[bool, typer.Option("--status", help="Read export state without copying.")] = False,
) -> None:
    """Export job results to the submission directory.

    Args:
        job_id: Job identifier to export.
    """
    job = get_job(job_id)
    if job is None:
        typer.echo(f"No job found with id {job_id}")
        raise typer.Exit(code=1)
    try:
        from caddforge.core.results_export import export_results, export_status

        if status:
            typer.echo(json.dumps(export_status(job).to_dict(), indent=2))
            return
        target = export_results(job, submission_cwd_fallback=Path.cwd())
    except Exception as exc:  # pragma: no cover - defensive
        typer.echo(f"Export failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if not target:
        report = export_status(job)
        typer.echo(f"Export {report.state}: {report.error or 'not complete'}. "
                   f"Verified {report.verified_files}/{report.total_files} files; "
                   f"destination: {report.destination or 'not reserved'}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"Exported results to {target}")


@app.command()
def gui(
    host: str = typer.Option("0.0.0.0", "--host", help="Host to bind the GUI server."),
    port: int = typer.Option(8000, "--port", help="Port to bind the GUI server."),
    config: Optional[Path] = typer.Option(None, "--config", help="Optional GUI config file (YAML/JSON)."),
    base_path: Optional[str] = typer.Option(None, "--base-path", help="Base path for reverse proxies."),
    cors_origin: List[str] = typer.Option(
        None, "--cors-origin", help="Allowed CORS origin (can be repeated)."
    ),
    auth_mode: Optional[str] = typer.Option(None, "--auth-mode", help="Auth mode (none or token)."),
    auth_token: Optional[str] = typer.Option(None, "--auth-token", help="Bearer token for token auth."),
    runs_root: Optional[Path] = typer.Option(None, "--runs-root", help="Runs root directory."),
    registry_path: Optional[Path] = typer.Option(None, "--registry-path", help="Job registry SQLite path."),
) -> None:
    """Launch the CADDForge GUI server.

    Args:
        host: Host to bind the GUI server.
        port: Port to bind the GUI server.
        config: Optional GUI config file (YAML/JSON).
        base_path: Optional base path for reverse proxies.
        cors_origin: Allowed CORS origins.
        auth_mode: Auth mode (none or token).
        auth_token: Bearer token for token auth.
        runs_root: Runs root directory.
        registry_path: Job registry SQLite path.
    """
    try:
        from caddforge_gui.app import build_config, run_gui
    except ImportError as exc:  # pragma: no cover - optional dependency
        typer.echo(
            "caddforge-gui could not be loaded. Ensure caddforge-gui and caddforge-core are in the same environment."
        )
        typer.echo(f"Import error: {exc}")
        raise typer.Exit(code=1) from exc

    cfg = build_config(
        config_path=config,
        host=host,
        port=port,
        base_path=base_path,
        cors_origins=cors_origin or [],
        auth_mode=auth_mode,
        auth_token=auth_token,
        runs_root=runs_root,
        registry_path=registry_path,
    )
    run_gui(cfg)


def _load_config(config_cls: type[BaseConfig], path: Path) -> BaseConfig:
    """Load config based on file suffix.

    Args:
        config_cls: Pydantic config class to load into.
        path: Path to config file.

    Returns:
        BaseConfig: Parsed and normalized config instance.

    Raises:
        typer.BadParameter: If the file extension is unsupported.
    """
    if path.suffix.lower() in {".yaml", ".yml"}:
        cfg = config_cls.from_yaml(path)
        _normalize_registry_path(cfg)
        return cfg
    if path.suffix.lower() == ".json":
        cfg = config_cls.from_json(path)
        _normalize_registry_path(cfg)
        return cfg
    raise typer.BadParameter(f"Unsupported config format: {path.suffix}")


def _normalize_registry_path(cfg: BaseConfig) -> None:
    """Ensure registry_path is absolute to avoid per-job nested defaults.

    Args:
        cfg: Configuration object to normalize in-place.
    """
    normalize_registry_path_shared(cfg)


def _prepare_runtime_config(
    cfg: BaseConfig,
    *,
    backend_name: str,
    registry_path_override: Path | None = None,
) -> BaseConfig:
    """Return a deep-copied config normalized for one concrete execution."""
    runtime_cfg = cfg.model_copy(deep=True)
    runtime_cfg.backend = backend_name
    if registry_path_override is not None:
        runtime_cfg.registry_path = Path(registry_path_override).expanduser().resolve()
    _normalize_registry_path(runtime_cfg)
    return runtime_cfg


def _apply_submission_metadata(
    job,
    *,
    job_name: str | None,
    submission_cwd: Path | None = None,
) -> None:
    """Attach submission-scoped metadata to a freshly prepared job."""
    resolved_submission_cwd = submission_cwd or Path.cwd().resolve()
    job.metadata["submission_cwd"] = str(Path(resolved_submission_cwd).resolve())
    if job_name:
        job.metadata["job_name"] = job_name


def _submit_prepared_workflow(
    workflow,
    cfg: BaseConfig,
    *,
    backend_name: str,
    runs_root: Path | None = None,
    job_name: str | None,
    slurm_partition: str | None,
    slurm_time: str | None,
    slurm_account: str | None,
    slurm_nodes: int | None,
    slurm_ntasks: int | None,
    slurm_cpus_per_task: int | None,
    slurm_setup: list[str],
    slurm_env_pack: Path | None,
    slurm_wheelhouse: Path | None,
    slurm_requirements: Path | None,
    extra_sbatch_options: list[str],
    submission_cwd: Path | None = None,
    emit: Callable[[str], None] | None = typer.echo,
    local_async: bool = False,
    prepared_job_callback: Callable[[object], None] | None = None,
    input_ports=(),
):
    """Prepare, record, and execute one workflow run using the shared CLI path."""
    try:
        return submit_workflow(
            workflow,
            cfg,
            backend_name=backend_name,
            runs_root=runs_root or cfg.run_directory or Path("runs"),
            job_name=job_name,
            submission_cwd=submission_cwd,
            local_async=local_async,
            backend_options=BackendOptions(
                slurm_partition=slurm_partition,
                slurm_time=slurm_time,
                slurm_account=slurm_account,
                slurm_nodes=slurm_nodes,
                slurm_ntasks=slurm_ntasks,
                slurm_cpus_per_task=slurm_cpus_per_task,
                slurm_setup=slurm_setup,
                slurm_env_pack=slurm_env_pack,
                slurm_wheelhouse=slurm_wheelhouse,
                slurm_requirements=slurm_requirements,
                extra_sbatch_options=extra_sbatch_options,
            ),
            emit=emit,
            prepared_job_callback=prepared_job_callback,
            input_ports=tuple(input_ports),
        )
    except (ValueError, JobPreparationError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _rewrite_saved_config(path: Path, cfg: BaseConfig) -> None:
    """Persist one config object to the canonical JSON restart path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(cfg.model_dump(), indent=2, default=str),
        encoding="utf-8",
    )


def _persist_workflow_config(workflow, cfg: BaseConfig, run_dir: Path) -> None:
    """Rewrite the prepared workflow config after restart-time path rebasing."""
    del workflow
    persist_config_shared(cfg, run_dir)


def _restart_recorded_job(
    job,
    *,
    registry_path_override: Path | None = None,
    backend_override: str | None = None,
    runs_root_override: Path | None = None,
    run_directory_override: Path | None = None,
    job_name: str | None = None,
    submission_cwd: Path | None = None,
    slurm_partition: str | None = None,
    slurm_time: str | None = None,
    slurm_account: str | None = None,
    slurm_nodes: int | None = None,
    slurm_ntasks: int | None = None,
    slurm_cpus_per_task: int | None = None,
    slurm_setup: list[str] | None = None,
    slurm_env_pack: Path | None = None,
    slurm_wheelhouse: Path | None = None,
    slurm_requirements: Path | None = None,
    extra_sbatch_options: list[str] | None = None,
    emit: Callable[[str], None] | None = typer.echo,
    local_async: bool = False,
):
    """Restart a persisted job by reloading its saved config and submitting a fresh execution."""
    spec = _resolve_tool_spec_for_job(job)
    config_path = _resolve_job_config_path(job)
    loaded_cfg = _load_config(spec.config_cls, config_path)
    original_run_dir = Path(job.run_directory).expanduser().resolve() if job.run_directory else None
    backend_name = backend_override or getattr(loaded_cfg, "backend", None) or job.backend or "local"
    runtime_cfg = _prepare_runtime_config(
        loaded_cfg,
        backend_name=backend_name,
        registry_path_override=registry_path_override,
    )

    if run_directory_override is not None:
        runtime_cfg.run_directory = Path(run_directory_override).expanduser().resolve()
    elif runtime_cfg.run_directory is not None:
        if emit is not None:
            emit(
                "Ignoring saved run_directory from the original config and creating a fresh run directory."
            )
        runtime_cfg.run_directory = None

    workflow = _instantiate_workflow(spec.workflow_cls, runtime_cfg, backend_name)
    resolved_job_name = job_name
    if resolved_job_name is None and isinstance(job.metadata, dict):
        metadata_job_name = job.metadata.get("job_name")
        if isinstance(metadata_job_name, str) and metadata_job_name.strip():
            resolved_job_name = metadata_job_name

    def _prepare_restarted_job(job_obj) -> None:
        if original_run_dir is None or not job_obj.run_directory:
            return
        new_run_dir = Path(job_obj.run_directory).expanduser().resolve()
        if _rebase_restart_bound_paths(
            runtime_cfg,
            old_run_dir=original_run_dir,
            new_run_dir=new_run_dir,
        ):
            workflow.config = runtime_cfg
            _persist_workflow_config(workflow, runtime_cfg, new_run_dir)

    return _submit_prepared_workflow(
        workflow,
        runtime_cfg,
        input_ports=getattr(getattr(spec, "plugin", None), "input_ports", ()) or (),
        backend_name=backend_name,
        runs_root=runs_root_override,
        job_name=resolved_job_name,
        slurm_partition=slurm_partition,
        slurm_time=slurm_time,
        slurm_account=slurm_account,
        slurm_nodes=slurm_nodes,
        slurm_ntasks=slurm_ntasks,
        slurm_cpus_per_task=slurm_cpus_per_task,
        slurm_setup=slurm_setup or [],
        slurm_env_pack=slurm_env_pack,
        slurm_wheelhouse=slurm_wheelhouse,
        slurm_requirements=slurm_requirements,
        extra_sbatch_options=extra_sbatch_options or [],
        submission_cwd=submission_cwd,
        emit=emit,
        local_async=local_async,
        prepared_job_callback=_prepare_restarted_job,
    )


def _resolve_tool_spec_for_job(job):
    """Resolve the plugin spec for a persisted job."""
    section = str(job.metadata.get("section") or "").strip()
    if section:
        try:
            return get_tool(section, job.tool_name)
        except KeyError as exc:
            raise LookupError(
                f"No registered tool found for job {job.id}: {section}/{job.tool_name}."
            ) from exc

    matches = []
    for section_name, section_tools in discover_tools().items():
        spec = section_tools.get(job.tool_name)
        if spec is not None:
            matches.append((section_name, spec))

    if not matches:
        raise LookupError(
            f"Could not resolve a registered tool for job {job.id} with tool name '{job.tool_name}'."
        )
    if len(matches) > 1:
        sections = ", ".join(sorted(section_name for section_name, _ in matches))
        raise LookupError(
            f"Job {job.id} is missing plugin section metadata and tool name '{job.tool_name}' is ambiguous across sections: {sections}."
        )
    return matches[0][1]


def _resolve_job_config_path(job) -> Path:
    """Return the saved config path for a persisted job."""
    if not job.run_directory:
        raise FileNotFoundError(f"Job {job.id} has no run directory recorded; cannot restart it.")

    run_dir = Path(job.run_directory).expanduser().resolve()
    for candidate_name in _CONFIG_CANDIDATES:
        candidate = run_dir / candidate_name
        if candidate.exists() and candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No saved config found for job {job.id} in {run_dir}.")


def _instantiate_workflow(workflow_cls, cfg: BaseConfig, backend_name: str):
    """Instantiate workflow, allowing optional backend injection.

    Args:
        workflow_cls: Workflow class to instantiate.
        cfg: Config instance to pass to the workflow.
        backend_name: Backend name to inject if supported.

    Returns:
        Workflow: Instantiated workflow object.
    """
    try:
        return workflow_cls(cfg, backend_name=backend_name)  # type: ignore[call-arg]
    except TypeError:
        workflow = workflow_cls(cfg)  # type: ignore[call-arg]
        if hasattr(workflow, "backend_name"):
            setattr(workflow, "backend_name", backend_name)
        return workflow


def _build_backend(
    backend_name: str,
    cfg: BaseConfig,
    *,
    slurm_partition: str | None,
    slurm_time: str | None,
    slurm_account: str | None,
    slurm_nodes: int | None,
    slurm_ntasks: int | None,
    slurm_cpus_per_task: int | None,
    slurm_setup: list[str],
    slurm_env_pack: Path | None,
    slurm_wheelhouse: Path | None,
    slurm_requirements: Path | None,
    extra_sbatch_options: list[str],
    local_async: bool = False,
):
    """Create backend instances based on CLI/config settings.

    Args:
        backend_name: Backend name to create.
        cfg: Config instance for defaults.
        slurm_partition: Slurm partition for sbatch.
        slurm_time: Slurm time limit.
        slurm_account: Slurm account for billing.
        slurm_setup: Shell commands to run before execution on Slurm.
        slurm_env_pack: Path to a conda-pack tarball.
        slurm_wheelhouse: Path to a pip wheelhouse directory.
        slurm_requirements: Path to a requirements.txt for the wheelhouse.
        extra_sbatch_options: Additional sbatch options.

    Returns:
        Backend: LocalBackend or SlurmBackend instance.

    Raises:
        typer.BadParameter: If mutually exclusive Slurm options are provided.
    """
    try:
        return build_backend_shared(
            backend_name,
            cfg,
            options=BackendOptions(
                slurm_partition=slurm_partition,
                slurm_time=slurm_time,
                slurm_account=slurm_account,
                slurm_nodes=slurm_nodes,
                slurm_ntasks=slurm_ntasks,
                slurm_cpus_per_task=slurm_cpus_per_task,
                slurm_setup=slurm_setup,
                slurm_env_pack=slurm_env_pack,
                slurm_wheelhouse=slurm_wheelhouse,
                slurm_requirements=slurm_requirements,
                extra_sbatch_options=extra_sbatch_options,
            ),
            local_async=local_async,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _maybe_refresh_status_from_backend(job, *, registry_path: Path | None = None, allow_legacy_finalizer: bool = True) -> None:
    """If job is managed by a backend with live status, update the registry.

    Args:
        job: Job instance to refresh.
    """
    try:
        options = {} if allow_legacy_finalizer else {"allow_legacy_finalizer": False}
        refresh_job_status(job, registry_path=registry_path or DEFAULT_REGISTRY_PATH, **options)
    except Exception as exc:  # pragma: no cover - defensive for missing backend binaries
        typer.echo(f"Warning: could not refresh job status: {exc}", err=True)


def _wait_for_slurm_completion_and_export(
    *,
    job_id: str,
    backend: SlurmBackend,
    handle: SlurmJobHandle,
    registry_path: Path | None,
    timeout_seconds: int,
    poll_interval_seconds: int,
) -> None:
    """Wait for Slurm completion and trigger shared export once terminal.

    Args:
        job_id: CADDForge job id.
        backend: Slurm backend instance.
        handle: Slurm job handle.
        registry_path: Registry path to resolve job metadata.
        timeout_seconds: Maximum wait duration.
        poll_interval_seconds: Polling interval.
    """
    deadline = time.monotonic() + timeout_seconds
    last_status: JobStatus | None = None
    typer.echo(
        f"Waiting for completion (timeout={timeout_seconds}s, poll={poll_interval_seconds}s)..."
    )
    terminal: JobStatus | None = None
    while time.monotonic() < deadline:
        status = backend.query_status(handle)
        if status != last_status:
            typer.echo(f"Current status: {status.value}")
            last_status = status
        if status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
            terminal = status
            break
        time.sleep(poll_interval_seconds)

    if terminal is None:
        typer.echo("Timed out waiting for completion. Use `caddforge status`/`caddforge export` later.")
        return

    job = get_job(job_id, registry_path=registry_path)
    if job is not None:
        try:
            from caddforge.core.results_export import export_results, should_auto_export_results

            if should_auto_export_results(job):
                export_results(job)
        except Exception:
            pass
    typer.echo(f"Backend check finished with status {terminal.value}.")


@app.command(name="list-jobs")
def list_jobs_cli(
    status: List[str] = typer.Option(
        None,
        "--status",
        "-s",
        help="Filter by job status (can be provided multiple times).",
    ),
    limit: int = typer.Option(
        0,
        "--limit",
        "-n",
        help="Maximum number of jobs to show (0 means no limit).",
    ),
) -> None:
    """List jobs from the registry with optional status filtering.

    Args:
        status: Optional list of status filters.
        limit: Optional maximum number of jobs to show (0 means no limit).
    """
    statuses = None
    if status:
        try:
            statuses = [JobStatus(s.upper()) for s in status]
        except ValueError as exc:
            raise typer.BadParameter(f"Invalid status; valid values: {[s.value for s in JobStatus]}") from exc
    limit_val = limit if limit > 0 else None
    jobs = list_jobs(limit=limit_val, statuses=statuses)
    if not jobs:
        typer.echo("No jobs found.")
        raise typer.Exit(code=0)
    for job in jobs:
        typer.echo(json.dumps(job.to_metadata_dict(), indent=2))


@pipeline_app.command(name="run")
def pipeline_run(
    config: Path = typer.Option(..., "--config", "-c", help="Pipeline YAML/JSON spec path."),
    detach: bool = typer.Option(False, "--detach", help="Return after the durable pipeline coordinator is submitted."),
    slurm_partition: Optional[str] = typer.Option(None, help="Slurm partition for sbatch."),
    slurm_time: Optional[str] = typer.Option(None, help="Slurm time limit, e.g. 01:00:00."),
    slurm_account: Optional[str] = typer.Option(None, help="Slurm account for billing."),
    slurm_nodes: Optional[int] = typer.Option(
        None, "--slurm-nodes", help="Number of nodes for sbatch."
    ),
    slurm_ntasks: Optional[int] = typer.Option(
        None, "--slurm-ntasks", help="Number of tasks for sbatch."
    ),
    slurm_cpus_per_task: Optional[int] = typer.Option(
        None, "--slurm-cpus-per-task", help="CPUs per task for sbatch."
    ),
    slurm_setup: List[str] = typer.Option(
        None,
        "--slurm-setup",
        help="Shell command to run in the Slurm job script before execution (repeatable).",
    ),
    slurm_env_pack: Optional[Path] = typer.Option(
        None, "--slurm-env-pack", help="Path to a conda-pack tarball to unpack on the node."
    ),
    slurm_wheelhouse: Optional[Path] = typer.Option(
        None, "--slurm-wheelhouse", help="Path to a pip wheelhouse directory."
    ),
    slurm_requirements: Optional[Path] = typer.Option(
        None, "--slurm-requirements", help="Path to a requirements.txt for the wheelhouse."
    ),
    sbatch_option: List[str] = typer.Option(
        None, "--sbatch-option", help="Additional sbatch option (can be passed multiple times)."
    ),
    poll_interval_seconds: int = typer.Option(
        10, "--poll-interval-seconds", help="Polling interval for non-local stage jobs."
    ),
    wait_timeout_seconds: Optional[int] = typer.Option(
        None, "--wait-timeout-seconds", help="Optional timeout for each non-local stage job."
    ),
) -> None:
    """Run a declarative CADDForge workflow pipeline."""
    if not config.exists():
        raise typer.BadParameter(f"Pipeline config not found: {config}")
    try:
        from caddforge.pipeline import run_pipeline

        if detach:
            from caddforge.pipeline import PipelineRunConfig, PipelineWorkflow, load_pipeline_spec

            spec = load_pipeline_spec(config)
            cfg = PipelineRunConfig(
                pipeline=spec,
                registry_path=spec.defaults.registry_path,
                job_name=spec.defaults.job_name,
                export_results=spec.defaults.export_results,
                poll_interval_seconds=poll_interval_seconds,
                wait_timeout_seconds=wait_timeout_seconds,
                backend_options=BackendOptions(
                    slurm_partition=slurm_partition,
                    slurm_time=slurm_time,
                    slurm_account=slurm_account,
                    slurm_nodes=slurm_nodes,
                    slurm_ntasks=slurm_ntasks,
                    slurm_cpus_per_task=slurm_cpus_per_task,
                    slurm_setup=slurm_setup or [],
                    slurm_env_pack=slurm_env_pack,
                    slurm_wheelhouse=slurm_wheelhouse,
                    slurm_requirements=slurm_requirements,
                    extra_sbatch_options=sbatch_option or [],
                ),
            )
            job = PipelineWorkflow(cfg).submit(
                local_async=True,
                runs_root=spec.defaults.run_directory or Path("runs"),
                submission_cwd=config.resolve().parent,
            )
            typer.echo(f"Pipeline submitted: {job.id}")
            typer.echo(
                f"Monitor with caddforge status {job.id} and caddforge logs {job.id} --follow"
            )
            return

        result = run_pipeline(
            config,
            emit=typer.echo,
            poll_interval_seconds=poll_interval_seconds,
            wait_timeout_seconds=wait_timeout_seconds,
            backend_options=BackendOptions(
                slurm_partition=slurm_partition,
                slurm_time=slurm_time,
                slurm_account=slurm_account,
                slurm_nodes=slurm_nodes,
                slurm_ntasks=slurm_ntasks,
                slurm_cpus_per_task=slurm_cpus_per_task,
                slurm_setup=slurm_setup or [],
                slurm_env_pack=slurm_env_pack,
                slurm_wheelhouse=slurm_wheelhouse,
                slurm_requirements=slurm_requirements,
                extra_sbatch_options=sbatch_option or [],
            ),
        )
    except Exception as exc:
        typer.echo(f"Pipeline failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Pipeline completed: {result.pipeline_job.id}")
    typer.echo(f"Run directory: {result.pipeline_job.run_directory}")


@pipeline_app.command(name="status")
def pipeline_status(
    pipeline_id: str,
    registry: Optional[Path] = typer.Option(None, "--registry", help="Registry SQLite path."),
) -> None:
    """Show parent and stage status for a pipeline job."""
    job = get_job(pipeline_id, registry_path=registry)
    if job is None:
        typer.echo(f"No pipeline found with id {pipeline_id}")
        raise typer.Exit(code=1)
    typer.echo(json.dumps(job.to_metadata_dict(), indent=2))
    manifest_path = Path(job.run_directory or "") / "artifact_manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stages = manifest.get("stages", {})
    if stages:
        typer.echo("Stages:")
    for stage_id, jobs_for_stage in stages.items():
        for stage_job in jobs_for_stage:
            typer.echo(
                f"  {stage_id}: {stage_job.get('job_id')} "
                f"{stage_job.get('status')} ({stage_job.get('backend')})"
            )


@pipeline_app.command(name="show-artifacts")
def pipeline_show_artifacts(
    pipeline_id: str,
    registry: Optional[Path] = typer.Option(None, "--registry", help="Registry SQLite path."),
) -> None:
    """Print the artifact manifest for a pipeline job."""
    job = get_job(pipeline_id, registry_path=registry)
    if job is None or job.run_directory is None:
        typer.echo(f"No pipeline found with id {pipeline_id}")
        raise typer.Exit(code=1)
    manifest_path = Path(job.run_directory) / "artifact_manifest.json"
    if not manifest_path.exists():
        typer.echo(f"No artifact manifest found for pipeline {pipeline_id}")
        raise typer.Exit(code=1)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    typer.echo(json.dumps(manifest.get("artifacts", {}), indent=2))


register_cli_commands(app)


if __name__ == "__main__":
    app()
