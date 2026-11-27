"""General runtime helpers shared across CLI and plugin backends."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any, Callable, Iterable

from caddforge.config import BaseConfig
from caddforge.core.backends.slurm import SlurmBackend

WhichFn = Callable[[str], str | None]


def slurm_cli_availability(
    which: WhichFn = shutil.which,
    required: Iterable[str] | None = None,
) -> tuple[bool, list[str]]:
    """Check availability of Slurm CLI commands."""
    required_cmds = list(required) if required is not None else ["sbatch", "sacct", "squeue", "scancel"]
    missing = [cmd for cmd in required_cmds if which(cmd) is None]
    return len(missing) == 0, missing


def detect_available_backends(which: WhichFn = shutil.which) -> dict[str, Any]:
    """Detect backends available on this machine."""
    available = ["local"]
    details: dict[str, dict[str, Any]] = {"local": {"available": True, "reason": None}}
    slurm_ok, missing = slurm_cli_availability(which=which)
    details["slurm"] = {
        "available": slurm_ok,
        "reason": None if slurm_ok else f"Missing Slurm commands: {', '.join(missing)}",
    }
    if slurm_ok:
        available.append("slurm")
    return {"available": available, "default": "local", "details": details}


def normalize_registry_path(config: BaseConfig) -> None:
    """Normalize config registry_path to an absolute path."""
    if config.registry_path is None:
        config.registry_path = Path("runs") / "job_registry.sqlite"
    if not Path(config.registry_path).is_absolute():
        config.registry_path = Path(config.registry_path).resolve()


def build_slurm_backend_from_config(
    config: BaseConfig,
    *,
    runs_root: Path | str = Path("runs"),
    extra_sbatch_options: Iterable[str] | None = None,
) -> SlurmBackend:
    """Build a SlurmBackend from shared config fields."""
    sbatch_options = list(config.sbatch_options)
    if extra_sbatch_options:
        sbatch_options.extend(list(extra_sbatch_options))
    if config.slurm_partition:
        sbatch_options.append(f"--partition={config.slurm_partition}")
    if config.slurm_time:
        sbatch_options.append(f"--time={config.slurm_time}")
    if config.slurm_account:
        sbatch_options.append(f"--account={config.slurm_account}")

    setup_commands = list(config.slurm_setup_commands)
    python_executable: str | None = getattr(config, "slurm_python_executable", None)
    env_pack_path: Path | None = None
    env_pack = config.slurm_env_pack_path
    wheelhouse = config.slurm_wheelhouse_path
    requirements = config.slurm_requirements_path

    if env_pack:
        env_pack_path = Path(env_pack).expanduser().resolve()
        setup_commands = []
        python_executable = "$CADD_FORGE_ENV_ROOT/bin/python"
    elif wheelhouse and requirements:
        venv_root = "$SLURM_TMPDIR/caddforge_venv"
        setup_commands = [
            f'python -m venv "{venv_root}"',
            f'"{venv_root}/bin/python" -m pip install --no-index --find-links "{Path(wheelhouse)}" -r "{Path(requirements)}"',
            f'export PATH="{venv_root}/bin:$PATH"',
        ]
        python_executable = f"{venv_root}/bin/python"

    return SlurmBackend(
        runs_root=runs_root,
        registry_path=config.registry_path,
        sbatch_options=sbatch_options,
        setup_commands=setup_commands,
        python_executable=python_executable,
        nodes=config.slurm_nodes,
        ntasks=config.slurm_ntasks,
        cpus_per_task=config.slurm_cpus_per_task,
        env_pack_path=env_pack_path,
        env_cache_enabled=config.slurm_env_cache_enabled,
        env_cache_dir=config.slurm_env_cache_dir,
    )
