from __future__ import annotations

import json
from pathlib import Path

import pytest
import typer

from caddforge.cli import main
from caddforge.config import BaseConfig
from caddforge.core.backends import LocalBackend, SlurmBackend


class DummyConfig(BaseConfig):
    """Minimal config used for CLI helper tests."""

    value: int = 1


def test_load_config_yaml_and_json(tmp_path: Path) -> None:
    """Load config files via CLI helper."""
    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text("value: 2\nbackend: local\n", encoding="utf-8")
    cfg_yaml = main._load_config(DummyConfig, yaml_path)
    assert cfg_yaml.value == 2

    json_path = tmp_path / "cfg.json"
    json_path.write_text(json.dumps({"value": 3, "backend": "local"}), encoding="utf-8")
    cfg_json = main._load_config(DummyConfig, json_path)
    assert cfg_json.value == 3


def test_load_config_invalid_suffix(tmp_path: Path) -> None:
    """Reject unsupported config formats."""
    path = tmp_path / "cfg.txt"
    path.write_text("value: 2", encoding="utf-8")
    with pytest.raises(typer.BadParameter):
        main._load_config(DummyConfig, path)


def test_normalize_registry_path(tmp_path: Path) -> None:
    """Ensure registry_path is normalized to an absolute path."""
    cfg = DummyConfig()
    main._normalize_registry_path(cfg)
    assert cfg.registry_path is not None
    assert cfg.registry_path.is_absolute()


def test_build_backend_local(tmp_path: Path) -> None:
    """Create a LocalBackend when requested."""
    cfg = DummyConfig(run_directory=tmp_path)
    backend = main._build_backend(
        "local",
        cfg,
        slurm_partition=None,
        slurm_time=None,
        slurm_account=None,
        slurm_nodes=None,
        slurm_ntasks=None,
        slurm_cpus_per_task=None,
        slurm_setup=[],
        slurm_env_pack=None,
        slurm_wheelhouse=None,
        slurm_requirements=None,
        extra_sbatch_options=[],
    )
    assert isinstance(backend, LocalBackend)


def test_build_backend_slurm_conflicts(tmp_path: Path) -> None:
    """Reject mutually exclusive Slurm setup options."""
    cfg = DummyConfig()
    with pytest.raises(typer.BadParameter):
        main._build_backend(
            "slurm",
            cfg,
            slurm_partition=None,
            slurm_time=None,
            slurm_account=None,
            slurm_nodes=None,
            slurm_ntasks=None,
            slurm_cpus_per_task=None,
            slurm_setup=["echo hi"],
            slurm_env_pack=Path("/env.tar.gz"),
            slurm_wheelhouse=None,
            slurm_requirements=None,
            extra_sbatch_options=[],
        )

    with pytest.raises(typer.BadParameter):
        main._build_backend(
            "slurm",
            cfg,
            slurm_partition=None,
            slurm_time=None,
            slurm_account=None,
            slurm_nodes=None,
            slurm_ntasks=None,
            slurm_cpus_per_task=None,
            slurm_setup=[],
            slurm_env_pack=None,
            slurm_wheelhouse=Path("/wheelhouse"),
            slurm_requirements=None,
            extra_sbatch_options=[],
        )


def test_build_backend_slurm_env_pack(tmp_path: Path) -> None:
    """Build Slurm backend with env pack setup commands."""
    cfg = DummyConfig()
    backend = main._build_backend(
        "slurm",
        cfg,
        slurm_partition=None,
        slurm_time=None,
        slurm_account=None,
        slurm_nodes=None,
        slurm_ntasks=None,
        slurm_cpus_per_task=None,
        slurm_setup=[],
        slurm_env_pack=Path("/env.tar.gz"),
        slurm_wheelhouse=None,
        slurm_requirements=None,
        extra_sbatch_options=[],
    )
    assert isinstance(backend, SlurmBackend)
    assert backend.python_executable is not None
