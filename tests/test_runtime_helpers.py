from __future__ import annotations

from pathlib import Path

from caddforge.config import BaseConfig
from caddforge.core.runtime_helpers import (
    build_slurm_backend_from_config,
    detect_available_backends,
    normalize_registry_path,
)


class DummyConfig(BaseConfig):
    pass


def test_detect_available_backends_local_only() -> None:
    result = detect_available_backends(which=lambda _cmd: None)
    assert result["available"] == ["local"]
    assert result["details"]["slurm"]["available"] is False


def test_detect_available_backends_with_slurm() -> None:
    result = detect_available_backends(which=lambda _cmd: "/usr/bin/tool")
    assert "local" in result["available"]
    assert "slurm" in result["available"]


def test_build_slurm_backend_from_config_env_pack(tmp_path: Path) -> None:
    env_pack = tmp_path / "env.tar.gz"
    env_pack.write_bytes(b"pack")
    cfg = DummyConfig(slurm_env_pack_path=env_pack)
    normalize_registry_path(cfg)
    backend = build_slurm_backend_from_config(cfg)
    assert backend.python_executable == "$CADD_FORGE_ENV_ROOT/bin/python"
    assert backend.env_pack_path == env_pack.resolve()
    assert backend.env_cache_enabled is True
    assert backend.setup_commands == []


def test_build_slurm_backend_from_config_custom_env_cache(tmp_path: Path) -> None:
    env_pack = tmp_path / "env.tar.gz"
    env_pack.write_bytes(b"pack")
    cache_dir = tmp_path / "node-cache"
    cfg = DummyConfig(
        slurm_env_pack_path=env_pack,
        slurm_env_cache_enabled=False,
        slurm_env_cache_dir=cache_dir,
    )
    normalize_registry_path(cfg)
    backend = build_slurm_backend_from_config(cfg)
    assert backend.env_cache_enabled is False
    assert backend.env_cache_dir == cache_dir
