"""Trusted login-node profiles and digest-bound worker environments."""

from __future__ import annotations

import json
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from pydantic import BaseModel, ConfigDict, Field

from caddforge.config import BaseConfig
from caddforge.core.execution_state import submission_lock
from caddforge.core.filesystem import atomic_write_json, copy_verified, file_sha256
from caddforge.core.pack_info import inspect_env_pack

from .assets import ProtocolError
from .readiness import Requirements, readiness


class Profile(BaseModel):
    """A site-approved resource tuple. Clients can only select its name."""

    model_config = ConfigDict(extra="forbid")
    archive: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    partition: str = Field(pattern=r"^[\w.-]+$")
    account: str = Field(pattern=r"^[\w.-]+$")
    minutes: int = Field(strict=True, gt=0)
    cpus: int = Field(default=1, strict=True, gt=0)
    memory_mb: int = Field(strict=True, gt=0)
    gpus: int = Field(default=0, strict=True, ge=0)
    cache: bool = Field(default=True, strict=True)
    cache_dir: Path | None = None


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    backend: Literal["slurm"]
    profile: str = Field(min_length=1, max_length=128)


def login(root: Path) -> dict[str, Any]:
    missing = [name for name in ("sbatch", "squeue", "sacct", "scancel") if not shutil.which(name)]
    path = root / "profiles.json"
    profiles = sorted(json.loads(path.read_text())) if path.exists() else []
    return dict(
        target="login",
        missing=missing,
        profiles=profiles,
        status="ready" if profiles and not missing else "blocked",
    )


def policy(
    root: Path,
    params: dict[str, Any],
    distribution: str,
    requirements: Requirements,
    inputs: dict[str, Any],
) -> tuple[BaseConfig, Any]:
    base = BaseConfig(job_name="host", registry_path=root / "registry.sqlite")
    if params.get("compute", "local") == "local":
        return base, "local"
    selection = Selection.model_validate(params["compute"])
    site = login(root)
    if site["status"] != "ready" or selection.profile not in site["profiles"]:
        raise ProtocolError("login_not_ready")
    profile = Profile.model_validate(
        json.loads((root / "profiles.json").read_text())[selection.profile]
    )
    if not profile.archive.is_absolute() or requirements.allocated is None:
        raise ProtocolError("unsupported_worker")
    packages = {
        canonicalize_name(name): metadata.version(name) for name in ("caddforge-core", distribution)
    }
    engines = [r for r in requirements.allocated if r.kind == "package"]
    try:
        info = inspect_env_pack(profile.archive, [*packages, *(r.name for r in engines)])
    except (OSError, ValueError) as exc:
        raise ProtocolError("invalid_pack") from exc
    versions = info["packages"]
    if (
        info["sha256"] != profile.sha256
        or not info["architecture"]
        or not info["platform"]
        or not str(versions["python"]).startswith(
            f"{sys.version_info.major}.{sys.version_info.minor}."
        )
        or any(versions[k] != v for k, v in packages.items())
    ):
        raise ProtocolError("incompatible_pack")
    for req in engines:
        version = versions[canonicalize_name(req.name)]
        if (
            req.required or req.required_without_input and req.required_without_input not in inputs
        ) and (not version or version not in SpecifierSet(req.versions)):
            raise ProtocolError("incompatible_engine")
    # Never replace an existing object. Retiring a profile leaves queued attempts intact.
    target = root / "packs" / profile.sha256 / "environment.tar.gz"
    with submission_lock(target.parent):
        if not target.exists():
            copy_verified(profile.archive, target)
        if file_sha256(target) != profile.sha256:
            raise ProtocolError("invalid_pin")
    options = [f"--mem={profile.memory_mb}M"]
    if profile.gpus:
        options.append(f"--gpus={profile.gpus}")
    config = BaseConfig.model_validate(
        {
            **base.model_dump(),
            "backend": "slurm",
            "slurm_partition": profile.partition,
            "slurm_account": profile.account,
            "slurm_time": str(profile.minutes),
            "slurm_cpus_per_task": profile.cpus,
            "sbatch_options": options,
            "slurm_env_pack_path": target,
            "slurm_env_cache_enabled": profile.cache,
            "slurm_env_cache_dir": profile.cache_dir,
        }
    )
    return config, {
        **selection.model_dump(),
        "resources": profile.model_dump(exclude={"archive", "cache_dir"}),
        "pack": info,
        "required_versions": packages,
        "requirements": requirements.model_dump(mode="json"),
        "bound_inputs": sorted(inputs),
    }


def probe(root: Path, attempt: str, compute: dict[str, Any]) -> None:
    """Run inside the pinned interpreter before invoking producer code."""
    import os

    pack = compute["pack"]
    report = readiness(
        Requirements.model_validate(compute["requirements"]),
        "allocated",
        on_allocated_worker=True,
        bound_inputs=frozenset(compute["bound_inputs"]),
    )
    compatible = (
        platform.system().lower() == pack["platform"]
        and platform.machine() == pack["architecture"]
        and platform.python_version() == pack["packages"]["python"]
        and all(metadata.version(k) == v for k, v in compute["required_versions"].items())
    )
    atomic_write_json(
        root / f"worker-readiness-{attempt}.json",
        dict(
            compatible=compatible,
            cache=os.environ.get("CADDFORGE_PACK_OUTCOME"),
            sha256=pack["sha256"],
            readiness=report.model_dump(mode="json"),
        ),
    )
    if not compatible or report.status != "ready":
        raise RuntimeError("Allocated worker does not match reviewed environment")
