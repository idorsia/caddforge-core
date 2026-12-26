"""Target-local readiness checks for trusted, installed producer declarations."""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, Field, model_validator

from caddforge.core.port_semantics import Name
from caddforge.core.processes import run_streaming

Target = Literal["planning", "local", "allocated"]


class Requirement(BaseModel):
    """An independently diagnosed dependency, capability or machine constraint."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    name: Name
    kind: Literal[
        "package",
        "python",
        "executable",
        "system",
        "architecture",
        "hardware",
        "editor",
        "presentation",
        "provider",
    ]
    required: bool = Field(default=True, strict=True)
    required_without_input: Name | None = None
    versions: str = ""
    arguments: tuple[str, ...] = ("--version",)
    version_pattern: Name | None = None
    timeout_seconds: float = Field(default=5, gt=0, le=60)
    extra: Name | None = None
    managed_profile: Name | None = None
    remedy: Name
    administrator: bool = False

    @model_validator(mode="after")
    def validate_versions(self) -> Requirement:
        """Use PEP 440 for dependencies and exact identifiers for capabilities."""
        if self.required_without_input and self.required:
            raise ValueError("Conditional requirements must be optional before input binding")
        if self.kind == "executable":
            if Path(self.name).name != self.name:
                raise ValueError("Executable must be a command name")
            if self.versions and not self.version_pattern:
                raise ValueError("Declare how to identify the engine version")
            if self.version_pattern and re.compile(self.version_pattern).groups != 1:
                raise ValueError("Version pattern needs one capture group")
        if self.versions:
            if self.kind not in {"package", "python", "executable"}:
                raise ValueError("Only versioned dependencies support constraints")
            SpecifierSet(self.versions)
        return self


class Requirements(BaseModel):
    """Absent targets are unqualified. An explicit empty tuple declares no dependencies."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    planning: tuple[Requirement, ...] | None = None
    local: tuple[Requirement, ...] | None = None
    allocated: tuple[Requirement, ...] | None = None


class Observation(BaseModel):
    """One observation, including its installation or administrative remedy."""

    requirement: Requirement
    status: Literal["ready", "missing", "incompatible", "failed", "timeout", "unknown"]
    observed: str | None = None


class Readiness(BaseModel):
    """Current observations apply only to this target, never to a different worker."""

    target: Target
    status: Literal["ready", "blocked", "unknown"]
    reason: str | None = None
    checks: tuple[Observation, ...] = ()


def _binary(requirement: Requirement) -> tuple[str, str | None]:
    executable = shutil.which(requirement.name)
    if not executable:
        return "missing", None
    with TemporaryDirectory(prefix="caddforge-check-") as directory:
        root = Path(directory)
        result = run_streaming(
            [str(Path(executable).absolute()), *requirement.arguments],
            cwd=root,
            stdout_path=root / "stdout",
            stderr_path=root / "stderr",
            timeout=requirement.timeout_seconds,
            kill_process_group_on_timeout=True,
        )
        if requirement.version_pattern and any(
            (root / stream).stat().st_size > 65536 for stream in ("stdout", "stderr")
        ):
            return "unknown", None
    if result.returncode:
        return "failed", None
    # Do not expose stdout, local paths or environment variables in the protocol.
    if not requirement.version_pattern:
        return "ready", None
    versions = set(re.findall(requirement.version_pattern, result.stdout + "\n" + result.stderr))
    if len(versions) != 1:
        return "unknown", None
    return "ready", str(Version(versions.pop()))


def _observe(requirement: Requirement, capabilities: frozenset[str]) -> Observation:
    kind = requirement.kind
    observed = None
    status = "ready"
    try:
        if kind == "package":
            version = metadata.metadata(requirement.name).get("Version")
            if not version:
                status = "unknown"
            else:
                observed = str(Version(version))
        elif kind == "python":
            observed = platform.python_version()
        elif kind == "executable":
            status, observed = _binary(requirement)
        elif kind in {"system", "architecture"}:
            observed = platform.system() if kind == "system" else platform.machine()
            if observed != requirement.name:
                status = "incompatible"
        elif f"{kind}:{requirement.name}" not in capabilities:
            status = "unknown" if kind == "hardware" else "missing"
        if status == "ready" and requirement.versions:
            if not observed:
                status = "unknown"
            elif Version(observed) not in SpecifierSet(requirement.versions):
                status = "incompatible"
    except metadata.PackageNotFoundError:
        status = "missing"
    except InvalidVersion:
        status = "unknown"
    except subprocess.TimeoutExpired:
        status = "timeout"
    except (OSError, ValueError):
        status = "failed"
    return Observation(requirement=requirement, status=status, observed=observed)


def readiness(
    requirements: Requirements | None,
    target: Target,
    *,
    capabilities: frozenset[str] = frozenset(),
    on_allocated_worker: bool = False,
    bound_inputs: frozenset[str] | None = None,
) -> Readiness:
    """Probe afresh on the owning host. Never substitute login-node observations.

    Only the trusted worker adapter may supply allocation and hardware evidence.
    Commands come exclusively from installed producers, never a protocol payload.
    """
    if target not in ("planning", "local", "allocated"):
        raise ValueError("Unknown target")
    if target == "allocated" and not on_allocated_worker:
        return Readiness(target=target, status="unknown", reason="worker_unavailable")
    if target != "allocated" and on_allocated_worker:
        return Readiness(target=target, status="unknown", reason="wrong_target")
    selected = getattr(requirements, target, None)
    if selected is None:
        return Readiness(target=target, status="unknown", reason="undeclared_target")
    checks = tuple(_observe(item, capabilities) for item in selected)
    blockers = [
        item.status
        for item in checks
        if item.status != "ready"
        and (
            item.requirement.required
            or (
                bound_inputs is not None
                and item.requirement.required_without_input
                and item.requirement.required_without_input not in bound_inputs
            )
        )
    ]
    status = "ready"
    if blockers:
        status = (
            "blocked"
            if any(s in {"missing", "incompatible", "failed"} for s in blockers)
            else "unknown"
        )
    return Readiness(target=target, status=status, checks=checks)
