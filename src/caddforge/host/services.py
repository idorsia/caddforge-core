"""Optional in-environment setup providers. Never transfer callbacks across the wire."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

from pydantic_core import to_jsonable_python

from caddforge.config import BaseConfig
from caddforge.core.job import Job
from caddforge.core.tool import ToolSpec


class SetupService(Protocol):
    """The optional workbench.v1 contract. The host alone submits jobs."""

    def describe(self) -> dict[str, Any]: ...

    def validate(self, values: dict[str, Any]) -> tuple[BaseConfig, dict[str, Any]]: ...

    def prepared(self, config: BaseConfig, job: Job, review: dict[str, Any]) -> None: ...


@dataclass(frozen=True)
class ServiceResolution:
    """Bind one description and its provenance to the same validated instance."""

    status: str
    distribution: str | None = None
    version: str | None = None
    provider: SetupService | None = None
    description: dict[str, Any] | None = None


def service(root: Path | None, tool: ToolSpec) -> ServiceResolution | None:
    """Resolve a single trusted implementation only for tools that request it."""
    spec = getattr(tool.plugin, "host_spec", None)
    if not any(
        {"workbench.v1", "editor.v1"}.intersection((*cap.required, *cap.optional))
        for cap in (getattr(spec, name, None) for name in ("setup", "execution", "results"))
        if cap
    ):
        return None
    if root is None:
        return ServiceResolution("workspace_required")
    try:
        entries = metadata.entry_points(group="caddforge.host_services", name="workbench.v1")
        if not entries:
            return ServiceResolution("absent")
        if len(entries) != 1:
            return ServiceResolution("ambiguous")
        (entry,) = entries
        dist = entry.dist
        if dist is None or not all(
            isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+!-]{0,199}", value)
            for value in (dist.name, dist.version)
        ):
            return ServiceResolution("invalid_metadata")
        name, version = dist.name, dist.version
    except (Exception, SystemExit):
        return ServiceResolution("discovery_failed")
    try:
        provider = entry.load()(root, tool)
        if not all(
            callable(getattr(provider, method, None))
            for method in ("describe", "validate", "prepared")
        ):
            return ServiceResolution("invalid_provider", name, version)
    except (Exception, SystemExit):
        return ServiceResolution("load_failed", name, version)
    try:
        description = to_jsonable_python(provider.describe())
        if not isinstance(description, dict):
            return ServiceResolution("invalid_provider", name, version)
        encoded = json.dumps(description, allow_nan=False, sort_keys=True, separators=(",", ":"))
        if len(encoded) > 1024 * 1024:
            return ServiceResolution("description_failed", name, version)
    except (Exception, SystemExit):
        return ServiceResolution("description_failed", name, version)
    return ServiceResolution("ready", name, version, provider, description)
