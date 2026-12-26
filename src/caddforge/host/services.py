"""Optional in-environment setup providers. Never transfer callbacks across the wire."""

from __future__ import annotations

import logging
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

from caddforge.config import BaseConfig
from caddforge.core.job import Job
from caddforge.core.tool import ToolSpec

from .assets import ProtocolError


class SetupService(Protocol):
    """The optional workbench.v1 contract. The host alone submits jobs."""

    def describe(self) -> dict[str, Any]: ...

    def validate(self, values: dict[str, Any]) -> tuple[BaseConfig, dict[str, Any]]: ...

    def prepared(self, config: BaseConfig, job: Job, review: dict[str, Any]) -> None: ...


def service(root: Path, tool: ToolSpec) -> SetupService | None:
    """Resolve a single trusted implementation only for tools that request it."""
    spec = getattr(tool.plugin, "host_spec", None)
    if not any(
        "workbench.v1" in (*cap.required, *cap.optional)
        for cap in (getattr(spec, name, None) for name in ("setup", "execution", "results"))
        if cap
    ):
        return None
    try:
        entries = metadata.entry_points(group="caddforge.host_services", name="workbench.v1")
        if len(entries) != 1:
            return None
        (entry,) = entries
        provider = entry.load()(root, tool)
        if not all(
            callable(getattr(provider, name, None)) for name in ("describe", "validate", "prepared")
        ):
            raise ProtocolError("invalid_provider")
        return provider
    except (Exception, SystemExit):
        logging.getLogger(__name__).exception("Optional setup service unavailable")
        return None
