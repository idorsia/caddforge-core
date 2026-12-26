"""Plugin discovery utilities for caddforge tools."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import metadata
from importlib.metadata import EntryPoint

from caddforge.core.tool import ToolSpec


def _iter_tool_entry_points() -> Iterable[EntryPoint]:
    """Yield entry points registered under the `caddforge.tools` group.

    Returns:
        Iterable[EntryPoint]: Tool entry points for discovery.
    """
    entry_points = metadata.entry_points()
    if hasattr(entry_points, "select"):  # Python 3.10+
        return entry_points.select(group="caddforge.tools")
    return entry_points.get("caddforge.tools", [])


@dataclass(frozen=True)
class Provider:
    """Origin of one installed or development registration."""

    entry_point: str
    distribution: str | None = None
    version: str | None = None


@dataclass(frozen=True)
class Diagnostic:
    """Portable failure detail excluding local paths and exception messages."""

    code: str
    provider: Provider
    tool_id: str | None = None
    error_type: str | None = None


@dataclass(frozen=True)
class Registration:
    """An unambiguous tool and its provenance."""

    tool: ToolSpec
    provider: Provider


def _providers(diagnostics: list[Diagnostic]) -> Iterable[EntryPoint]:
    try:
        entries = list(_iter_tool_entry_points())
    except Exception:  # noqa: BLE001 - bad metadata can break aggregate discovery
        entries = []
        for dist in metadata.distributions():
            provider = Provider("entry_points.txt")
            try:
                provider = Provider("entry_points.txt", dist.name, dist.version)
                entries.extend(dist.entry_points.select(group="caddforge.tools"))
            except Exception as exc:  # noqa: BLE001 - isolate unreadable distributions
                diagnostics.append(
                    Diagnostic("invalid_metadata", provider, error_type=type(exc).__name__)
                )
    yield from entries
    for target in os.environ.get("CADD_FORGE_DEV_PLUGINS", "").split(","):
        if target.strip():
            yield EntryPoint(name=target.strip(), value=target.strip(), group="caddforge.tools")


def scan_tools() -> tuple[dict[str, Registration], list[Diagnostic]]:
    """Isolate provider failures and quarantine every claim to a duplicate ID."""
    claims: dict[str, list[Provider]] = {}
    tools: dict[str, Registration] = {}
    diagnostics: list[Diagnostic] = []
    for entry in _providers(diagnostics):
        provider = Provider(entry.name)
        key = None
        try:
            dist = getattr(entry, "dist", None)
            if dist is not None:
                provider = Provider(entry.name, dist.name, dist.version)
            plugin = entry.load()
            if isinstance(plugin, type):
                plugin = plugin()
            name = plugin.name
            section = getattr(plugin, "section", name)
            if any(not isinstance(x, str) or not x.strip() or "/" in x for x in (section, name)):
                raise ValueError("Invalid tool ID")
            key = f"{section}/{name}"
            claims.setdefault(key, []).append(provider)
            spec = ToolSpec(section, name, plugin.config_cls, plugin.workflow_cls, plugin)
            tools[key] = Registration(spec, provider)
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - isolate third-party providers
            diagnostics.append(Diagnostic("provider_failed", provider, key, type(exc).__name__))
    for key, providers in claims.items():
        if len(providers) > 1:
            tools.pop(key, None)
            diagnostics.extend(Diagnostic("duplicate_id", origin, key) for origin in providers)
    return tools, diagnostics


def discover_tools() -> dict[str, dict[str, ToolSpec]]:
    """Return the traditional nested mapping of healthy tools for CLI and Python."""
    registrations, diagnostics = scan_tools()
    for issue in diagnostics:
        logging.getLogger(__name__).warning("Tool discovery: %s", issue)
    tools: dict[str, dict[str, ToolSpec]] = {}
    for registration in registrations.values():
        tool = registration.tool
        tools.setdefault(tool.section, {})[tool.name] = tool
    return tools


def get_tool(section: str, name: str) -> ToolSpec:
    """Return the tool spec for a given section/tool name.

    Args:
        section: Section/group name.
        name: Tool name within the section.

    Returns:
        ToolSpec: Discovered tool specification.

    Raises:
        KeyError: If the section or tool name is not registered.
    """
    tools = discover_tools()
    if section not in tools:
        raise KeyError(f"No section registered with name '{section}'.")
    if name not in tools[section]:
        raise KeyError(f"No tool registered with name '{name}' in section '{section}'.")
    return tools[section][name]
