"""Plugin discovery utilities for caddforge tools."""

from __future__ import annotations

import importlib
import os
from importlib import metadata
from importlib.metadata import EntryPoint
from typing import Dict, Iterable, List

from caddforge.core.tool import ToolPlugin, ToolSpec


def _iter_tool_entry_points() -> Iterable[EntryPoint]:
    """Yield entry points registered under the `caddforge.tools` group.

    Returns:
        Iterable[EntryPoint]: Tool entry points for discovery.
    """
    entry_points = metadata.entry_points()
    if hasattr(entry_points, "select"):  # Python 3.10+
        return entry_points.select(group="caddforge.tools")
    return entry_points.get("caddforge.tools", [])


def _iter_dev_plugins() -> List[ToolPlugin]:
    """Allow loading plugins from env var for dev/editable workflows.

    Returns:
        list[ToolPlugin]: Loaded plugin instances from the dev env override.
    """
    raw = os.environ.get("CADD_FORGE_DEV_PLUGINS")
    if not raw:
        return []

    plugins: List[ToolPlugin] = []
    for item in raw.split(","):
        target = item.strip()
        if not target:
            continue
        module_name, _, attr = target.partition(":")
        if not module_name or not attr:
            raise ValueError(f"Invalid dev plugin spec '{target}', expected module:attribute.")
        module = importlib.import_module(module_name)
        plugin_obj = getattr(module, attr)
        plugins.append(_coerce_plugin(plugin_obj))
    return plugins


def _coerce_plugin(plugin_obj) -> ToolPlugin:
    """Instantiate plugin classes if needed.

    Args:
        plugin_obj: Plugin instance or class.

    Returns:
        ToolPlugin: Instantiated plugin.
    """
    if isinstance(plugin_obj, type):
        return plugin_obj()  # type: ignore[call-arg]
    return plugin_obj


def discover_tools() -> Dict[str, Dict[str, ToolSpec]]:
    """Discover installed tools via Python entry points or env override.

    Returns a nested mapping: {section: {tool_name: ToolSpec}}.
    """
    tools: Dict[str, Dict[str, ToolSpec]] = {}

    def _register(plugin_obj) -> None:
        """Register a plugin instance into the section mapping.

        Args:
            plugin_obj: Plugin instance to register.
        """
        try:
            section = getattr(plugin_obj, "section", plugin_obj.name)
            name = plugin_obj.name
            config_cls = plugin_obj.config_cls
            workflow_cls = plugin_obj.workflow_cls
        except AttributeError as exc:
            raise ValueError("Plugin is missing required attributes.") from exc

        section_map = tools.setdefault(section, {})
        section_map[name] = ToolSpec(
            section=section,
            name=name,
            config_cls=config_cls,
            workflow_cls=workflow_cls,
            plugin=plugin_obj,
        )

    for entry_point in _iter_tool_entry_points():
        plugin_obj = _coerce_plugin(entry_point.load())
        _register(plugin_obj)

    for plugin_obj in _iter_dev_plugins():
        _register(plugin_obj)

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
