"""GUI extension contracts and discovery utilities."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from importlib import metadata
from importlib.metadata import EntryPoint
from typing import Any, Iterable, Protocol

from .tools import GuiToolSpec


@dataclass(frozen=True)
class GuiRemoteModule:
    """Remote module export bundled by a GUI extension frontend.

    Args:
        module: Module identifier exposed by the extension.
        export: Export name (default: \"default\").
    """

    module: str
    export: str = "default"


@dataclass(frozen=True)
class GuiNavItem:
    """Navigation metadata for extension-provided pages.

    Args:
        path: Router path for the page.
        label: Display label for navigation.
        module: Remote module identifier to load.
        export: Export name within the remote module.
        icon: Optional icon identifier.
        order: Sort order for navigation.
    """

    path: str
    label: str
    module: str
    export: str = "default"
    icon: str | None = None
    order: int = 100


class GuiExtension(Protocol):
    """Protocol that GUI extensions should satisfy.

    Attributes:
        plugin_id: Unique plugin identifier.
        display_name: Human-readable name.
        api_version: API version supported by the extension.
        ui_compat_version: UI compatibility version for the frontend.
        nav_items: Navigation entries exported by the extension.
        remote_modules: Remote module definitions for the frontend.
        router: Optional FastAPI router to mount.
        frontend_dir: Optional path to built frontend assets.
        remote_entry: Optional remote entry filename.
    """

    plugin_id: str
    display_name: str
    api_version: str
    ui_compat_version: str
    nav_items: list[GuiNavItem]
    remote_modules: list[GuiRemoteModule]

    # Optional: FastAPI router instance to mount.
    router: Any | None
    # Optional: path to built frontend assets.
    frontend_dir: str | None
    # Optional: remote entry module filename (within frontend_dir).
    remote_entry: str | None


@dataclass(frozen=True)
class GuiExtensionSpec:
    """Concrete description of a discovered GUI extension.

    Args:
        plugin_id: Unique plugin identifier.
        display_name: Human-readable name.
        api_version: API version supported by the extension.
        ui_compat_version: UI compatibility version for the frontend.
        nav_items: Navigation entries exported by the extension.
        remote_modules: Remote module definitions for the frontend.
        router: Optional FastAPI router to mount.
        frontend_dir: Optional path to built frontend assets.
        remote_entry: Optional remote entry filename.
        plugin: Loaded extension instance.
    """

    plugin_id: str
    display_name: str
    api_version: str
    ui_compat_version: str
    nav_items: list[GuiNavItem]
    remote_modules: list[GuiRemoteModule]
    router: Any | None
    frontend_dir: str | None
    remote_entry: str | None
    plugin: GuiExtension
    tools: tuple[GuiToolSpec, ...] = ()


def _iter_gui_entry_points() -> Iterable[EntryPoint]:
    """Yield entry points registered under the GUI extension group.

    Returns:
        Iterable[EntryPoint]: GUI extension entry points.
    """
    entry_points = metadata.entry_points()
    if hasattr(entry_points, "select"):
        return entry_points.select(group="caddforge.gui_extensions")
    return entry_points.get("caddforge.gui_extensions", [])


def _dev_entries() -> Iterable[EntryPoint]:
    """Keep development and installed providers behind the same failure boundary."""
    for raw in os.environ.get("CADD_FORGE_DEV_GUI_EXTENSIONS", "").split(","):
        target = raw.strip()
        if target:
            yield EntryPoint(name=target, value=target, group="caddforge.gui_extensions")


def _coerce_extension(plugin_obj: Any) -> GuiExtension:
    """Instantiate extension classes if needed.

    Args:
        plugin_obj: Extension instance or class.

    Returns:
        GuiExtension: Instantiated extension object.
    """
    if isinstance(plugin_obj, type):
        return plugin_obj()  # type: ignore[call-arg]
    return plugin_obj


def discover_gui_extensions(*, isolate_failures: bool = False) -> list[GuiExtensionSpec]:
    """Discover installed GUI extensions via entry points or env override.

    Returns:
        list[GuiExtensionSpec]: Discovered extension specifications.
    """
    specs: list[GuiExtensionSpec] = []

    def _register(plugin_obj: GuiExtension) -> None:
        """Register an extension instance into the spec list.

        Args:
            plugin_obj: Extension instance to register.
        """
        try:
            spec = GuiExtensionSpec(
                plugin_id=plugin_obj.plugin_id,
                display_name=plugin_obj.display_name,
                api_version=plugin_obj.api_version,
                ui_compat_version=plugin_obj.ui_compat_version,
                nav_items=list(plugin_obj.nav_items),
                remote_modules=list(plugin_obj.remote_modules),
                router=getattr(plugin_obj, "router", None),
                frontend_dir=getattr(plugin_obj, "frontend_dir", None),
                remote_entry=getattr(plugin_obj, "remote_entry", None),
                plugin=plugin_obj,
                tools=tuple(getattr(plugin_obj, "tools", ()) or ()),
            )
        except AttributeError as exc:
            raise ValueError("GUI extension is missing required attributes.") from exc
        specs.append(spec)

    for entry_point in (*_iter_gui_entry_points(), *_dev_entries()):
        try:
            _register(_coerce_extension(entry_point.load()))
        except (Exception, SystemExit):
            if not isolate_failures:
                raise
            logging.getLogger(__name__).warning("Skipping unavailable GUI extension %s", entry_point.name)

    return specs
