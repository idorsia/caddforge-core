"""Declarative, framework-independent contracts for the scientific workbench."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class GuiFieldGroup:
    """Arrange existing configuration fields without copying their definitions.

    Groups use top-level Pydantic field names; nested models render recursively. Unassigned fields remain available in
    the generated advanced form; grouping never changes validation or defaults.
    """

    title: str
    fields: tuple[str, ...]
    step: Literal["inputs", "method"] = "method"
    description: str = ""
    advanced: bool = False
    show_when: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GuiEditorSpec:
    """A specialized setup step mounted inside the host-owned job builder.

    The module must export a mount(host, context) function returning an object
    with update(context) and dispose() methods. ``context`` supplies the draft,
    onChange, errors, AbortSignal, API services, and shared UI primitives.
    """

    id: str
    title: str
    module: str
    export: str = "mount"
    config_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.id in {"inputs", "method", "compute", "review"} or not self.id or "/" in self.id:
            raise ValueError("Editor ID must be unique and must not replace a standard step")
        if (
            self.module.startswith("/")
            or ".." in self.module.split("/")
            or not self.module.endswith(".js")
        ):
            raise ValueError(
                "Editor module must be a relative JavaScript asset within its extension"
            )


@dataclass(frozen=True)
class GuiResultColumn:
    """A declared result column; units and numeric meaning come from the producer."""

    key: str
    label: str
    type: Literal["string", "number"] = "string"
    unit: str | None = None
    ascending: bool = True


@dataclass(frozen=True)
class GuiResultView:
    """Declare a result capability using canonical Result.paths keys."""

    kind: Literal["metrics", "table", "poses", "images", "network", "timeseries", "trajectory"]
    title: str = "Results"
    path_key: str | None = None
    columns: tuple[GuiResultColumn, ...] = ()


@dataclass(frozen=True)
class GuiResultActionSpec:
    """Build a reviewable draft from committed results without submitting a job."""

    id: str
    title: str
    target_tool_id: str
    config_builder: Callable[..., dict[str, Any]] = field(repr=False)

    def __post_init__(self) -> None:
        if not self.id or not self.id.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Result action ID must be a simple identifier")
        parts = self.target_tool_id.split("/")
        if len(parts) != 2 or not all(parts) or ".." in self.target_tool_id:
            raise ValueError("Result action target must be a section/tool identifier")


@dataclass(frozen=True)
class GuiToolSpec:
    """Expose one installed section/tool through the common workbench.

    Normal tools need only this metadata and their existing configuration and
    artifact ports. Scientific adapters stay in plugins and return JSON-friendly
    analysis records; the GUI owns pagination, file authorization and rendering.
    """

    tool_id: str
    title: str
    description: str
    category: str = ""
    icon: str = "tools"
    groups: tuple[GuiFieldGroup, ...] = ()
    results: tuple[GuiResultView, ...] = ()
    editors: tuple[GuiEditorSpec, ...] = ()
    analysis_adapter: Callable[..., dict[str, Any]] | None = field(default=None, repr=False)
    config_preparer: Callable[..., dict[str, Any]] | None = field(default=None, repr=False)
    job_preparer: Callable[..., None] | None = field(default=None, repr=False)
    backends: tuple[str, ...] = ("local", "slurm")
    contract_version: int = 2
    result_actions: tuple[GuiResultActionSpec, ...] = ()

    def __post_init__(self) -> None:
        """Reject ambiguous identifiers and incompatible metadata early."""
        parts = self.tool_id.split("/")
        if len(parts) != 2 or not all(parts) or any(".." in part for part in parts):
            raise ValueError("GUI tool_id must be an installed section/tool identifier")
        if self.contract_version != 2:
            raise ValueError("Unsupported GUI tool contract version")
        actions = [action.id for action in self.result_actions]
        if len(set(actions)) != len(actions):
            raise ValueError("GUI result action IDs must be unique within a tool")
        identifiers = [editor.id for editor in self.editors]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("GUI editor IDs must be unique within a tool")
