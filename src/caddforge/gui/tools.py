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
class GuiInputChoiceSpec:
    """Mutually exclusive input alternatives; inactive values live only in drafts."""

    id: str
    title: str
    alternatives: tuple[GuiFieldGroup, ...]

    def __post_init__(self) -> None:
        if not self.id or len(self.alternatives) < 2 or any(not a.fields for a in self.alternatives):
            raise ValueError("Input choices require an ID and at least two alternatives")
        fields = [name for group in self.alternatives for name in group.fields]
        if len(fields) != len(set(fields)):
            raise ValueError("Input alternatives must use distinct fields")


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

    kind: Literal["metrics", "table", "poses", "images", "network", "timeseries", "trajectory", "structure", "matrix", "alignments"]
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
    source_statuses: tuple[str, ...] = ("COMPLETED",)

    def __post_init__(self) -> None:
        if not self.id or not self.id.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Result action ID must be a simple identifier")
        parts = self.target_tool_id.split("/")
        if len(parts) != 2 or not all(parts) or ".." in self.target_tool_id:
            raise ValueError("Result action target must be a section/tool identifier")


@dataclass(frozen=True)
class GuiPreparationSpec:
    """Declare an optional upstream tool and exact output-to-input port bindings."""

    id: str
    title: str
    tool_id: str
    target_input: str
    output_bindings: dict[str, str]
    provider_input: str = "structure"
    compatibility: Callable[[dict[str, Any]], list[str]] | None = field(default=None, repr=False)
    defaults: Callable[[dict[str, Any]], dict[str, Any]] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        parts = self.tool_id.split("/")
        if (
            not self.id
            or not self.id.replace("-", "").replace("_", "").isalnum()
            or len(parts) != 2
            or not all(parts)
            or ".." in self.tool_id
        ):
            raise ValueError("Preparation requires a simple ID and a section/tool provider")
        if not self.output_bindings:
            raise ValueError("Preparation requires declared output bindings")
        if len(set(self.output_bindings.values())) != len(self.output_bindings):
            raise ValueError("Preparation outputs must bind distinct consumer ports")


@dataclass(frozen=True)
class GuiSettingsSpec:
    """Host-rendered structured controls for an existing settings mapping."""

    config_field: str
    title: str
    describe: Callable[[dict[str, Any]], dict[str, Any]] = field(repr=False)
    managed_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.config_field or not self.title or not callable(self.describe):
            raise ValueError("Structured settings require a field, title and provider")
        if len(set(self.managed_fields)) != len(self.managed_fields):
            raise ValueError("Structured settings managed fields must be unique")


@dataclass(frozen=True)
class GuiSetupWarning:
    """An informational warning shown throughout the tool's setup."""

    title: str
    message: str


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
    input_choices: tuple[GuiInputChoiceSpec, ...] = ()
    review_adapter: Callable[..., dict[str, Any]] | None = field(default=None, repr=False)
    terminal_diagnostics: bool = False
    fixed_fields: dict[str, Any] = field(default_factory=dict)
    preparations: tuple[GuiPreparationSpec, ...] = ()
    catalog_visible: bool = True
    settings: tuple[GuiSettingsSpec, ...] = ()
    setup_warnings: Callable[[], tuple[GuiSetupWarning, ...]] | None = field(default=None, repr=False)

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
        preparation_ids = [spec.id for spec in self.preparations]
        if len(preparation_ids) != len(set(preparation_ids)):
            raise ValueError("GUI preparation IDs must be unique within a tool")
        settings_fields = [spec.config_field for spec in self.settings]
        if len(settings_fields) != len(set(settings_fields)):
            raise ValueError("Structured settings fields must be unique within a tool")
        owned_settings = [key for spec in self.settings for key in (spec.config_field, *spec.managed_fields)]
        if len(owned_settings) != len(set(owned_settings)):
            raise ValueError("Structured settings controls must have unique field ownership")
