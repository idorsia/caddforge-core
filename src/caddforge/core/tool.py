"""Plugin-facing tool interface and helper dataclasses."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, Type

from caddforge.config import BaseConfig

from .artifacts import InputPort, OutputPort, SplitContract
from .job_resume import ToolResumeSpec
from .workflow import Workflow


class ToolPlugin(Protocol):
    """Protocol that tool plugins should satisfy.

    Attributes:
        section: Section/group name for CLI organization.
        name: Tool name within its section.
        config_cls: Pydantic config model used by the tool.
        workflow_cls: Workflow class executed by the tool.
    """

    section: str
    name: str
    config_cls: Type[BaseConfig]
    workflow_cls: Type[Workflow]
    input_ports: tuple[InputPort, ...] = ()
    output_ports: tuple[OutputPort, ...] = ()
    split_contracts: tuple[SplitContract, ...] = ()
    resume_spec: ToolResumeSpec | None = None
    input_fingerprint: Callable[[BaseConfig], dict[str, str]] | None = None


@dataclass(frozen=True)
class ToolSpec:
    """Concrete description of a discovered tool plugin.

    Args:
        section: Section/group name for CLI organization.
        name: Tool name within its section.
        config_cls: Pydantic config model used by the tool.
        workflow_cls: Workflow class executed by the tool.
        plugin: Loaded plugin instance.
    """

    section: str
    name: str
    config_cls: Type[BaseConfig]
    workflow_cls: Type[Workflow]
    plugin: ToolPlugin
