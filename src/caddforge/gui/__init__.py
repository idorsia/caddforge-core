"""GUI extension contracts and helpers for CADDForge."""

from .extensions import (
    GuiExtension,
    GuiExtensionSpec,
    GuiNavItem,
    GuiRemoteModule,
    discover_gui_extensions,
)
from .tools import (
    GuiEditorSpec,
    GuiFieldGroup,
    GuiInputChoiceSpec,
    GuiPreparationSpec,
    GuiResultActionSpec,
    GuiResultColumn,
    GuiResultView,
    GuiToolSpec,
)

__all__ = [
    "GuiEditorSpec",
    "GuiExtension",
    "GuiExtensionSpec",
    "GuiFieldGroup",
    "GuiInputChoiceSpec",
    "GuiPreparationSpec",
    "GuiNavItem",
    "GuiRemoteModule",
    "GuiResultActionSpec",
    "GuiResultColumn",
    "GuiResultView",
    "GuiToolSpec",
    "discover_gui_extensions",
]
