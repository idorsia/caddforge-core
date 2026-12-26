"""Optional, serializable producer declarations for portable artifact binding."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import ConfigDict, Field, StringConstraints
from pydantic.dataclasses import dataclass

Name = Annotated[str, StringConstraints(strict=True, pattern=r"^\S([\s\S]*\S)?$")]
_SCHEMA = ConfigDict(extra="forbid")


@dataclass(frozen=True, config=_SCHEMA)
class Cardinality:
    """Inclusive limits. An absent upper bound means unlimited."""

    minimum: int = Field(default=1, ge=0, strict=True)
    maximum: int | None = Field(default=1, ge=1, strict=True)

    def __post_init__(self) -> None:
        if self.maximum is not None and self.maximum < self.minimum:
            raise ValueError("Maximum must cover minimum")

    def accepts(self, count: int) -> bool:
        """Check an observed item or record count."""
        return self.minimum <= count and (self.maximum is None or count <= self.maximum)


@dataclass(frozen=True, config=_SCHEMA)
class InputSemantics:
    """Role and constraints on a selected input, independent of config defaults."""

    role: Name
    formats: tuple[Name, ...] = Field(min_length=1)
    binding: Literal["file", "files", "value", "values", "selector"] = "file"
    items: Cardinality = Cardinality()
    records_per_item: Cardinality = Cardinality()
    ordered: bool = False
    alternative_group: Name | None = None
    group_rule: Literal["exactly_one", "at_most_one"] = "exactly_one"
    paired_group: Name | None = None
    preparation: Literal["required", "optional", "forbidden"] = "forbidden"
    constraints: tuple[Name, ...] = ()

    def __post_init__(self) -> None:
        if self.binding in ("file", "value") and self.items.maximum != 1:
            raise ValueError("Scalar bindings accept at most one item")


@dataclass(frozen=True, config=_SCHEMA)
class Column:
    """A named field in a producer's table or mapping manifest."""

    name: Name
    role: Name
    unit: Name | None = None
    ranking: Literal["ascending", "descending"] | None = None


@dataclass(frozen=True, config=_SCHEMA)
class OutputSemantics:
    """Describe retained files and the identities needed to incorporate their records."""

    role: Name
    format: Name
    representation: Literal["table", "structure", "pose", "trajectory", "artifact"]
    purpose: Literal["primary", "intermediate", "diagnostic"] = "primary"
    items: Cardinality = Cardinality()
    records_per_item: Cardinality = Cardinality()
    ordering: Literal["source", "rank", "time", "unspecified"] = "unspecified"
    columns: tuple[Column, ...] = ()
    unit: Name | None = None
    coordinate_frame: Name | None = None
    topology_port: Name | None = None
    receptor: Literal["static", "flexible"] | None = None
    reusable: bool = False

    def __post_init__(self) -> None:
        if len({column.name for column in self.columns}) != len(self.columns):
            raise ValueError("Duplicate column names")
        if self.representation == "trajectory" and not self.topology_port:
            raise ValueError("Declare the associated topology port")
        if self.representation == "pose" and not self.receptor:
            raise ValueError("Declare the receptor policy")
