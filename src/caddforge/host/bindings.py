"""Structural checks on producer-inspected input items."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from caddforge.core.artifacts import InputPort
from caddforge.core.port_semantics import Cardinality, Name


class Item(BaseModel):
    """Format and ordered source record IDs verified by the producer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: Name
    records: tuple[Name, ...]
    prepared: bool = Field(default=False, strict=True)
    pair_id: Name | None = None


def _require_count(name: str, count: int, limits: Cardinality) -> None:
    if count < limits.minimum or (limits.maximum is not None and count > limits.maximum):
        raise ValueError(f"{name}: invalid count {count}, expected {limits}")


def validate_bindings(ports: Sequence[InputPort], bindings: Mapping[str, Sequence[Item]]) -> None:
    """Check cardinalities, exclusive choices and explicit pairing without reordering."""
    if len({p.name for p in ports}) != len(ports):
        raise ValueError("Duplicate input name")
    if bindings.keys() - {p.name for p in ports}:
        raise ValueError("Unknown input")
    choices: dict[str, str] = {}
    selected: set[str] = set()
    pairs: dict[str, tuple[str | None, ...]] = {}
    for port in ports:
        spec = port.semantics
        if spec is None:
            raise ValueError(f"{port.name}: missing semantics")
        if spec.binding == "selector" and not port.runtime_selector:
            raise ValueError(f"{port.name}: missing selector")
        items = bindings.get(port.name, ())
        group = spec.alternative_group
        if group:
            if choices.setdefault(group, spec.group_rule) != spec.group_rule:
                raise ValueError(f"{group}: inconsistent rules")
            if items:
                if group in selected:
                    raise ValueError(f"{group}: mutually exclusive inputs")
                selected.add(group)
        if not items:
            if port.required and not group:
                raise ValueError(f"{port.name}: missing input")
            continue
        _require_count(port.name, len(items), spec.items)
        if spec.paired_group:
            keys = tuple(item.pair_id for item in items)
            if (
                None in keys
                or len(set(keys)) != len(keys)
                or pairs.setdefault(spec.paired_group, keys) != keys
            ):
                raise ValueError(f"{port.name}: ambiguous or mismatched pairs")
        for item in items:
            if item.format not in spec.formats:
                raise ValueError(f"{port.name}: unsupported format")
            _require_count(port.name, len(item.records), spec.records_per_item)
            if (item.prepared and spec.preparation == "forbidden") or (
                not item.prepared and spec.preparation == "required"
            ):
                raise ValueError(f"{port.name}: incompatible preparation")
    for group, rule in choices.items():
        if rule == "exactly_one" and group not in selected:
            raise ValueError(f"{group}: select one input")
