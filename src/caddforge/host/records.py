"""Record-level evidence from committed producer manifests."""

from __future__ import annotations

from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from caddforge.core.port_semantics import Name, OutputSemantics

Index = Annotated[int, Field(strict=True, ge=1)]


class Record(BaseModel):
    """A retained record. Handles are opaque and record positions are one-based."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact: Name
    position: Index
    status: Literal["complete", "partial", "failed"] = "complete"
    identity: Literal["verified", "unknown", "ambiguous"] = "unknown"
    source_ids: tuple[Name, ...] = ()
    derived_id: Name | None = None
    coordinate_frame: Name | None = None
    receptor_state: Name | None = None
    topology: Name | None = None
    atom_mapping: Name | None = None
    frame_mapping: Name | None = None
    time_unit: Name | None = None
    time: float | None = Field(default=None, allow_inf_nan=False)


class Association(BaseModel):
    """A producer-verified mapping or an explanation for retention only."""

    model_config = ConfigDict(frozen=True)
    record: Record
    blockers: tuple[str, ...]

    @property
    def incorporable(self) -> bool:
        return not self.blockers


def assess_records(
    semantics: OutputSemantics | None,
    records: tuple[Record, ...],
    *,
    sources: frozenset[str],
    associations: dict[str, frozenset[str]] | None = None,
) -> tuple[Association, ...]:
    """Check a complete output before pagination against trusted source and handle sets.

    Producers attest scientific correspondence, including receptor state and atom order.
    This structural check cannot establish it from filenames or record positions.
    """
    known = associations or {}
    ids = Counter(row.derived_id for row in records)
    positions = Counter((row.artifact, row.position) for row in records)
    counts = Counter(row.artifact for row in records)
    results = []
    for row in records:
        reasons = []
        if semantics is None:
            reasons.append("undeclared_port")
        if row.status != "complete":
            reasons.append(row.status)
        if row.identity != "verified":
            reasons.append("unverified_identity")
        if not row.source_ids or not sources.issuperset(row.source_ids):
            reasons.append("unknown_source")
        if not row.derived_id or ids[row.derived_id] != 1:
            reasons.append("ambiguous_id")
        if positions[row.artifact, row.position] != 1:
            reasons.append("ambiguous_position")
        if semantics is not None:
            if not semantics.items.accepts(len(counts)):
                reasons.append("item_count")
            if not semantics.records_per_item.accepts(counts[row.artifact]):
                reasons.append("record_count")
            if row.position > counts[row.artifact]:
                reasons.append("position_out_of_range")
            if semantics.coordinate_frame and row.coordinate_frame != semantics.coordinate_frame:
                reasons.append("coordinate_frame")
            if semantics.receptor and row.receptor_state not in known.get(semantics.receptor, ()):
                reasons.append("receptor_state")
            if semantics.topology_port:
                if row.topology not in known.get(semantics.topology_port, ()):
                    reasons.append("topology")
                if not row.atom_mapping or not row.frame_mapping:
                    reasons.append("mapping")
                if (row.time is None) != (row.time_unit is None):
                    reasons.append("timing")
        results.append(Association(record=row, blockers=tuple(reasons)))
    return tuple(results)
