"""Artifact contracts used to connect workflow outputs to downstream inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Literal

from .port_semantics import InputSemantics, OutputSemantics


class ArtifactKind(str, Enum):
    """Portable artifact categories understood by the core pipeline layer."""

    FILE = "file"
    DIRECTORY = "directory"
    MOLECULE_COLLECTION = "molecule_collection"
    POSE_COLLECTION = "pose_collection"
    POSE_MANIFEST = "pose_manifest"
    TABULAR_SCORES = "tabular_scores"
    PROTEIN_STRUCTURE = "protein_structure"
    COMPLEX_STRUCTURE = "complex_structure"


class InputCompressionPolicy(str, Enum):
    """How core should treat compression on a declared tool input."""

    TRANSPARENT_GZIP = "transparent_gzip"
    NATIVE = "native"


@dataclass(frozen=True)
class ArtifactRef:
    """Reference to a workflow artifact stored on disk.

    Large data stays on disk; the pipeline engine passes these lightweight
    references between stages and resolves them into concrete config paths.
    """

    id: str
    kind: ArtifactKind | str
    producer_stage_id: str
    path: Path | None = None
    paths: list[Path] = field(default_factory=list)
    producer_job_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def primary_path(self) -> Path:
        """Return the single concrete path for config binding."""
        if self.path is not None:
            return self.path
        if len(self.paths) == 1:
            return self.paths[0]
        if not self.paths:
            raise ValueError(f"Artifact '{self.id}' has no path.")
        raise ValueError(
            f"Artifact '{self.id}' has multiple paths and must be reduced before binding."
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        return {
            "id": self.id,
            "kind": str(self.kind.value if isinstance(self.kind, ArtifactKind) else self.kind),
            "producer_stage_id": self.producer_stage_id,
            "producer_job_id": self.producer_job_id,
            "path": str(self.path) if self.path is not None else None,
            "paths": [str(path) for path in self.paths],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArtifactRef:
        """Deserialize an artifact reference from a dictionary."""
        kind_raw = str(data["kind"])
        try:
            kind: ArtifactKind | str = ArtifactKind(kind_raw)
        except ValueError:
            kind = kind_raw
        return cls(
            id=str(data["id"]),
            kind=kind,
            producer_stage_id=str(data["producer_stage_id"]),
            producer_job_id=data.get("producer_job_id"),
            path=Path(data["path"]) if data.get("path") else None,
            paths=[Path(value) for value in data.get("paths", [])],
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class InputPort:
    """Declarative input accepted by a tool plugin.

    ``config_field`` is the stable top-level pipeline binding target.
    ``runtime_selector`` may identify nested path values for execution-time
    staging without changing that pipeline contract.
    """

    name: str
    kind: ArtifactKind | str
    config_field: str
    required: bool = True
    description: str | None = None
    compression: InputCompressionPolicy | str = InputCompressionPolicy.TRANSPARENT_GZIP
    runtime_selector: str | None = None
    semantics: InputSemantics | None = None


@dataclass(frozen=True)
class OutputPort:
    """Declarative output produced by a tool plugin.

    ``config_field`` identifies the optional Path-typed config field that asks
    the workflow where to write this result. Declaring it enables transparent
    gzip output handling at the pipeline boundary.
    """

    name: str
    kind: ArtifactKind | str
    result_path_key: str
    description: str | None = None
    required: bool = True
    path_collection_column: str | None = None
    config_field: str | None = None
    semantics: OutputSemantics | None = None


@dataclass(frozen=True)
class SplitContract:
    """Central description of a splittable workflow input."""

    input_field: str
    kind: ArtifactKind | str = ArtifactKind.MOLECULE_COLLECTION
    strategy: Literal["sdf", "csv", "tsv", "lines", "auto"] = "auto"
    merge_outputs: dict[
        str, Literal["csv", "tsv", "sdf", "jsonl", "manifest", "auto"]
    ] = field(
        default_factory=dict
    )
    item_path_field: str | None = None
    # Scientific adapters are optional and never participate in legacy scatter.
    # prepare(config, directory, options) yields validated chunk configs.
    # collect(parent, config, children) returns a canonical aggregate Result.
    prepare: Callable[[Any, Path, Any], Iterable[Any]] | None = None
    collect: Callable[[Any, Any, list[Any]], Any] | None = None
    verify: Callable[[Any, Any, Any], None] | None = None
    retains_inputs: bool = False
    legacy_scatter: bool = True


def iter_manifest_paths(path: Path, column: str) -> Iterator[Path]:
    """Stream explicitly declared path-collection entries relative to their manifest.

    Consumers share this resolver; a manifest itself is never substituted for one
    of its molecular structures. No filename conventions are inferred.
    """
    import csv

    if path.suffix.lower() != ".csv":
        raise ValueError(f"Path collection output requires a CSV manifest: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or column not in reader.fieldnames:
            raise ValueError(f"Path collection manifest {path} does not contain column '{column}'.")
        for row in reader:
            value = str(row.get(column, "")).strip()
            if value:
                candidate = Path(value)
                yield candidate if candidate.is_absolute() else (path.parent / candidate).resolve()


def output_checksums(paths: dict[str, Path], collections: dict[str, str]) -> dict[str, str]:
    """Verify file outputs and explicit collection members before publication."""
    from .filesystem import file_sha256

    files = {}
    for name, path in paths.items():
        if name == "result_record" or path.is_dir():
            continue
        files[str(path)] = file_sha256(path)
        if column := collections.get(name):
            for member in iter_manifest_paths(path, column):
                files[str(member)] = file_sha256(member)
    return files
