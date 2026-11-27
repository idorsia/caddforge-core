"""Validated pipeline specification models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator, create_model
from copy import deepcopy
from caddforge.config import BaseConfig
import yaml


CoordinatorCompute = create_model("CoordinatorCompute", __config__=ConfigDict(extra="forbid"),
    **{name: (field.annotation, deepcopy(field)) for name, field in BaseConfig.model_fields.items()
       if name.startswith("slurm_") or name == "sbatch_options"})


class OrchestrationConfig(BaseModel):
    """Independent coordinator compute policy; scientific stages retain theirs."""

    model_config = ConfigDict(extra="forbid")
    backend: Literal["auto", "local", "slurm"] = "auto"
    compute: CoordinatorCompute = Field(default_factory=CoordinatorCompute)


class ScatterSpec(BaseModel):
    """Fan-out settings for a splittable stage."""

    model_config = ConfigDict(extra="forbid")

    by: str
    chunks: int | None = Field(default=None, ge=1)
    chunk_size: int | None = Field(default=None, ge=1)
    strategy: Literal["auto", "sdf", "csv", "tsv", "lines"] = "auto"
    submission: Literal["auto", "individual", "array"] | None = None
    max_concurrent: int | None = Field(default=None, ge=1)
    array_task_limit: int = Field(default=1000, ge=1)

    @model_validator(mode="after")
    def _validate_chunking(self) -> "ScatterSpec":
        if (self.chunks is None) == (self.chunk_size is None):
            raise ValueError("Exactly one of scatter.chunks or scatter.chunk_size is required.")
        if self.submission is not None and self.strategy != "auto":
            raise ValueError("Distributed scatter uses the tool's declared parser; leave strategy as auto")
        return self


class PipelineStageSpec(BaseModel):
    """One stage in a CADDForge pipeline DAG."""

    model_config = ConfigDict(extra="forbid")

    id: str
    tool: str | None = None
    type: str | None = None
    config: str | Path | dict[str, Any] | None = None
    inputs: dict[str, str] = Field(default_factory=dict)
    outputs: dict[str, str | dict[str, Any]] = Field(default_factory=dict)
    scatter: ScatterSpec | None = None
    depends_on: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_stage_kind(self) -> "PipelineStageSpec":
        if bool(self.tool) == bool(self.type):
            raise ValueError(f"Stage '{self.id}' must specify exactly one of tool or type.")
        return self


class PipelineDefaults(BaseModel):
    """Defaults applied to tool stages."""

    model_config = ConfigDict(extra="allow")

    backend: str = "local"
    run_directory: Path | None = None
    registry_path: Path | None = None
    job_name: str | None = None
    export_results: bool = False


class PipelineSpec(BaseModel):
    """Top-level declarative pipeline specification."""

    model_config = ConfigDict(extra="forbid")

    version: int = 1
    name: str = "pipeline"
    orchestration: OrchestrationConfig = Field(default_factory=OrchestrationConfig)
    defaults: PipelineDefaults = Field(default_factory=PipelineDefaults)
    stages: list[PipelineStageSpec]

    @model_validator(mode="after")
    def _validate_pipeline(self) -> "PipelineSpec":
        if self.version != 1:
            raise ValueError("Only pipeline spec version 1 is supported.")
        seen: set[str] = set()
        for stage in self.stages:
            if stage.id in seen:
                raise ValueError(f"Duplicate pipeline stage id: {stage.id}")
            seen.add(stage.id)
        for stage in self.stages:
            missing = [dep for dep in stage.depends_on if dep not in seen]
            if missing:
                raise ValueError(f"Stage '{stage.id}' depends on unknown stage(s): {missing}")
            for ref in stage.inputs.values():
                ref_stage = _artifact_ref_stage(ref)
                if ref_stage and ref_stage not in seen:
                    raise ValueError(f"Stage '{stage.id}' references unknown stage '{ref_stage}'.")
        return self


def _artifact_ref_stage(value: str) -> str | None:
    if "." not in value:
        return None
    stage_id, artifact_name = value.split(".", 1)
    if not stage_id or not artifact_name:
        return None
    return stage_id


def load_pipeline_spec(path: str | Path) -> PipelineSpec:
    """Load a pipeline spec from YAML or JSON."""
    spec_path = Path(path)
    if spec_path.suffix.lower() == ".json":
        import json

        data = json.loads(spec_path.read_text(encoding="utf-8"))
    else:
        data = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    return PipelineSpec.model_validate(data)
