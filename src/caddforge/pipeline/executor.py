"""Pipeline executor for chaining CADDForge workflows through artifacts."""

from __future__ import annotations

import csv
import json
import shutil
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, get_args, get_origin
from uuid import uuid4

import yaml

from caddforge.config import BaseConfig
from caddforge.config.base import generate_default_job_name
from caddforge.core.artifacts import (
    ArtifactKind,
    ArtifactRef,
    InputPort,
    OutputPort,
    SplitContract,
)
from caddforge.core.compression import (
    finalize_output,
    is_gzip_path,
    logical_suffix,
    smart_open,
    strip_gz,
)
from caddforge.core.execution import (
    BackendOptions,
    default_run_directory,
    load_result_for_job,
    normalize_registry_path,
    submit_workflow,
)
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import get_job, record_job, update_status
from caddforge.core.result import Result
from caddforge.core.status_refresh import refresh_job_status
from caddforge.plugins import get_tool

from .filters import run_builtin_stage
from .spec import PipelineSpec, PipelineStageSpec, load_pipeline_spec

from caddforge.core.partitioning import (
    _chunk_size_for_count, _concatenate_text, _merge_csv, _merge_delimited, _merge_paths, _resolve_split_strategy, _split_collection_entries, _split_csv, _split_lines, _split_sdf, _split_tsv, split_path
)

EmitFn = Callable[[str], None]
_SUPPORTED_GZIP_BOUNDARY_SUFFIXES = frozenset({".csv", ".tsv", ".sdf"})


@dataclass
class PipelineExecutionResult:
    """Summary returned after a pipeline run."""

    pipeline_job: Job
    stage_jobs: dict[str, list[Job]] = field(default_factory=dict)
    artifacts: dict[str, ArtifactRef] = field(default_factory=dict)


@dataclass(frozen=True)
class _GzipOutputBoundary:
    """Exact mapping between one configured output and its result path."""

    config_field: str
    result_path_key: str
    requested_path: Path
    staging_path: Path
    required: bool


@dataclass
class _GzipBoundaryState:
    """Temporary paths and exact mappings for one workflow invocation."""

    input_remaps: dict[Path, Path] = field(default_factory=dict)
    outputs: list[_GzipOutputBoundary] = field(default_factory=list)
    staged_output_paths: set[Path] = field(default_factory=set)
    retain_source: bool = False


class PipelineExecutor:
    """Execute a validated pipeline specification."""

    def __init__(
        self,
        spec: PipelineSpec,
        *,
        spec_path: Path | None = None,
        emit: EmitFn | None = None,
        poll_interval_seconds: int = 10,
        wait_timeout_seconds: int | None = None,
        backend_options: BackendOptions | None = None,
        pipeline_job: Job | None = None,
    ) -> None:
        self.spec = spec
        self.spec_path = spec_path
        self.base_dir = Path(spec_path).resolve().parent if spec_path is not None else Path.cwd()
        self.emit = emit
        self.poll_interval_seconds = max(1, poll_interval_seconds)
        self.wait_timeout_seconds = wait_timeout_seconds
        self.backend_options = backend_options or BackendOptions()
        self.pipeline_job = pipeline_job or self._prepare_pipeline_job()
        self.artifacts: dict[str, ArtifactRef] = {}
        self.stage_jobs: dict[str, list[Job]] = {}

    def run(self) -> PipelineExecutionResult:
        """Run the pipeline to completion."""
        self._mark_pipeline(JobStatus.RUNNING, started_at=datetime.now().astimezone())
        try:
            for stage in self._ordered_stages():
                self._emit(f"Running pipeline stage: {stage.id}")
                if stage.type:
                    self._run_builtin(stage)
                else:
                    self._run_tool(stage)
                self._save_manifest()
            self._mark_pipeline(JobStatus.COMPLETED, finished_at=datetime.now().astimezone())
        except Exception:
            self._mark_pipeline(JobStatus.FAILED, finished_at=datetime.now().astimezone())
            self._save_manifest()
            raise
        self._save_manifest()
        return PipelineExecutionResult(
            pipeline_job=self.pipeline_job,
            stage_jobs=self.stage_jobs,
            artifacts=dict(self.artifacts),
        )

    def _prepare_pipeline_job(self) -> Job:
        job_id = uuid4().hex
        runs_root = self.spec.defaults.run_directory or Path("runs")
        run_dir = default_run_directory(runs_root, job_id).expanduser().resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        job_name = self._pipeline_job_name()
        job = Job(
            id=job_id,
            tool_name="pipeline",
            backend=self.spec.defaults.backend,
            run_directory=run_dir,
            metadata={
                "pipeline_name": self.spec.name,
                "section": "pipeline",
                **({"job_name": job_name} if job_name else {}),
            },
        )
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.spec.defaults.registry_path)
        self._write_pipeline_spec(run_dir)
        return job

    def _write_pipeline_spec(self, run_dir: Path) -> None:
        spec_path = run_dir / "pipeline.json"
        spec_path.write_text(
            json.dumps(self.spec.model_dump(), indent=2, default=str),
            encoding="utf-8",
        )

    def _ordered_stages(self) -> list[PipelineStageSpec]:
        stages_by_id = {stage.id: stage for stage in self.spec.stages}
        explicit_deps = {
            stage.id: set(stage.depends_on) | set(_referenced_stage_ids(stage.inputs.values()))
            for stage in self.spec.stages
        }
        ordered: list[PipelineStageSpec] = []
        remaining = set(stages_by_id)
        while remaining:
            ordered_ids = {stage_item.id for stage_item in ordered}
            ready = [
                stage_item.id
                for stage_item in self.spec.stages
                if stage_item.id in remaining and explicit_deps[stage_item.id] <= ordered_ids
            ]
            if not ready:
                raise ValueError(
                    f"Pipeline contains cyclic or unsatisfied dependencies: {sorted(remaining)}"
                )
            for stage_id in ready:
                ordered.append(stages_by_id[stage_id])
                remaining.remove(stage_id)
        return ordered

    def _run_builtin(self, stage: PipelineStageSpec) -> None:
        assert stage.type is not None
        stage_dir = Path(self.pipeline_job.run_directory) / "stages" / stage.id
        config = self._load_stage_config_mapping(stage)
        input_artifacts = self._resolve_input_artifacts(stage.inputs)
        outputs = run_builtin_stage(
            stage_id=stage.id,
            stage_type=stage.type,
            config=config,
            inputs=input_artifacts,
            output_dir=stage_dir / "results",
            base_dir=self.base_dir,
        )
        for alias, artifact in outputs.items():
            self.artifacts[f"{stage.id}.{alias}"] = artifact
        job = Job(
            id=f"{self.pipeline_job.id}-{stage.id}",
            tool_name=stage.type,
            backend="pipeline",
            status=JobStatus.COMPLETED,
            run_directory=stage_dir,
            metadata={"pipeline_id": self.pipeline_job.id, "stage_id": stage.id,
                      "parent_job_id": self.pipeline_job.id},
        )
        job.save_metadata(stage_dir / "metadata.json")
        record_job(job, registry_path=self.spec.defaults.registry_path)
        self.stage_jobs[stage.id] = [job]

    def _run_tool(self, stage: PipelineStageSpec) -> None:
        assert stage.tool is not None
        section, name = _parse_tool_ref(stage.tool)
        tool_spec = get_tool(section, name)
        raw_config = self._load_stage_config_mapping(stage)
        raw_config = self._apply_defaults(raw_config)
        raw_config = self._bind_tool_inputs(
            raw_config, stage, tool_spec.plugin, tool_spec.config_cls
        )

        if stage.scatter is not None and stage.scatter.submission is not None:
            if raw_config.get("distribution", {}).get("enabled"):
                raise ValueError("Specify stage scatter or tool distribution, not both")
            scatter = stage.scatter
            raw_config["distribution"] = dict(enabled=True, by=scatter.by, chunks=scatter.chunks,
                chunk_size=scatter.chunk_size, submission=scatter.submission,
                max_concurrent=scatter.max_concurrent, array_task_limit=scatter.array_task_limit)
        if stage.scatter is not None and stage.scatter.submission is None:
            jobs, artifacts = self._run_scattered_tool(stage, raw_config, tool_spec)
        else:
            stage_dir = Path(self.pipeline_job.run_directory) / "stages" / stage.id
            scratch_root = stage_dir / "_gz_inputs"
            input_cache: dict[Path, Path] = {}
            boundary_state = _GzipBoundaryState()
            try:
                prepared_config, boundary_state = self._prepare_gz_boundaries(
                    raw_config,
                    tool_spec.config_cls,
                    stage,
                    tool_spec.plugin,
                    scratch_root=scratch_root,
                    input_cache=input_cache,
                )
                cfg = self._validate_tool_config(tool_spec.config_cls, prepared_config)
                cfg.run_directory = stage_dir
                normalize_registry_path(cfg)
                workflow = self._instantiate_workflow(tool_spec.workflow_cls, cfg)
                job = submit_workflow(
                    workflow,
                    cfg,
                    input_ports=tuple(getattr(tool_spec.plugin, "input_ports", ()) or ()),
                    backend_name=cfg.backend,
                    runs_root=stage_dir,
                    registry_path=cfg.registry_path,
                    submission_cwd=self.base_dir,
                    backend_options=self.backend_options,
                    prepared_job_callback=lambda prepared: self._annotate_stage_job(
                        prepared, stage.id
                    ),
                    emit=self.emit,
                )
                self._wait_for_job(job)
                result = self._load_completed_result(job)
                self._finalize_gz_result(job, result, boundary_state)
                artifacts = self._artifacts_from_result(stage, result, tool_spec.plugin)
                jobs = [job]
            finally:
                self._cleanup_gz_boundaries([boundary_state], scratch_root)

        self.stage_jobs[stage.id] = jobs
        for alias, artifact in artifacts.items():
            self.artifacts[f"{stage.id}.{alias}"] = artifact

    def _run_scattered_tool(
        self,
        stage: PipelineStageSpec,
        raw_config: dict[str, Any],
        tool_spec,
    ) -> tuple[list[Job], dict[str, ArtifactRef]]:
        assert stage.scatter is not None
        scatter_field = stage.scatter.by
        split_contract = _split_contract_for_field(tool_spec.plugin, scatter_field)
        if scatter_field not in raw_config:
            raise ValueError(
                f"Scatter field '{scatter_field}' is missing from stage '{stage.id}' config."
            )
        shard_values, scatter_manifest = self._plan_scatter(stage, raw_config, tool_spec, split_contract)
        scatter_metadata = {
            "scatter_field": scatter_field,
            **({"scatter_manifest": str(scatter_manifest)} if scatter_manifest is not None else {}),
        }
        paired_values = _paired_scatter_values(
            raw_config,
            scatter_field=scatter_field,
            config_cls=tool_spec.config_cls,
            shard_count=len(shard_values),
        )
        self._validate_scattered_gz_outputs(
            raw_config,
            plugin=tool_spec.plugin,
            shard_count=len(shard_values),
        )
        scratch_root = (
            Path(self.pipeline_job.run_directory) / "stages" / stage.id / "_gz_inputs"
        )
        input_cache: dict[Path, Path] = {}
        jobs: list[Job] = []
        job_boundaries: list[tuple[Job, _GzipBoundaryState]] = []
        shard_artifacts: list[dict[str, ArtifactRef]] = []
        boundary_states: list[_GzipBoundaryState] = []
        try:
            for index, shard_value in enumerate(shard_values):
                shard_config = dict(raw_config)
                shard_config[scatter_field] = shard_value
                for field_name, values in paired_values.items():
                    shard_config[field_name] = values[index]
                shard_config, boundary_state = self._prepare_gz_boundaries(
                    shard_config,
                    tool_spec.config_cls,
                    stage,
                    tool_spec.plugin,
                    scratch_root=scratch_root,
                    input_cache=input_cache,
                )
                boundary_states.append(boundary_state)
                cfg = self._validate_tool_config(tool_spec.config_cls, shard_config)
                shard_run_dir = (
                    Path(self.pipeline_job.run_directory)
                    / "stages"
                    / stage.id
                    / f"shard_{index:05d}"
                )
                cfg.run_directory = shard_run_dir
                normalize_registry_path(cfg)
                workflow = self._instantiate_workflow(tool_spec.workflow_cls, cfg)
                job = self._submit_scatter_shard(stage, index,
                    workflow,
                    cfg,
                    input_ports=tuple(getattr(tool_spec.plugin, "input_ports", ()) or ()),
                    backend_name=cfg.backend,
                    runs_root=shard_run_dir,
                    registry_path=cfg.registry_path,
                    submission_cwd=self.base_dir,
                    backend_options=self.backend_options,
                    prepared_job_callback=lambda prepared, i=index: self._annotate_stage_job(
                        prepared, stage.id, shard_index=i
                    ),
                    emit=self.emit,
                )
                jobs.append(job)
                job_boundaries.append((job, boundary_state))
            self.stage_jobs[stage.id] = list(jobs)
            self._save_manifest()

            for job, boundary_state in job_boundaries:
                self._wait_for_job(job)
                result = self._load_completed_result(job)
                self._finalize_gz_result(job, result, boundary_state)
                shard_artifacts.append(
                    self._artifacts_from_result(stage, result, tool_spec.plugin)
                )
            return jobs, self._reduce_shard_artifacts(
                stage,
                shard_artifacts,
                scatter_metadata=scatter_metadata,
                split_contract=split_contract,
            )
        finally:
            self._cleanup_gz_boundaries(boundary_states, scratch_root)

    def _plan_scatter(
        self,
        stage: PipelineStageSpec,
        raw_config: dict[str, Any],
        tool_spec,
        split_contract: SplitContract | None,
    ) -> tuple[list[Any], Path | None]:
        """Split and publish provenance once before the first shard starts."""
        assert stage.scatter is not None
        scatter_field = stage.scatter.by
        shard_dir = Path(self.pipeline_job.run_directory) / "stages" / stage.id / "shards"
        shard_values = self._scatter_values(
            raw_config[scatter_field],
            target_dir=shard_dir,
            config_cls=tool_spec.config_cls,
            config_field=scatter_field,
            chunks=stage.scatter.chunks,
            chunk_size=stage.scatter.chunk_size,
            strategy=stage.scatter.strategy,
            split_contract=split_contract,
        )
        scatter_manifest = self._write_scatter_manifest(
            stage=stage,
            plugin=tool_spec.plugin,
            scatter_field=scatter_field,
            shard_values=shard_values,
        )
        return shard_values, scatter_manifest

    def _submit_scatter_shard(self, stage, index, workflow, cfg, **kwargs):
        """Submission seam shared with durable scatter recovery."""
        return submit_workflow(workflow, cfg, **kwargs)

    def _scatter_values(
        self,
        value: Any,
        *,
        target_dir: Path,
        config_cls: type[BaseConfig],
        config_field: str,
        chunks: int | None,
        chunk_size: int | None,
        strategy: str,
        split_contract: SplitContract | None = None,
    ) -> list[Any]:
        if split_contract is not None and split_contract.item_path_field is not None:
            return _split_collection_entries(
                value,
                target_dir,
                item_path_field=split_contract.item_path_field,
                chunks=chunks,
                chunk_size=chunk_size,
                strategy=(
                    split_contract.strategy if strategy == "auto" else strategy
                ),
                resolve_path=self._resolve_path,
            )
        if isinstance(value, (list, tuple)):
            paths = [self._resolve_path(item) for item in value]
            field = config_cls.model_fields.get(config_field)
            if field is not None and _is_path_list_annotation(field.annotation):
                size = chunk_size or _chunk_size_for_count(len(paths), int(chunks or 1))
                return [paths[start : start + size] for start in range(0, len(paths), size)]
            return paths

        source_path = self._resolve_path(value)
        return split_path(
            source_path,
            target_dir,
            chunks=chunks,
            chunk_size=chunk_size,
            strategy=(
                split_contract.strategy if split_contract and strategy == "auto" else strategy
            ),
        )

    def _load_stage_config_mapping(self, stage: PipelineStageSpec) -> dict[str, Any]:
        if stage.config is None:
            return {}
        if isinstance(stage.config, dict):
            return dict(stage.config)
        path = self._resolve_path(stage.config)
        if path.suffix.lower() == ".json":
            return json.loads(path.read_text(encoding="utf-8"))
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def _apply_defaults(self, raw_config: dict[str, Any]) -> dict[str, Any]:
        config = dict(raw_config)
        defaults = self.spec.defaults.model_dump(exclude_none=True)
        defaults.pop("job_name", None)
        for key, value in defaults.items():
            config.setdefault(key, value)
        return config

    def _pipeline_job_name(self) -> str | None:
        configured = self.spec.defaults.job_name
        if configured is not None and str(configured).strip():
            self.spec.defaults.job_name = str(configured).strip()
            return self.spec.defaults.job_name
        generated = generate_default_job_name()
        self.spec.defaults.job_name = generated if generated else None
        return self.spec.defaults.job_name

    def _bind_tool_inputs(
        self,
        raw_config: dict[str, Any],
        stage: PipelineStageSpec,
        plugin,
        config_cls: type[BaseConfig],
    ) -> dict[str, Any]:
        config = dict(raw_config)
        ports_by_name = {
            port.name: port
            for port in getattr(plugin, "input_ports", []) or []
            if isinstance(port, InputPort)
        }
        for input_name, ref_value in stage.inputs.items():
            if input_name in ports_by_name:
                config_field = ports_by_name[input_name].config_field
            else:
                config_field = input_name
            if "." in ref_value:
                artifact = self._resolve_artifact(ref_value)
                if (
                    stage.scatter is not None
                    and config_field == stage.scatter.by
                    and (artifact.paths or artifact.metadata.get("path_collection"))
                    and not _is_merged_single_file_artifact(artifact)
                ):
                    config[config_field] = list(artifact.paths)
                elif (
                    stage.scatter is not None
                    and config_field != stage.scatter.by
                    and artifact.paths
                    and _is_path_field(config_cls, config_field)
                    and not _is_merged_single_file_artifact(artifact)
                ):
                    config[config_field] = list(artifact.paths)
                else:
                    config[config_field] = _artifact_value_for_config(
                        artifact, config_cls=config_cls, config_field=config_field
                    )
            else:
                config[config_field] = ref_value
        return config

    def _prepare_gz_boundaries(
        self,
        config: dict[str, Any],
        config_cls: type[BaseConfig],
        stage: PipelineStageSpec,
        plugin,
        *,
        scratch_root: Path,
        input_cache: dict[Path, Path],
    ) -> tuple[dict[str, Any], _GzipBoundaryState]:
        """Prepare gzip outputs; inputs are now materialized at tool runtime."""
        del scratch_root, input_cache
        prepared = dict(config)
        state = _GzipBoundaryState()
        input_fields = {
            port.config_field
            for port in getattr(plugin, "input_ports", ()) or ()
            if isinstance(port, InputPort)
        }
        output_ports: dict[str, OutputPort] = {}
        for port in getattr(plugin, "output_ports", ()) or ():
            if not isinstance(port, OutputPort) or port.config_field is None:
                continue
            if port.config_field in output_ports:
                raise ValueError(
                    f"Tool '{stage.tool}' declares multiple output ports for gzip config "
                    f"field '{port.config_field}'."
                )
            output_ports[port.config_field] = port

        declared_fields = input_fields | set(output_ports)
        for field_name, value in config.items():
            if field_name in declared_fields:
                continue
            if not (
                _is_path_field(config_cls, field_name)
                or _is_path_list_field(config_cls, field_name)
            ):
                continue
            if _contains_supported_gzip_path(value):
                raise ValueError(
                    f"Stage '{stage.id}' config field '{field_name}' uses a supported gzip "
                    "path but the tool plugin does not declare it as an InputPort or as "
                    "OutputPort(config_field=...)."
                )

        requested_outputs: set[Path] = set()
        for field_name, port in output_ports.items():
            if field_name not in config:
                continue
            value = config[field_name]
            if not isinstance(value, (str, Path)) or not is_gzip_path(value):
                continue
            if not _is_path_field(config_cls, field_name):
                raise TypeError(
                    f"Stage '{stage.id}' gzip output field '{field_name}' must be Path-typed."
                )
            requested = self._resolve_path(value).expanduser().resolve()
            if requested in requested_outputs:
                raise ValueError(
                    f"Stage '{stage.id}' declares the same gzip output more than once: {requested}"
                )
            requested_outputs.add(requested)
            requested.parent.mkdir(parents=True, exist_ok=True)
            if field_name in input_fields:
                raise ValueError(
                    f"Stage '{stage.id}' cannot use gzip config field '{field_name}' as both "
                    "an input and output. Declare separate input and output paths."
                )
            else:
                logical = strip_gz(requested)
                staging = requested.parent / (
                    f".{logical.stem}.{uuid4().hex}.caddforge{logical.suffix}"
                )
                prepared[field_name] = staging
                state.staged_output_paths.add(staging)
            state.outputs.append(
                _GzipOutputBoundary(
                    config_field=field_name,
                    result_path_key=port.result_path_key,
                    requested_path=requested,
                    staging_path=staging,
                    required=port.required,
                )
            )
        return prepared, state

    def _finalize_gz_result(
        self,
        job: Job,
        result: Result,
        state: _GzipBoundaryState,
    ) -> None:
        """Finalize exact declared outputs and persist stable result paths."""
        output_keys = {boundary.result_path_key for boundary in state.outputs}
        for boundary in state.outputs:
            produced = result.paths.get(boundary.result_path_key)
            if produced is None:
                if boundary.required:
                    raise ValueError(
                        f"Gzip output field '{boundary.config_field}' maps to missing result "
                        f"path key '{boundary.result_path_key}'."
                    )
                continue
            produced_path = Path(produced)
            if not produced_path.is_file():
                if boundary.required:
                    raise FileNotFoundError(
                        f"Gzip output '{boundary.result_path_key}' was not produced: "
                        f"{produced_path}"
                    )
                continue
            result.paths[boundary.result_path_key] = finalize_output(
                produced_path, boundary.requested_path, retain_source=state.retain_source
            )

        for key, raw_path in list(result.paths.items()):
            if key in output_keys:
                continue
            path = Path(raw_path)
            try:
                resolved = path.resolve()
            except OSError:
                continue
            original = state.input_remaps.get(resolved)
            if original is not None:
                result.paths[key] = original
        self._persist_completed_result(job, result)

    @staticmethod
    def _persist_completed_result(job: Job, result: Result) -> None:
        """Overwrite the canonical stored result after boundary finalization."""
        results_dir = Path(job.run_directory) / "results"
        for filename in ("result_record.json", "results.json"):
            result_path = results_dir / filename
            if result_path.exists():
                result.save(result_path)
                return
        result.save(results_dir / "results.json")

    @staticmethod
    def _cleanup_gz_boundaries(
        states: Iterable[_GzipBoundaryState], scratch_root: Path
    ) -> None:
        """Remove materialized inputs and abandoned output staging files."""
        for state in states:
            for path in state.staged_output_paths:
                try:
                    path.unlink()
                except OSError:
                    pass
        try:
            shutil.rmtree(scratch_root)
        except OSError:
            pass

    def _validate_scattered_gz_outputs(
        self, config: dict[str, Any], *, plugin, shard_count: int
    ) -> None:
        """Reject one gzip destination shared by multiple concurrent shards."""
        if shard_count <= 1:
            return
        for port in getattr(plugin, "output_ports", ()) or ():
            if not isinstance(port, OutputPort) or port.config_field is None:
                continue
            value = config.get(port.config_field)
            if isinstance(value, (str, Path)) and is_gzip_path(value):
                raise ValueError(
                    f"Scattered gzip output field '{port.config_field}' must provide one "
                    "unique path per shard; a shared output would be written concurrently."
                )
            if isinstance(value, (list, tuple)) and any(
                isinstance(item, (str, Path)) and is_gzip_path(item) for item in value
            ):
                if len(value) != shard_count:
                    raise ValueError(
                        f"Scattered gzip output field '{port.config_field}' must contain "
                        f"exactly {shard_count} paths."
                    )
                normalized = [str(self._resolve_path(item).expanduser().resolve()) for item in value]
                if len(set(normalized)) != len(normalized):
                    raise ValueError(
                        f"Scattered gzip output field '{port.config_field}' contains "
                        "duplicate paths."
                    )

    def _resolve_input_artifacts(self, inputs: dict[str, str]) -> dict[str, ArtifactRef]:
        return {name: self._resolve_artifact(ref) for name, ref in inputs.items()}

    def _resolve_artifact(self, ref: str) -> ArtifactRef:
        try:
            return self.artifacts[ref]
        except KeyError as exc:
            raise ValueError(f"Unknown artifact reference: {ref}") from exc

    def _validate_tool_config(
        self, config_cls: type[BaseConfig], raw_config: dict[str, Any]
    ) -> BaseConfig:
        cfg = config_cls.model_validate(raw_config)
        cfg.backend = cfg.backend or self.spec.defaults.backend
        if cfg.registry_path is None:
            cfg.registry_path = self.spec.defaults.registry_path
        return cfg

    def _instantiate_workflow(self, workflow_cls, cfg: BaseConfig):
        workflow = workflow_cls(cfg)
        if hasattr(workflow, "backend_name"):
            workflow.backend_name = cfg.backend
        return workflow

    def _annotate_stage_job(
        self, job: Job, stage_id: str, *, shard_index: int | None = None
    ) -> None:
        if not isinstance(job.metadata, dict):
            job.metadata = {}
        job.metadata["pipeline_id"] = self.pipeline_job.id
        job.metadata["stage_id"] = stage_id
        if type(self) is PipelineExecutor and job.metadata.get("distribution_requested"):
            job.metadata["parent_job_id"] = self.pipeline_job.id
            self.pipeline_job.metadata.setdefault("child_job_ids", []).append(job.id)
            self.pipeline_job.metadata.setdefault("child_run_directories", {})[job.id] = str(job.run_directory)
            self.pipeline_job.save_metadata(Path(self.pipeline_job.run_directory) / "metadata.json")
            record_job(self.pipeline_job, registry_path=self.spec.defaults.registry_path)
        if shard_index is not None:
            job.metadata["shard_index"] = shard_index

    def _wait_for_job(self, job: Job) -> None:
        if job.backend == "local":
            return
        deadline = None
        if self.wait_timeout_seconds is not None:
            deadline = time.monotonic() + self.wait_timeout_seconds
        last_status: JobStatus | None = None
        while True:
            current = get_job(job.id, registry_path=self.spec.defaults.registry_path) or job
            try:
                current = refresh_job_status(
                    current, registry_path=self.spec.defaults.registry_path
                )
            except Exception:
                pass
            if current.status != last_status:
                self._emit(f"Stage job {job.id} status: {current.status.value}")
                last_status = current.status
            if current.status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
                if current.status != JobStatus.COMPLETED:
                    raise RuntimeError(
                        f"Stage job {job.id} finished with status {current.status.value}."
                    )
                return
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for stage job {job.id}.")
            time.sleep(self.poll_interval_seconds)

    def _load_completed_result(self, job: Job) -> Result:
        current = get_job(job.id, registry_path=self.spec.defaults.registry_path) or job
        result = load_result_for_job(current)
        if result is None:
            raise FileNotFoundError(f"Stage job {job.id} did not produce a result record.")
        if result.status != JobStatus.COMPLETED:
            raise RuntimeError(f"Stage job {job.id} result status is {result.status.value}.")
        return result

    def _artifacts_from_result(
        self,
        stage: PipelineStageSpec,
        result: Result,
        plugin,
    ) -> dict[str, ArtifactRef]:
        output_map = dict(stage.outputs)
        if not output_map:
            ports = [
                port
                for port in getattr(plugin, "output_ports", []) or []
                if isinstance(port, OutputPort)
            ]
            output_map = {
                port.name: {
                    "path": port.result_path_key,
                    "kind": port.kind,
                    "required": port.required,
                    "path_collection_column": port.path_collection_column,
                }
                for port in ports
            }
        if not output_map:
            output_map = {key: key for key in result.paths}

        artifacts: dict[str, ArtifactRef] = {}
        for alias, spec in output_map.items():
            if isinstance(spec, dict):
                result_key = str(spec.get("path") or spec.get("result_path_key") or alias)
                kind = spec.get("kind")
                required = bool(spec.get("required", True))
                path_collection_column = spec.get("path_collection_column")
            else:
                result_key = str(spec)
                kind = None
                required = True
                path_collection_column = None
            if result_key not in result.paths:
                if not required:
                    continue
                reasons = result.extra.get("unavailable_outputs", {})
                reason = reasons.get(result_key) if isinstance(reasons, dict) else None
                raise ValueError(
                    f"Stage '{stage.id}' output '{alias}' maps to missing result path key "
                    f"'{result_key}'." + (f" {reason}" if isinstance(reason, str) else "")
                )
            path = result.paths[result_key]
            paths: list[Path] = []
            metadata: dict[str, Any] = {"result_path_key": result_key}
            if path_collection_column:
                paths = _paths_from_csv_column(path, str(path_collection_column))
                metadata.update(
                    {
                        "path_collection": True,
                        "manifest": str(path),
                        "path_column": str(path_collection_column),
                    }
                )
            artifacts[alias] = ArtifactRef(
                id=f"{stage.id}.{alias}",
                kind=kind or _infer_artifact_kind(path),
                producer_stage_id=stage.id,
                producer_job_id=result.job_id,
                path=path,
                paths=paths,
                metadata=metadata,
            )
        return artifacts

    def _reduce_shard_artifacts(
        self,
        stage: PipelineStageSpec,
        shard_artifacts: list[dict[str, ArtifactRef]],
        *,
        scatter_metadata: dict[str, Any] | None = None,
        split_contract: SplitContract | None = None,
    ) -> dict[str, ArtifactRef]:
        if not shard_artifacts:
            return {}
        inherited_metadata = scatter_metadata or {}
        aliases = sorted(set().union(*(set(artifacts) for artifacts in shard_artifacts)))
        reduced: dict[str, ArtifactRef] = {}
        reduce_dir = Path(self.pipeline_job.run_directory) / "stages" / stage.id / "reduced"
        reduce_dir.mkdir(parents=True, exist_ok=True)
        for alias in aliases:
            artifacts = [item[alias] for item in shard_artifacts if alias in item]
            paths = [artifact.primary_path() for artifact in artifacts]
            result_path_key = str(artifacts[0].metadata.get("result_path_key", alias))
            reducer = _output_reducer(split_contract, result_path_key, paths)
            if reducer in {"csv", "tsv", "sdf", "jsonl"}:
                suffix = {"csv": ".csv", "tsv": ".tsv", "sdf": ".sdf", "jsonl": ".jsonl"}[
                    reducer
                ]
                merged_path = reduce_dir / f"{alias}{suffix}"
                _merge_paths(paths, merged_path, reducer)
                reduced[alias] = ArtifactRef(
                    id=f"{stage.id}.{alias}",
                    kind=(
                        ArtifactKind.TABULAR_SCORES
                        if reducer == "csv" and split_contract is None
                        else artifacts[0].kind
                    ),
                    producer_stage_id=stage.id,
                    path=merged_path,
                    paths=paths,
                    metadata={"shards": len(paths), "reducer": reducer, **inherited_metadata},
                )
            else:
                manifest_path = reduce_dir / f"{alias}_manifest.json"
                manifest_path.write_text(
                    json.dumps({"paths": [str(path) for path in paths]}, indent=2),
                    encoding="utf-8",
                )
                reduced[alias] = ArtifactRef(
                    id=f"{stage.id}.{alias}",
                    kind=artifacts[0].kind,
                    producer_stage_id=stage.id,
                    path=manifest_path,
                    paths=paths,
                    metadata={"shards": len(paths), "reducer": "manifest", **inherited_metadata},
                )
        return reduced

    def _write_scatter_manifest(
        self,
        *,
        stage: PipelineStageSpec,
        plugin,
        scatter_field: str,
        shard_values: list[Any],
    ) -> Path | None:
        source_artifact = self._scatter_source_artifact(stage, plugin, scatter_field)
        if source_artifact is None:
            return None
        source_rows = _artifact_rows_for_provenance(source_artifact)
        source_index = _index_rows_by_path(source_rows)
        rows: list[dict[str, Any]] = []
        for shard_index, shard_value in enumerate(shard_values):
            scatter_paths = _paths_from_scatter_value(shard_value)
            if not scatter_paths:
                rows.append(
                    {
                        "shard_index": shard_index,
                        "scatter_field": scatter_field,
                        "scatter_value": str(shard_value),
                    }
                )
                continue
            for path in scatter_paths:
                metadata = source_index.get(_path_key(path), {})
                rows.append(
                    {
                        **metadata,
                        "shard_index": shard_index,
                        "scatter_field": scatter_field,
                        "scatter_value": str(path),
                    }
                )
        if not rows:
            return None
        manifest_path = (
            Path(self.pipeline_job.run_directory) / "stages" / stage.id / "scatter_manifest.csv"
        )
        _write_csv_rows(
            manifest_path,
            rows,
            fieldnames=_fieldnames(
                rows,
                preferred=[
                    "shard_index",
                    "scatter_field",
                    "scatter_value",
                    "ligand",
                    "pose_id",
                    "pose_rank",
                    "pose_file",
                    "output_file",
                    "input_file",
                ],
            ),
        )
        return manifest_path

    def _scatter_source_artifact(
        self,
        stage: PipelineStageSpec,
        plugin,
        scatter_field: str,
    ) -> ArtifactRef | None:
        ports_by_name = {
            port.name: port
            for port in getattr(plugin, "input_ports", []) or []
            if isinstance(port, InputPort)
        }
        for input_name, ref_value in stage.inputs.items():
            config_field = (
                ports_by_name[input_name].config_field
                if input_name in ports_by_name
                else input_name
            )
            if config_field != scatter_field or "." not in ref_value:
                continue
            artifact = self._resolve_artifact(ref_value)
            if artifact.paths or artifact.metadata.get("path_collection"):
                return artifact
        return None

    def _resolve_path(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return (self.base_dir / path).resolve()

    def _mark_pipeline(
        self,
        status: JobStatus,
        *,
        started_at: datetime | None = None,
        finished_at: datetime | None = None,
    ) -> None:
        self.pipeline_job.status = status
        if started_at is not None:
            self.pipeline_job.started_at = started_at
        if finished_at is not None:
            self.pipeline_job.finished_at = finished_at
        self.pipeline_job.save_metadata(Path(self.pipeline_job.run_directory) / "metadata.json")
        update_status(
            self.pipeline_job.id,
            status,
            started_at=started_at,
            finished_at=finished_at,
            registry_path=self.spec.defaults.registry_path,
        )
        record_job(self.pipeline_job, registry_path=self.spec.defaults.registry_path)

    def _save_manifest(self) -> None:
        run_dir = Path(self.pipeline_job.run_directory)
        payload = {
            "pipeline_job": self.pipeline_job.to_metadata_dict(),
            "stages": {
                stage_id: [job.to_metadata_dict() for job in jobs]
                for stage_id, jobs in self.stage_jobs.items()
            },
            "artifacts": {key: artifact.to_dict() for key, artifact in self.artifacts.items()},
        }
        (run_dir / "artifact_manifest.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def _emit(self, message: str) -> None:
        if self.emit is not None:
            self.emit(message)


def run_pipeline(
    path: str | Path,
    *,
    emit: EmitFn | None = None,
    poll_interval_seconds: int = 10,
    wait_timeout_seconds: int | None = None,
    backend_options: BackendOptions | None = None,
) -> PipelineExecutionResult:
    """Load and run a pipeline spec from disk."""
    spec_path = Path(path)
    spec = load_pipeline_spec(spec_path)
    from .workflow import PipelineRunConfig, PipelineWorkflow
    cfg = PipelineRunConfig(pipeline=spec, registry_path=spec.defaults.registry_path,
                            backend_options=backend_options)
    workflow = PipelineWorkflow(cfg)
    workflow.normalize_submission(submission_cwd=spec_path.resolve().parent)
    if cfg.backend == "slurm":
        import time
        from caddforge.core.status_refresh import refresh_job_status
        from caddforge.core.job_registry import get_job_tree
        job = workflow.submit(runs_root=spec.defaults.run_directory or Path("runs"),
                              submission_cwd=spec_path.resolve().parent)
        if emit:
            emit(f"Pipeline submitted to Slurm: {job.id}")
        while job.status not in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
            refresh_job_status(job, registry_path=cfg.registry_path)
            time.sleep(max(1, poll_interval_seconds))
        if job.status != JobStatus.COMPLETED:
            raise RuntimeError(f"Pipeline finished with {job.status.value}")
        manifest = json.loads((Path(job.run_directory) / "artifact_manifest.json").read_text())
        return PipelineExecutionResult(job,
            {key: [Job.from_metadata_dict(value) for value in values] for key, values in manifest["stages"].items()},
            {key: ArtifactRef.from_dict(value) for key, value in manifest["artifacts"].items()})
    return PipelineExecutor(
        spec,
        spec_path=spec_path,
        emit=emit,
        poll_interval_seconds=poll_interval_seconds,
        wait_timeout_seconds=wait_timeout_seconds,
        backend_options=backend_options,
    ).run()




def _parse_tool_ref(value: str) -> tuple[str, str]:
    if "/" not in value:
        raise ValueError(f"Tool reference must use 'section/name' format: {value}")
    section, name = value.split("/", 1)
    if not section or not name:
        raise ValueError(f"Invalid tool reference: {value}")
    return section, name


def _referenced_stage_ids(values: Iterable[str]) -> Iterable[str]:
    for value in values:
        if "." in value:
            stage_id, _artifact = value.split(".", 1)
            if stage_id:
                yield stage_id


def _infer_artifact_kind(path: Path) -> ArtifactKind:
    if path.is_dir():
        return ArtifactKind.DIRECTORY
    suffix = logical_suffix(path)
    if suffix == ".csv":
        return ArtifactKind.TABULAR_SCORES
    if suffix in {".sdf", ".sdfgz"}:
        return ArtifactKind.MOLECULE_COLLECTION
    if suffix == ".pdb":
        return ArtifactKind.PROTEIN_STRUCTURE
    return ArtifactKind.FILE


def _paths_from_csv_column(path: Path, column: str) -> list[Path]:
    from caddforge.core.artifacts import iter_manifest_paths

    return list(iter_manifest_paths(path, column))


def _artifact_value_for_config(
    artifact: ArtifactRef,
    *,
    config_cls: type[BaseConfig],
    config_field: str,
) -> Path | list[Path]:
    field = config_cls.model_fields.get(config_field)
    if field is not None and _is_path_list_annotation(field.annotation):
        if not _is_merged_single_file_artifact(artifact) and (
            artifact.paths or artifact.metadata.get("path_collection")
        ):
            return list(artifact.paths)
        return [artifact.primary_path()]
    return artifact.primary_path()


# Reducers that collapse shard outputs into a single merged file. Artifacts
# produced by these reducers expose the merged file via ``path`` while ``paths``
# keeps the per-shard chunks for provenance only; downstream stages must consume
# the merged file, never the individual chunks.
_MERGED_FILE_REDUCERS = frozenset({"csv", "tsv", "sdf", "jsonl"})


def _is_merged_single_file_artifact(artifact: ArtifactRef) -> bool:
    """Return True if the artifact is a single merged file from shard reduction.

    Such artifacts carry the merged output in ``path`` and retain the shard
    chunks in ``paths`` purely for provenance. Downstream binding should feed the
    merged ``path`` (re-splitting it if the consuming stage scatters), rather than
    re-using the upstream chunk shards.
    """
    return (
        artifact.path is not None
        and str(artifact.metadata.get("reducer", "")) in _MERGED_FILE_REDUCERS
    )


def _paired_scatter_values(
    raw_config: dict[str, Any],
    *,
    scatter_field: str,
    config_cls: type[BaseConfig],
    shard_count: int,
) -> dict[str, list[Any]]:
    paired: dict[str, list[Any]] = {}
    for field_name, value in raw_config.items():
        if field_name == scatter_field or not isinstance(value, list) or len(value) != shard_count:
            continue
        if not all(isinstance(item, (str, Path)) for item in value):
            continue
        if _is_path_field(config_cls, field_name):
            paired[field_name] = [Path(item) for item in value]
            continue
        if _is_path_list_field(config_cls, field_name):
            paired[field_name] = [[Path(item)] for item in value]
    return paired


def _is_path_field(config_cls: type[BaseConfig], config_field: str) -> bool:
    field = config_cls.model_fields.get(config_field)
    return bool(field is not None and _is_path_annotation(field.annotation))


def _is_path_list_field(config_cls: type[BaseConfig], config_field: str) -> bool:
    field = config_cls.model_fields.get(config_field)
    return bool(field is not None and _is_path_list_annotation(field.annotation))


def _contains_supported_gzip_path(value: Any) -> bool:
    values = value if isinstance(value, (list, tuple)) else [value]
    return any(
        isinstance(item, (str, Path))
        and is_gzip_path(item)
        and logical_suffix(item) in _SUPPORTED_GZIP_BOUNDARY_SUFFIXES
        for item in values
    )


def _is_path_annotation(annotation: Any) -> bool:
    if annotation is Path:
        return True
    if _is_path_list_annotation(annotation):
        return False
    return any(arg is Path for arg in get_args(annotation))


def _is_path_list_annotation(annotation: Any) -> bool:
    origin = get_origin(annotation)
    if origin is not list:
        # Optional list ports have the same collection semantics as required
        # lists; otherwise a manifest path would be bound in place of its files.
        members = [arg for arg in get_args(annotation) if arg is not type(None)]
        return len(members) == 1 and _is_path_list_annotation(members[0])
    args = get_args(annotation)
    return bool(args) and args[0] is Path


def _split_contract_for_field(plugin: Any, config_field: str) -> SplitContract | None:
    contracts = [
        contract
        for contract in getattr(plugin, "split_contracts", ()) or ()
        if isinstance(contract, SplitContract) and contract.input_field == config_field and contract.legacy_scatter
    ]
    if len(contracts) > 1:
        raise ValueError(f"Tool declares multiple split contracts for '{config_field}'.")
    return contracts[0] if contracts else None


def _output_reducer(
    split_contract: SplitContract | None,
    result_path_key: str,
    paths: list[Path],
) -> str:
    if split_contract is not None and result_path_key in split_contract.merge_outputs:
        reducer = split_contract.merge_outputs[result_path_key]
        if reducer != "auto":
            return reducer
    if paths and all(logical_suffix(path) == ".csv" for path in paths):
        return "csv"
    if split_contract is not None and paths:
        suffix = logical_suffix(paths[0])
        if all(logical_suffix(path) == suffix for path in paths):
            return {".tsv": "tsv", ".sdf": "sdf", ".jsonl": "jsonl"}.get(
                suffix, "manifest"
            )
    return "manifest"










def _artifact_rows_for_provenance(artifact: ArtifactRef) -> list[dict[str, str]]:
    candidates: list[Path] = []
    manifest = artifact.metadata.get("manifest")
    if manifest:
        candidates.append(Path(str(manifest)))
    if artifact.path is not None and artifact.path.suffix.lower() == ".csv":
        candidates.append(artifact.path)
    rows: list[dict[str, str]] = []
    seen: set[Path] = set()
    for path in candidates:
        if not path.exists():
            continue
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        with resolved.open("r", encoding="utf-8", newline="") as handle:
            rows.extend(dict(row) for row in csv.DictReader(handle))
    return rows


def _index_rows_by_path(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    for row in rows:
        for column in (
            "output_file",
            "pose_file",
            "input_file",
            "molecule_file",
            "ligand_file",
            "path",
            "file",
        ):
            raw_path = str(row.get(column, "")).strip()
            if not raw_path:
                continue
            indexed.setdefault(_path_key(Path(raw_path)), row)
    return indexed


def _paths_from_scatter_value(value: Any) -> list[Path]:
    if isinstance(value, Path):
        return [value]
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, Path)]
    return []


def _path_key(path: Path) -> str:
    try:
        return str(path.expanduser().resolve())
    except OSError:
        return str(path.expanduser())


def _fieldnames(rows: list[dict[str, Any]], *, preferred: list[str]) -> list[str]:
    names: list[str] = []
    for name in preferred:
        if name not in names:
            names.append(name)
    for row in rows:
        for key in row:
            if key not in names:
                names.append(key)
    return names


def _write_csv_rows(path: Path, rows: list[dict[str, Any]], *, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
