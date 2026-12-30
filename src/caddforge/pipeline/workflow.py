"""Durable tool chains built on the existing pipeline binder and job lifecycle.

The small local coordinator only submits and monitors registered tools. Scientific
work always executes through each tool's normal backend, including nested graphs.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import Field, model_validator

from caddforge.config import BaseConfig
from caddforge.core import Job, JobStatus, Result
from caddforge.core.artifacts import ArtifactRef, SplitContract
from caddforge.core.tool import ToolSpec
from caddforge.core.execution import (
    BackendOptions,
    build_backend,
    default_run_directory,
    load_result_for_job,
    persist_config,
    submit_workflow,
)
from caddforge.core.execution_state import ExecutionUncertainError, read_state, submission_lock
from caddforge.core.filesystem import atomic_write_json, file_sha256
from caddforge.core.job_registry import get_job, record_job
from caddforge.core.job_resume import (
    ResumeTask,
    ToolResumeSpec,
    plan_job_resume,
    resume_recorded_job,
)
from caddforge.core.reporting import report_stage
from caddforge.core.runtime_context import RuntimeContext
from caddforge.core.runtime_inputs import iter_input_paths
from caddforge.core.status_refresh import refresh_job_status
from caddforge.plugins import get_tool

from . import shard_journal as shards
from .executor import PipelineExecutor, _is_path_field, _is_path_list_field
from .spec import PipelineSpec, PipelineStageSpec

TERMINAL = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}


def _version(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class PipelineRunConfig(BaseConfig):
    """A recoverable chain; per-stage configs own their scientific compute settings."""

    pipeline: PipelineSpec
    resume: bool = False
    primary_stage: str | None = None
    source_tool_id: str | None = None
    reviewed_stage_fingerprints: dict[str, str] = Field(default_factory=dict)
    poll_interval_seconds: float = Field(default=5, gt=0)
    backend_options: BackendOptions | None = None
    wait_timeout_seconds: float | None = Field(default=None, gt=0)

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        from dataclasses import asdict

        example = super().example_dict()
        example["pipeline"] = PipelineSpec.model_validate(
            {"stages": [{"id": "calculate", "tool": "example/calculation", "config": {}}]}
        ).model_dump(mode="json")
        example["backend_options"] = asdict(BackendOptions())
        return example

    @model_validator(mode="after")
    def validate_chain(self) -> PipelineRunConfig:
        if self.primary_stage and self.primary_stage not in {s.id for s in self.pipeline.stages}:
            raise ValueError("Unknown primary stage")
        return self


def _record(path: Path) -> dict:
    if not path.exists():
        return {}
    if path.is_symlink() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Invalid pipeline journal")
    return json.loads(path.read_text())


class DurablePipelineExecutor(PipelineExecutor):
    """Reuse configuration/artifact binding while retaining durable stage intents."""

    def __init__(self, config: PipelineRunConfig, job: Job) -> None:
        super().__init__(config.pipeline, pipeline_job=job, backend_options=config.backend_options)
        self.config = config
        self.base_dir = Path(job.metadata.get("submission_cwd") or Path.cwd())
        self.registry = config.registry_path
        self.root = Path(job.run_directory)
        self.spec.defaults.registry_path = self.registry
        self.journal = self.root / "pipeline-stages.json"
        self.ledger = _record(self.journal)

    def _save_manifest(self) -> None:
        atomic_write_json(self.journal, self.ledger)
        atomic_write_json(
            self.root / "artifact_manifest.json",
            {
                "pipeline_job": self.pipeline_job.to_metadata_dict(),
                "stages": {
                    stage_id: [job.to_metadata_dict() for job in jobs]
                    for stage_id, jobs in self.stage_jobs.items()
                },
                "artifacts": {key: ref.to_dict() for key, ref in self.artifacts.items()},
            },
        )

    def _run_builtin(self, stage: PipelineStageSpec) -> None:
        """Journal generic stages so recovery never depends on a local monitor."""
        from caddforge.core.lifecycle import persist_result
        record = self.ledger.get(stage.id, {})
        if record.get("builtin"):
            for path, expected in record["bound_sha256"].items():
                if file_sha256(Path(path)) != expected:
                    raise ValueError("Committed builtin output changed")
            for key, value in record["artifacts"].items():
                self.artifacts[f"{stage.id}.{key}"] = ArtifactRef.from_dict(value)
            child = get_job(record["job_id"], registry_path=self.registry)
            if child is None:
                raise ValueError("Builtin execution declaration is unavailable")
            self.stage_jobs[stage.id] = [child]
            return
        context = getattr(self, "runtime_context", None)
        if context is not None and context.allocated_runtime:
            from dataclasses import replace
            from caddforge.core.execution_family import CURRENT
            from caddforge.core.artifact_sync import publish_closed_tree
            import csv
            original = self.pipeline_job
            scratch = context.scratch_subdir("pipeline-builtins")
            source = scratch / "stages" / stage.id
            target = self.root / "stages" / stage.id
            def remap(value):
                if isinstance(value, Path):
                    return target / value.relative_to(source) if value.is_relative_to(source) else value
                if isinstance(value, str) and value.startswith(str(source) + "/"):
                    return str(target) + value[len(str(source)):]
                if isinstance(value, dict):
                    return {key: remap(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [remap(item) for item in value]
                return value
            self.pipeline_job = replace(original, run_directory=scratch)
            token = CURRENT.set(None)
            try:
                super()._run_builtin(stage)
                for path in (source / "results").rglob("*"):
                    if path.suffix == ".csv":
                        temporary = path.with_suffix(".publishing")
                        with path.open(newline="") as inp, temporary.open("w", newline="") as out:
                            reader = csv.reader(inp); writer = csv.writer(out)
                            for row in reader:
                                writer.writerow([remap(value) for value in row])
                        temporary.replace(path)
                    elif path.suffix == ".json":
                        if path.stat().st_size > 16 * 1024 * 1024:
                            raise ValueError("Builtin JSON publication exceeds budget")
                        atomic_write_json(path, remap(json.loads(path.read_text())))
                if not publish_closed_tree(source / "results", target / "results").complete:
                    raise OSError("Builtin publication remains incomplete")
            except BaseException:
                context.retain_scratch("Pipeline builtin publication did not complete")
                raise
            finally:
                CURRENT.reset(token)
                self.pipeline_job = original
            for key, artifact in list(self.artifacts.items()):
                if key.startswith(stage.id + "."):
                    self.artifacts[key] = replace(artifact, path=remap(artifact.path),
                        paths=remap(artifact.paths), metadata=remap(artifact.metadata))
            child = self.stage_jobs[stage.id][0]
            child.run_directory = target
            child.save_metadata(target / "metadata.json")
            record_job(child, registry_path=self.registry)
        else:
            super()._run_builtin(stage)
        child = self.stage_jobs[stage.id][0]
        artifacts = {key.split(".", 1)[1]: value for key, value in self.artifacts.items() if key.startswith(stage.id + ".")}
        paths = {str(path): file_sha256(path) for artifact in artifacts.values()
                 for path in [artifact.path, *artifact.paths] if path and path.is_file()}
        persist_result(child, Result(child.id, child.tool_name, JobStatus.COMPLETED,
                       paths={key: value.path for key, value in artifacts.items() if value.path}), registry_path=self.registry)
        self.ledger[stage.id] = {"builtin": True, "job_id": child.id, "phase": "completed",
            "artifacts": {key: value.to_dict() for key, value in artifacts.items()},
            "bound_sha256": paths, "bound_versions": {path: _version(Path(path)) for path in paths}}
        self._save_manifest()

    def _plan_scatter(
        self,
        stage: PipelineStageSpec,
        raw_config: dict[str, Any],
        tool_spec: ToolSpec,
        split_contract: SplitContract | None,
    ) -> tuple[list[Any], Path | None]:
        """Never rewrite existing split inputs under an acknowledged worker."""
        from pydantic_core import to_jsonable_python

        self._check_cancelled()
        raw_config.update(registry_path=str(self.registry), export_results=False)
        if raw_config.get("distribution", {}).get("enabled"):
            raise ValueError("Specify scatter or tool distribution, not both")
        record = self.ledger.get(stage.id)
        shards.verify_declarations(self.pipeline_job, stage.id, record or {})
        signature = shards.digest([stage.model_dump(mode="json"), raw_config])
        if record is not None:
            if record.get("plan_hash") != signature:
                raise ValueError("Scatter plan changed or lacks verification evidence")
            shards.verify(record["split_sha256"])
            for index, entry in record["shards"].items():
                child = shards.owned_child(
                    self.pipeline_job, stage.id, int(index), entry, self.registry
                )
                decision = shards.action(child, self.config)
                if decision == "reuse verified shard":
                    shards.result_evidence(child, self._load_completed_result(child))
                shards.verify(entry["inputs"])
                shards.verify(entry.get("outputs", {}))
            path = record["plan"]
            return _record(Path(path))["values"], Path(record["manifest"]) if record[
                "manifest"
            ] else None
        values, manifest = super()._plan_scatter(stage, raw_config, tool_spec, split_contract)
        path = self.root / "stages" / stage.id / "scatter-plan.json"
        atomic_write_json(path, {"values": to_jsonable_python(values)})
        self.ledger[stage.id] = {
            "shards": {},
            "phase": "planned",
            "plan_hash": signature,
            "plan": str(path),
            "manifest": str(manifest) if manifest else None,
            "split_sha256": shards.hashes([values, manifest, path]),
        }
        self._save_manifest()
        return values, manifest

    def _submit_scatter_shard(
        self, stage: PipelineStageSpec, index: int, workflow: Any, cfg: BaseConfig, **kwargs: Any
    ) -> Job:
        """Serialize cancellation and acknowledgement, leaving workers concurrent."""
        from caddforge.core.execution import submit_prepared_workflow_job
        from caddforge.core.execution_state import begin_attempt

        entries = self.ledger[stage.id]["shards"]
        signature = shards.digest(cfg.model_dump(mode="json", exclude={"job_name"}))
        ports = kwargs.get("input_ports", ())
        inputs = shards.hashes(list(iter_input_paths(cfg, ports)))
        previous = entries.get(str(index))
        if previous:
            if previous["config_hash"] != signature or previous["inputs"] != inputs:
                raise ValueError("Recorded scatter configuration or inputs changed")
            job = shards.owned_child(self.pipeline_job, stage.id, index, previous, self.registry)
            decision = shards.action(job, cfg)
            if decision != "retry stopped shard":
                if "outputs" in previous:
                    shards.verify(previous["outputs"])
                return job
            if not self.config.resume:
                raise ExecutionUncertainError("Review the stopped shard before retrying")

        with submission_lock(self.root, lock_name=".pipeline.lock"):
            self._check_cancelled()
            if previous:
                previous["phase"] = "retrying"
                self._save_manifest()
                begin_attempt(job)
                job = submit_prepared_workflow_job(
                    workflow,
                    cfg,
                    job,
                    backend_name=cfg.backend,
                    local_async=True,
                    backend_options=self.backend_options,
                    submission_cwd=self.base_dir,
                    input_ports=ports,
                )
            else:
                entry = entries[str(index)] = {
                    "config_hash": signature,
                    "inputs": inputs,
                    "phase": "preparing",
                }
                self._save_manifest()
                annotate = kwargs["prepared_job_callback"]

                def prepared(child: Job) -> None:
                    child.metadata["verify_output_collections"] = shards.collections(
                        stage, get_tool(*stage.tool.split("/", 1)).plugin
                    )
                    entry.update(job_id=child.id, phase="prepared")
                    annotate(child)

                def committed(child: Job) -> None:
                    entry["phase"] = "submitting"
                    self._save_manifest()

                kwargs.update(prepared_job_callback=prepared, prepared_job_committed=committed)
                job = submit_workflow(workflow, cfg, local_async=True, **kwargs)
            entries[str(index)]["phase"] = "submitted"
            self._save_manifest()
            return job

    def _prepare_gz_boundaries(
        self,
        config: dict,
        config_cls: type[BaseConfig],
        stage: PipelineStageSpec,
        plugin: Any,
        **kwargs: Any,
    ) -> tuple[dict, Any]:
        """Keep worker destinations stable and private across monitor timeouts."""
        from dataclasses import replace

        prepared, state = super()._prepare_gz_boundaries(
            config, config_cls, stage, plugin, **kwargs
        )
        if state.outputs:
            directory = self.root / "stages" / stage.id / "pending-compression"
            directory.mkdir(parents=True, exist_ok=True)
            for index, boundary in enumerate(state.outputs):
                key = shards.digest([boundary.config_field, boundary.requested_path])
                path = directory / f"{key}{boundary.staging_path.suffix}"
                prepared[boundary.config_field] = path
                state.outputs[index] = replace(boundary, staging_path=path)
            # Cleanup must not remove worker-owned files on cancellation or timeout.
            state.staged_output_paths.clear()
            state.retain_source = True
        return prepared, state

    @staticmethod
    def _persist_completed_result(job: Job, result: Result) -> None:
        """Commit transformed paths and their checksums in one canonical record."""
        from caddforge.core.artifacts import output_checksums

        if "verify_output_collections" in job.metadata:
            transformed = output_checksums(result.paths, job.metadata["verify_output_collections"])
            original = result.extra["committed_outputs"]
            for path in original.keys() & transformed.keys():
                if original[path] != transformed[path]:
                    raise ValueError("Scatter output changed during compression")
            result.extra.setdefault("worker_outputs", original)
            result.extra["committed_outputs"] = transformed
            if supplied := result.extra.get("artifact_sha256"):
                result.extra.setdefault("worker_artifact_sha256", supplied)
                result.extra["artifact_sha256"] = {
                    key: transformed[str(result.paths[key])] for key in supplied
                }
        PipelineExecutor._persist_completed_result(job, result)

    def _finalize_gz_result(self, job: Job, result: Result, state: Any) -> None:
        """Journal stable paths after any compressed output has been published."""
        if "shard_index" in job.metadata:
            shards.result_evidence(job, result)
        if state.outputs:
            super()._finalize_gz_result(job, result, state)
            # Only now may cleanup retire the verified private staging files.
            state.staged_output_paths.update(boundary.staging_path for boundary in state.outputs)
        if "shard_index" in job.metadata:
            record = self.ledger[job.metadata["stage_id"]]["shards"][
                str(job.metadata["shard_index"])
            ]
            evidence = shards.result_evidence(job, result)
            if record.get("outputs", evidence) != evidence:
                raise ValueError("Recorded scatter output changed")
            record.update(outputs=evidence, phase="completed")
            self._save_manifest()

    def _reduce_shard_artifacts(
        self, stage: PipelineStageSpec, shard_artifacts: list[dict[str, ArtifactRef]], **kwargs: Any
    ) -> dict[str, ArtifactRef]:
        self._check_cancelled()
        for entry in self.ledger[stage.id]["shards"].values():
            shards.verify(entry["outputs"])
        reduced = super()._reduce_shard_artifacts(stage, shard_artifacts, **kwargs)
        self._check_cancelled()
        self.ledger[stage.id]["phase"] = "completed"
        return reduced

    def _annotate_stage_job(
        self, job: Job, stage_id: str, *, shard_index: int | None = None
    ) -> None:
        super()._annotate_stage_job(job, stage_id, shard_index=shard_index)
        job.metadata["parent_job_id"] = self.pipeline_job.id
        job.metadata["distribution_stage"] = True
        review=self.pipeline_job.metadata.get("host_stages",{}).get(stage_id)
        if review and job.backend=="slurm":
            job.metadata["host_compute"]=review["compute"]
        job.metadata["job_name"] = f"{stage_id.title()} · {self.config.pipeline.name}"
        parent = get_job(self.pipeline_job.id, registry_path=self.registry) or self.pipeline_job
        parent.metadata.setdefault("child_job_ids", []).append(job.id)
        parent.metadata.setdefault("child_run_directories", {})[job.id] = str(job.run_directory)
        if stage_id == (self.config.primary_stage or self.spec.stages[-1].id):
            parent.metadata["primary_job_id"] = job.id
        parent.save_metadata(self.root / "metadata.json")
        record_job(parent, self.registry)
        self.pipeline_job.metadata = parent.metadata
        if shard_index is None:
            self.ledger[stage_id].update(job_id=job.id, phase="submitting")
        else:
            self.ledger[stage_id]["phase"] = "submitting"
        self._save_manifest()

    def _check_cancelled(self) -> None:
        if (self.root / "pipeline-cancelled.json").exists() or read_state(self.pipeline_job).get(
            "phase"
        ) == "cancelled":
            raise InterruptedError("Pipeline cancellation requested")

    def _wait_for_job(self, job: Job) -> None:
        deadline = (
            time.monotonic() + self.config.wait_timeout_seconds
            if self.config.wait_timeout_seconds
            else None
        )
        while True:
            self._check_cancelled()
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    "Stage monitoring timed out; science remains registered and can be reattached"
                )
            current = get_job(job.id, registry_path=self.registry) or job
            current = refresh_job_status(current, registry_path=self.registry)
            if current.status in TERMINAL:
                if current.status != JobStatus.COMPLETED:
                    raise RuntimeError(
                        f"Stage {current.id} finished with {current.status.value}; inspect its diagnostics before recovery"
                    )
                return
            if build_backend(current.backend, self.config).restore_handle(current) is None:
                raise ExecutionUncertainError(
                    "Stage has no acknowledged backend handle; reconcile before recovery"
                )
            time.sleep(self.config.poll_interval_seconds)

    def _run_tool(self, stage: PipelineStageSpec) -> None:
        tool = get_tool(*stage.tool.split("/", 1))
        raw = self._bind_tool_inputs(
            self._apply_defaults(self._load_stage_config_mapping(stage)),
            stage,
            tool.plugin,
            tool.config_cls,
        )
        raw.update(registry_path=str(self.registry), export_results=False)
        if stage.scatter is not None:
            if raw.get("distribution", {}).get("enabled"):
                raise ValueError("Specify stage scatter or tool distribution, not both")
            scatter = stage.scatter
            raw["distribution"] = dict(enabled=True, by=scatter.by, chunks=scatter.chunks,
                chunk_size=scatter.chunk_size, submission=scatter.submission,
                max_concurrent=scatter.max_concurrent, array_task_limit=scatter.array_task_limit)
        raw.pop("run_directory", None)
        for key, value in list(raw.items()):
            if value is not None and _is_path_field(tool.config_cls, key):
                candidate = self._resolve_path(value).expanduser()
                if candidate.exists():
                    raw[key] = str(candidate.resolve())
            elif isinstance(value, list) and _is_path_list_field(tool.config_cls, key):
                raw[key] = [str(self._resolve_path(p).expanduser().resolve()) for p in value]
        digest = hashlib.sha256(json.dumps(raw, sort_keys=True, default=str).encode()).hexdigest()
        prior = self.ledger.get(stage.id, {})
        cfg = tool.config_cls.model_validate(raw)
        review=self.pipeline_job.metadata.get("host_stages",{}).get(stage.id)
        if review:
            from caddforge.host.bindings import Item,validate_bindings
            from caddforge.host.catalog import host_inputs
            evidence={}
            items={}
            for port in host_inputs(tool.plugin):
                if port.name not in review["inputs"]:
                    continue
                path=getattr(cfg,port.config_field)
                input_digest=file_sha256(path)
                expected=review["inputs"][port.name][0].get("asset",{}).get("sha256")
                if port.name in stage.inputs:
                    from caddforge.core.filesystem import copy_verified

                    upstream = stage.inputs[port.name].split(".", 1)[0]
                    expected = self.ledger[upstream]["bound_sha256"][str(path)]
                    private = self.root / "linked" / stage.id / port.name / path.name
                    private.parent.mkdir(parents=True, exist_ok=True)
                    copy_verified(path, private)
                    path = private
                    setattr(cfg, port.config_field, private)
                    input_digest = file_sha256(private)
                if not expected or input_digest != expected:
                    raise ValueError("Reviewed stage input changed")
                item=Item.model_validate(tool.plugin.inspect_host_input(port.name,path,0,review["settings"]))
                items[port.name]=[item]
                evidence[port.name]=[dict(asset=dict(sha256=input_digest),item=item.model_dump(mode="json"))]
            validate_bindings(host_inputs(tool.plugin),items)
            preview=getattr(tool.plugin,"review_host_inputs",None)
            if callable(preview):
                preview(cfg,evidence)
        policy = getattr(tool.plugin, "input_fingerprint", None)
        input_sha256 = (
            policy(cfg)
            if callable(policy)
            else {
                str(path): file_sha256(path)
                for path in iter_input_paths(cfg, getattr(tool.plugin, "input_ports", ()))
            }
        )
        if prior and prior.get("config_hash") != digest:
            raise ValueError("Recorded stage configuration changed; create a new workflow")
        job = get_job(prior.get("job_id", ""), registry_path=self.registry)
        if prior and prior.get("input_sha256") != input_sha256:
            if (job is None or not job.metadata.get("distribution_inputs_retained") or
                any(prior.get("input_sha256", {}).get(path) != value for path, value in input_sha256.items())):
                raise ValueError("Recorded stage inputs changed; create a new workflow")
        if prior.get("job_id") and job is None:
            raise ExecutionUncertainError(
                "Recorded stage is missing from the registry; reconcile before recovery"
            )
        if prior and not job:
            raise ExecutionUncertainError(
                "Stage preparation acknowledgement is uncertain; reconcile before recovery"
            )
        if job is not None:
            if (
                not Path(job.run_directory).resolve().is_relative_to(self.root.resolve())
                or job.metadata.get("parent_job_id") != self.pipeline_job.id
            ):
                raise ValueError("Cannot verify stage ownership")
            for path, expected in prior.get("bound_sha256", {}).items():
                if file_sha256(Path(path)) != expected:
                    raise ValueError("Committed preparation output changed; cannot reuse it")
            result = load_result_for_job(job)
            if self.config.resume and result is not None and result.status == JobStatus.COMPLETED and cfg.distribution.enabled:
                from caddforge.core.distribution import resolve_contract
                _, contract = resolve_contract(None, cfg, tool=tool)
                if contract.verify is None:
                    raise ValueError("Tool must declare verification before distributed results can be reused")
                contract.verify(job, cfg, result)
            if result is None or result.status != JobStatus.COMPLETED:
                current = refresh_job_status(job, registry_path=self.registry)
                if current.status in TERMINAL:
                    if (getattr(tool.plugin, "resume_spec", None) is not None or (Path(current.run_directory) / "distribution-plan.json").is_file()):
                        review = plan_job_resume(
                            current,
                            registry_path=self.registry,
                            runs_root=self.root,
                            owner_job_id=self.pipeline_job.id,
                        )
                        if not review.eligible:
                            raise ValueError("; ".join(review.blockers))
                        if review.fingerprint != self.config.reviewed_stage_fingerprints.get(
                            stage.id
                        ):
                            raise ValueError(
                                "Scientific stage recovery changed; review the workflow again"
                            )
                        job = resume_recorded_job(
                            current,
                            registry_path=self.registry,
                            runs_root=self.root,
                            owner_job_id=self.pipeline_job.id,
                            expected_fingerprint=review.fingerprint,
                            idempotency_key=f"pipeline-{self.pipeline_job.metadata.get('attempt_id')}-{stage.id}",
                        )
                    else:
                        # An explicit parent recovery retries a stopped stage; no
                        # scientific retries occur during the original execution.
                        self.ledger.pop(stage.id)
                        job = None
        if job is None:
            cfg.run_directory = self.root / "stages" / stage.id / uuid4().hex
            workflow = self._instantiate_workflow(tool.workflow_cls, cfg)
            with submission_lock(self.root, lock_name=".pipeline.lock"):
                self._check_cancelled()
                self.ledger[stage.id] = {
                    "config_hash": digest,
                    "phase": "preparing",
                    "input_sha256": input_sha256,
                    "input_versions": {path: _version(Path(path)) for path in input_sha256},
                }
                self._save_manifest()
                job = submit_workflow(
                    workflow,
                    cfg,
                    backend_name=cfg.backend,
                    local_async=True,
                    registry_path=self.registry,
                    submission_cwd=self.base_dir,
                    input_ports=tuple(getattr(tool.plugin, "input_ports", ())),
                    prepared_job_callback=lambda prepared: self._annotate_stage_job(
                        prepared, stage.id
                    ),
                    backend_options=self.backend_options,
                )
                self.ledger[stage.id]["phase"] = "submitted"
                self._save_manifest()
        self._wait_for_job(job)
        result = self._load_completed_result(job)
        artifacts = self._artifacts_from_result(stage, result, tool.plugin)
        for artifact in artifacts.values():
            expected = result.extra.get("artifact_sha256", {}).get(
                artifact.metadata.get("result_path_key")
            )
            if expected and file_sha256(artifact.path) != expected:
                raise ValueError("Committed artifact differs from its producer's verified output")
        self.stage_jobs[stage.id] = [job]
        for alias, ref in artifacts.items():
            self.artifacts[f"{stage.id}.{alias}"] = ref
        # Hash only files explicitly bound downstream, never bulk trajectories.
        bound = {
            ref.split(".", 1)[1]
            for downstream in self.spec.stages
            for ref in downstream.inputs.values()
            if ref.startswith(stage.id + ".")
        }
        if review:
            bound=set(artifacts)
            if any(Path(job.run_directory).resolve() not in ref.path.resolve().parents for ref in artifacts.values()):
                raise ValueError("Unowned stage output")
        self.ledger[stage.id].update(
            phase="completed",
            bound_sha256={str(artifacts[a].path): file_sha256(artifacts[a].path) for a in bound},
            bound_versions={str(artifacts[a].path): _version(artifacts[a].path) for a in bound},
        )
        self._save_manifest()


class PipelineWorkflow:
    """Registered coordinator with the same submission/resume API as tools."""

    tool_name = "run"
    section = "pipeline"
    registry_coordinator = True

    def __init__(self, config: PipelineRunConfig) -> None:
        self.config = config

    def prepare_job(self) -> Job:
        root = self.config.run_directory
        if self.config.resume and root and (root / "metadata.json").is_file():
            return Job.from_metadata_dict(_record(root / "metadata.json"))
        identifier = uuid4().hex
        root = Path(root or default_run_directory("runs", identifier)).resolve()
        if root.exists() and any(root.iterdir()):
            raise FileExistsError("Pipeline requires an empty run directory")
        root.mkdir(parents=True, exist_ok=True)
        # Retain known declared files before dispatch; future artifact bindings
        # are resolved from committed upstream outputs by the coordinator.
        from caddforge.core.filesystem import copy_verified
        from pydantic import TypeAdapter
        for stage in self.config.pipeline.stages:
            if not stage.tool or not isinstance(stage.config, dict):
                continue
            tool = get_tool(*stage.tool.split("/", 1))
            for port in getattr(tool.plugin, "input_ports", ()):
                field = tool.config_cls.model_fields.get(port.config_field)
                raw = stage.config.get(port.config_field)
                if field is None or raw is None:
                    continue
                value = TypeAdapter(field.annotation).validate_python(raw)
                paths = value if isinstance(value, list) else [value]
                if not all(isinstance(p, Path) for p in paths):
                    continue
                retained = []
                for index, path in enumerate(paths):
                    target = root / "inputs" / stage.id / port.config_field / str(index) / path.name
                    copy_verified(path, target)
                    retained.append(str(target))
                stage.config[port.config_field] = retained if isinstance(value, list) else retained[0]
        job = Job(
            identifier,
            "run",
            backend="local",
            run_directory=root,
            metadata={
                "section": "pipeline",
                "job_kind": "pipeline",
                "job_name": self.config.job_name,
                "source_tool_id": self.config.source_tool_id,
                "child_job_ids": [],
                "child_run_directories": {},
                "results_export_include_children": True,
            },
        )
        persist_config(self.config, root)
        job.save_metadata(root / "metadata.json")
        record_job(job, self.config.registry_path)
        return job

    def submit(self, **kwargs: Any) -> Job:
        return submit_workflow(self, self.config, backend_name=self.config.backend, **kwargs)

    def normalize_submission(self, *, submission_cwd: Path | None = None,
                             backend_options: BackendOptions | None = None) -> None:
        """Freeze stage configs and select the actual coordinator before preparation."""
        from caddforge.core.execution import resolve_existing_config_paths
        if backend_options is not None:
            self.config.backend_options = backend_options
        executor = PipelineExecutor.__new__(PipelineExecutor)
        executor.spec = self.config.pipeline
        executor.base_dir = Path(submission_cwd or Path.cwd()).resolve()
        scientific = []
        for stage in self.config.pipeline.stages:
            raw = executor._load_stage_config_mapping(stage)
            if stage.tool:
                raw = executor._apply_defaults(raw)
                tool = get_tool(*stage.tool.split("/", 1))
                # Future artifact-bound required inputs are validated when bound.
                base = BaseConfig.model_validate({k: v for k, v in raw.items() if k in BaseConfig.model_fields})
                resolve_existing_config_paths(base, base_dir=executor.base_dir)
                raw.update({k: v for k, v in base.model_dump(mode="json").items() if k in raw})
                for port in getattr(tool.plugin, "input_ports", ()):
                    field = tool.config_cls.model_fields.get(port.config_field)
                    if field and raw.get(port.config_field) is not None:
                        from pydantic import TypeAdapter
                        value = TypeAdapter(field.annotation).validate_python(raw[port.config_field])
                        values = value if isinstance(value, list) else [value]
                        if all(isinstance(p, Path) for p in values):
                            resolved = [str((executor.base_dir / p).resolve()) for p in values]
                            raw[port.config_field] = resolved if isinstance(value, list) else resolved[0]
                scientific.append(base)
                import sys
                if base.backend == "slurm" and not raw.get("slurm_python_executable"):
                    setup = base.slurm_setup_commands or (
                        self.config.backend_options.slurm_setup if self.config.backend_options else [])
                    raw["slurm_python_executable"] = "python" if setup else sys.executable
            stage.config = raw
        selected = self.config.pipeline.orchestration.backend
        backends = {cfg.backend for cfg in scientific}
        if len(backends) > 1:
            raise ValueError("Durable pipelines require uniform scientific backends")
        effective = next(iter(backends), self.config.pipeline.defaults.backend)
        if selected != "auto":
            if backends and selected != effective:
                raise ValueError("Coordinator backend must match scientific stage backends")
            effective = selected
        self.config.backend = effective
        if effective == "slurm":
            inherited = scientific[0] if scientific else BaseConfig()
            if self.config.backend_options:
                opts = self.config.backend_options
                mapping = {"slurm_setup": "slurm_setup_commands", "slurm_env_pack": "slurm_env_pack_path",
                           "slurm_wheelhouse": "slurm_wheelhouse_path", "slurm_requirements": "slurm_requirements_path",
                           "slurm_partition": "slurm_partition", "slurm_account": "slurm_account"}
                for source, target in mapping.items():
                    if getattr(opts, source):
                        setattr(inherited, target, getattr(opts, source))
            for key in ("slurm_partition", "slurm_account", "slurm_setup_commands", "slurm_env_pack_path", "slurm_wheelhouse_path", "slurm_requirements_path"):
                setattr(self.config, key, getattr(inherited, key))
            self.config.slurm_nodes = self.config.slurm_ntasks = self.config.slurm_cpus_per_task = 1
            overrides = self.config.pipeline.orchestration.compute.model_dump(exclude_unset=True)
            invalid = set(overrides) - {key for key in BaseConfig.model_fields if key.startswith("slurm_") or key == "sbatch_options"}
            if invalid:
                raise ValueError(f"Invalid coordinator compute settings: {sorted(invalid)}")
            validated = BaseConfig.model_validate({**self.config.model_dump(), **overrides})
            for key in overrides:
                setattr(self.config, key, getattr(validated, key))

    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        if context is not None and context.allocated_runtime:
            from caddforge.core.execution_family import execution_family
            from caddforge.core.runtime_helpers import slurm_cli_availability
            available, missing = slurm_cli_availability()
            if not available:
                raise RuntimeError(f"Cluster orchestration unavailable; missing commands: {missing}")
            with execution_family(Path(job.run_directory)) as family:
                family.record(job)
                return self._run_coordinator(job, context)
        return self._run_coordinator(job, context)

    def _run_coordinator(self, job: Job, context: RuntimeContext | None = None) -> Result:
        executor = DurablePipelineExecutor(self.config, job)
        executor.runtime_context = context
        def pooled_paths(primary, result):
            if not job.metadata.get("distribution_parent") or result is None:
                return {}
            from caddforge.core.filesystem import copy_verified
            paths = {key: path for key, path in result.paths.items() if key != "result_record"}
            scientific_root = Path(primary.run_directory) / "results"
            for key, path in list(paths.items()):
                path = Path(path)
                if path.suffix in {".csv", ".json"} and path.is_relative_to(scientific_root):
                    target = Path(job.run_directory) / "results" / path.relative_to(scientific_root)
                    copy_verified(path, target)
                    paths[key] = target
            return paths
        if self.config.resume:
            with submission_lock(executor.root, lock_name=".pipeline.lock"):
                (executor.root / "pipeline-cancelled.json").unlink(missing_ok=True)
        try:
            for stage in executor._ordered_stages():
                report_stage(
                    stage.id,
                    summary=f"Submitting or monitoring {stage.tool}; scientific progress belongs to its registered job",
                )
                executor._check_cancelled()
                if stage.type:
                    executor._run_builtin(stage)
                    for child in executor.stage_jobs[stage.id]:
                        if child.id not in job.metadata.setdefault("child_job_ids", []):
                            job.metadata["child_job_ids"].append(child.id)
                        job.metadata.setdefault("child_run_directories", {})[child.id] = str(child.run_directory)
                    job.save_metadata(Path(job.run_directory) / "metadata.json")
                    record_job(job, registry_path=self.config.registry_path)
                    executor._save_manifest()
                elif stage.scatter and stage.scatter.submission is None:
                    PipelineExecutor._run_tool(executor, stage)
                    executor.stage_jobs[stage.id] = [
                        get_job(child.id, registry_path=executor.registry) or child
                        for child in executor.stage_jobs[stage.id]
                    ]
                    executor._save_manifest()
                else:
                    executor._run_tool(stage)
            primary = get_job(executor.pipeline_job.metadata.get("primary_job_id", ""), registry_path=self.config.registry_path) if job.metadata.get("distribution_parent") else None
            pooled = load_result_for_job(primary) if primary else None
            return Result(
                job.id,
                job.tool_name,
                JobStatus.COMPLETED,
                pooled.metrics if job.metadata.get("distribution_parent") and pooled else {"stages_completed": len(executor.stage_jobs)},
                {"artifact_manifest": executor.root / "artifact_manifest.json", **pooled_paths(primary, pooled)},
                {"primary_job_id": executor.pipeline_job.metadata.get("primary_job_id")},
            )
        except Exception as error:
            executor._save_manifest()
            primary = get_job(executor.pipeline_job.metadata.get("primary_job_id", ""), registry_path=self.config.registry_path) if job.metadata.get("distribution_parent") else None
            pooled = load_result_for_job(primary) if primary else None
            return Result(
                job.id,
                job.tool_name,
                JobStatus.CANCELLED if isinstance(error, InterruptedError) else JobStatus.FAILED,
                {**(pooled.metrics if job.metadata.get("distribution_parent") and pooled else {}), "error": str(error)},
                {"stage_journal": executor.journal, **pooled_paths(primary, pooled)},
                {"primary_job_id": executor.pipeline_job.metadata.get("primary_job_id")},
            )


def inspect_pipeline(job: Job, config: PipelineRunConfig) -> list[ResumeTask]:
    tasks = []
    ledger = _record(Path(job.run_directory) / "pipeline-stages.json")
    for stage in config.pipeline.stages:
        record = ledger.get(stage.id)
        if stage.scatter and stage.scatter.submission is None:
            try:
                shards.verify_declarations(job, stage.id, record or {})
            except ExecutionUncertainError as exc:
                tasks.append(ResumeTask(job.id, stage.id, "blocked", blockers=(str(exc),)))
                continue
        if record and "shards" in record:
            tasks.extend(shards.inspect_shards(job, stage.id, record, config))
            continue
        if not record:
            tasks.append(ResumeTask(job.id, stage.id, "start unstarted stage"))
            continue
        child = get_job(record.get("job_id", ""), registry_path=config.registry_path)
        if child is None:
            tasks.append(
                ResumeTask(
                    job.id,
                    stage.id,
                    "blocked",
                    blockers=("Stage acknowledgement is uncertain; reconcile before recovery",),
                )
            )
            continue
        result = load_result_for_job(child)
        if (
            child.status not in TERMINAL
            and build_backend(child.backend, config).restore_handle(child) is None
        ):
            tasks.append(
                ResumeTask(
                    child.id,
                    stage.id,
                    "blocked",
                    blockers=(
                        "Stage has no acknowledged backend handle; reconcile before recovery",
                    ),
                )
            )
            continue
        observed_versions = {}
        for category in ("input", "bound"):
            for path in record.get(f"{category}_sha256", {}):
                candidate = Path(path)
                expected_version = record.get(f"{category}_versions", {}).get(path)
                if not candidate.is_file():
                    if category == "input" and child.metadata.get("distribution_inputs_retained"):
                        continue  # Worker verifies independently retained inputs before any reuse.
                    tasks.append(
                        ResumeTask(
                            child.id,
                            stage.id,
                            "blocked",
                            blockers=("Recorded stage input or preparation output is missing",),
                        )
                    )
                    continue
                current_version = _version(candidate)
                observed_versions[path] = current_version
                if expected_version and current_version[0] != expected_version[0]:
                    tasks.append(
                        ResumeTask(
                            child.id,
                            stage.id,
                            "blocked",
                            blockers=("Recorded stage input or preparation output changed",),
                        )
                    )
        evidence = hashlib.sha256(
            json.dumps({"record": record, "versions": observed_versions}, sort_keys=True).encode()
        ).hexdigest()
        if result and result.status == JobStatus.COMPLETED:
            tasks.append(
                ResumeTask(
                    child.id,
                    stage.id,
                    "reuse verified stage",
                    evidence=evidence,
                    warnings=(
                        "Worker rechecks input and bound-artifact checksums before reuse; inspection reads file metadata only",
                    ),
                )
            )
        elif stage.tool and child.status in TERMINAL and (getattr(
            get_tool(*stage.tool.split("/", 1)).plugin, "resume_spec", None
        ) or (Path(child.run_directory) / "distribution-plan.json").is_file()):
            nested = plan_job_resume(
                child,
                registry_path=config.registry_path,
                runs_root=Path(job.run_directory),
                owner_job_id=job.id,
            )
            tasks.extend(nested.tasks)
            if nested.blockers:
                tasks.append(ResumeTask(child.id, stage.id, "blocked", blockers=nested.blockers))
        else:
            tasks.append(
                ResumeTask(
                    child.id,
                    stage.id,
                    "retry stopped stage" if child.status in TERMINAL else "monitor existing stage",
                    evidence=evidence,
                )
            )
    return tasks


def resume_config(job: Job, config: PipelineRunConfig) -> PipelineRunConfig:
    fingerprints = {}
    ledger = _record(Path(job.run_directory) / "pipeline-stages.json")
    for stage in config.pipeline.stages:
        child = get_job(
            ledger.get(stage.id, {}).get("job_id", ""), registry_path=config.registry_path
        )
        if (
            child
            and stage.tool
            and child.status in {JobStatus.FAILED, JobStatus.CANCELLED}
            and (getattr(get_tool(*stage.tool.split("/", 1)).plugin, "resume_spec", None) or (Path(child.run_directory) / "distribution-plan.json").is_file())
        ):
            fingerprints[stage.id] = plan_job_resume(
                child,
                registry_path=config.registry_path,
                runs_root=Path(job.run_directory),
                owner_job_id=job.id,
            ).fingerprint
    prepared = config.model_copy(deep=True, update={"resume": True, "reviewed_stage_fingerprints": fingerprints})
    PipelineWorkflow(prepared).normalize_submission(submission_cwd=Path(job.metadata.get("submission_cwd") or Path.cwd()))
    return prepared


class PipelineTool:
    section = "pipeline"
    name = "run"
    config_cls = PipelineRunConfig
    workflow_cls = PipelineWorkflow
    input_ports = ()
    output_ports = ()
    resume_spec = ToolResumeSpec(inspect_pipeline, resume_config, coordinator_only=True)


def submit_pipeline(
    spec: PipelineSpec,
    *,
    registry_path: Path | None = None,
    runs_root: Path = Path("runs"),
    local_async: bool = True,
) -> Job:
    """Submit a durable tool chain from Python or a controller."""
    cfg = PipelineRunConfig(
        pipeline=spec, registry_path=registry_path or spec.defaults.registry_path
    )
    return PipelineWorkflow(cfg).submit(runs_root=runs_root, local_async=local_async)
