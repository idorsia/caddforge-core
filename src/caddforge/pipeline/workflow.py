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
        if self.backend != "local":
            raise ValueError(
                "The orchestration coordinator runs locally; choose compute in stage configs"
            )
        if any(s.type or s.scatter for s in self.pipeline.stages):
            raise ValueError(
                "Durable tool chains accept unscattered tool stages; use PipelineExecutor for built-ins/scatter"
            )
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

    def _annotate_stage_job(
        self, job: Job, stage_id: str, *, shard_index: int | None = None
    ) -> None:
        super()._annotate_stage_job(job, stage_id, shard_index=shard_index)
        job.metadata["parent_job_id"] = self.pipeline_job.id
        job.metadata["job_name"] = f"{stage_id.title()} · {self.config.pipeline.name}"
        parent = get_job(self.pipeline_job.id, registry_path=self.registry) or self.pipeline_job
        parent.metadata.setdefault("child_job_ids", []).append(job.id)
        parent.metadata.setdefault("child_run_directories", {})[job.id] = str(job.run_directory)
        if stage_id == (self.config.primary_stage or self.spec.stages[-1].id):
            parent.metadata["primary_job_id"] = job.id
        parent.save_metadata(self.root / "metadata.json")
        record_job(parent, self.registry)
        self.pipeline_job.metadata = parent.metadata
        self.ledger[stage_id].update(job_id=job.id, phase="submitting")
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
        if prior and prior.get("input_sha256") != input_sha256:
            raise ValueError("Recorded stage inputs changed; create a new workflow")
        job = get_job(prior.get("job_id", ""), registry_path=self.registry)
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
            if result is None or result.status != JobStatus.COMPLETED:
                current = refresh_job_status(job, registry_path=self.registry)
                if current.status in TERMINAL:
                    if getattr(tool.plugin, "resume_spec", None) is not None:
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
        return submit_workflow(self, self.config, backend_name="local", **kwargs)

    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        executor = DurablePipelineExecutor(self.config, job)
        if self.config.resume:
            with submission_lock(executor.root, lock_name=".pipeline.lock"):
                (executor.root / "pipeline-cancelled.json").unlink(missing_ok=True)
        try:
            for stage in executor._ordered_stages():
                report_stage(
                    stage.id,
                    summary=f"Submitting or monitoring {stage.tool}; scientific progress belongs to its registered job",
                )
                executor._run_tool(stage)
            return Result(
                job.id,
                job.tool_name,
                JobStatus.COMPLETED,
                {"stages_completed": len(executor.stage_jobs)},
                {"artifact_manifest": executor.root / "artifact_manifest.json"},
                {"primary_job_id": executor.pipeline_job.metadata.get("primary_job_id")},
            )
        except Exception as error:
            executor._save_manifest()
            return Result(
                job.id,
                job.tool_name,
                JobStatus.CANCELLED if isinstance(error, InterruptedError) else JobStatus.FAILED,
                {"error": str(error)},
                {"stage_journal": executor.journal},
                {"primary_job_id": executor.pipeline_job.metadata.get("primary_job_id")},
            )


def inspect_pipeline(job: Job, config: PipelineRunConfig) -> list[ResumeTask]:
    tasks = []
    ledger = _record(Path(job.run_directory) / "pipeline-stages.json")
    for stage in config.pipeline.stages:
        record = ledger.get(stage.id)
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
        elif child.status in TERMINAL and getattr(
            get_tool(*stage.tool.split("/", 1)).plugin, "resume_spec", None
        ):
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
            and child.status in {JobStatus.FAILED, JobStatus.CANCELLED}
            and getattr(get_tool(*stage.tool.split("/", 1)).plugin, "resume_spec", None)
        ):
            fingerprints[stage.id] = plan_job_resume(
                child,
                registry_path=config.registry_path,
                runs_root=Path(job.run_directory),
                owner_job_id=job.id,
            ).fingerprint
    return config.model_copy(update={"resume": True, "reviewed_stage_fingerprints": fingerprints})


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
