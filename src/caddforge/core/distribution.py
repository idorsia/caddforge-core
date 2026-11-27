"""Tool-declared partitioning on the existing coordinator and task graph."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from caddforge.config import BaseConfig
from .reporting import reported_workflow, current_reporter

from .execution import prepare_workflow_job, persist_config
from .filesystem import atomic_write_json, file_sha256
from .job import Job
from .result import Result
from .runtime_inputs import iter_input_paths
from .task_graph import Task, submit_task_graph


def resume_spec() -> Any:
    """Reuse the reviewed graph resume protocol for declared distributed stages."""
    from .job_resume import ToolResumeSpec, ResumeTask
    def inspect(job, config):
        plan_path = Path(job.run_directory) / "distribution-plan.json"
        if plan_path.is_symlink() or plan_path.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("Distribution plan exceeds safe resume inspection budget")
        plan = json.loads(plan_path.read_text())
        evidence = file_sha256(plan_path)
        return [ResumeTask(value["job_id"], f"Chunk {i + 1}", "reuse completed or retry stopped chunk",
                           evidence=evidence)
                for i, value in enumerate(plan["children"])]
    return ToolResumeSpec(inspect, lambda job, config: config, execution_graph=True)


def resolve_contract(workflow: Any, config: BaseConfig, *, tool: Any = None) -> tuple[Any, Any]:
    """Select only explicitly declared, applicable independent inputs."""
    from caddforge.plugins import get_tool
    if tool is None:
        tool = get_tool(workflow.section, workflow.tool_name)
    options = config.distribution
    matches = [c for c in getattr(tool.plugin, "split_contracts", ())
               if callable(c.prepare) and callable(c.collect)
               and (options.by is None or c.input_field == options.by)
               and getattr(config, c.input_field, None)]
    if len(matches) != 1:
        raise ValueError("Distribution requires exactly one applicable declared split contract")
    if options.submission == "array" and config.backend != "slurm":
        raise ValueError("Array submission requires the Slurm backend")
    return tool, matches[0]


def coordinator(workflow: Any, config: BaseConfig, job: Job) -> tuple[Any, BaseConfig]:
    """Adopt an already prepared identity as an internal one-stage chain."""
    from caddforge.pipeline.workflow import PipelineRunConfig, PipelineWorkflow
    from caddforge.pipeline.spec import PipelineSpec
    resolve_contract(workflow, config)
    original = config.model_dump(mode="json")
    original["run_directory"] = None
    original["export_results"] = False
    cfg = PipelineRunConfig(
        pipeline=PipelineSpec.model_validate({"name": job.metadata.get("job_name") or workflow.tool_name,
            "defaults": {"registry_path": str(config.registry_path)},
            "stages": [{"id": "calculate", "tool": f"{workflow.section}/{workflow.tool_name}", "config": original}]}),
        run_directory=job.run_directory, registry_path=config.registry_path,
        source_tool_id=f"{workflow.section}/{workflow.tool_name}", primary_stage="calculate",
        export_results=config.export_results, job_name=config.job_name)
    job.tool_name = "run"
    job.backend = "local"
    job.metadata.update(section="pipeline", job_kind="pipeline", source_tool_id=cfg.source_tool_id,
                        distribution_parent=True, child_job_ids=[], child_run_directories={},
                        results_export_include_children=True)
    persist_config(cfg, Path(job.run_directory))
    return PipelineWorkflow(cfg), cfg


@dataclass
class Collector:
    """Scientific collection runs in a worker, never during status refresh."""
    collect: object
    config: object
    children: list[Job]

    @reported_workflow(__name__)
    def __call__(self, job: Job, context: Any = None) -> Result:
        current_reporter().stage("collection", summary="Verifying and collecting committed chunk results")
        if context is None or not context.allocated_runtime:
            return self.collect(job, self.config, self.children)
        from .artifact_sync import publish_closed_tree
        root = Path(job.run_directory)
        work = context.scratch_subdir(f"collection_{job.id}")
        shadow = replace(job, run_directory=work, metadata={**job.metadata, "publication_root": str(root)})
        try:
            result = self.collect(shadow, self.config, self.children)
            current_reporter().stage("publication", summary="Publishing verified collected artifacts")
            report = publish_closed_tree(work / "results", root / "results")
            if not report.complete:
                raise OSError("Collected result publication remains incomplete")
            result.paths = {key: root / Path(path).relative_to(work) if Path(path).is_relative_to(work) else Path(path)
                            for key, path in result.paths.items()}
            context.request_scratch_cleanup()
            return result
        except BaseException:
            context.retain_scratch("Collected result publication did not complete")
            raise


def submit_distribution(workflow: Any, config: BaseConfig, job: Job, *, backend_options: Any = None,
                        local_async: bool = False, emit: Any = None) -> Job:
    """Prepare immutable chunks once, then delegate attempts to task_graph."""
    tool, contract = resolve_contract(workflow, config)
    reporter = current_reporter()
    if reporter is not None:
        reporter.stage("partition_preparation", summary="Preparing declared independent work items")
    root = Path(job.run_directory)
    plan_path = root / "distribution-plan.json"
    digest = config.model_dump(mode="json")
    fingerprints = {str(p): file_sha256(p) for p in iter_input_paths(config, tool.plugin.input_ports)}
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if (plan["config"] != digest or any(plan["inputs"].get(p) != value for p, value in fingerprints.items())
            or (not contract.retains_inputs and plan["inputs"] != fingerprints)):
            raise ValueError("Distribution configuration or input content changed; create a new job")
        if any(file_sha256(Path(p)) != value for p, value in plan["retained_inputs"].items()):
            raise ValueError("Retained distribution inputs changed")
        children = [Job.from_metadata_dict(value) for value in plan["children"]]
        configs = [tool.config_cls.model_validate(value) for value in plan["configs"]]
    else:
        configs, children = [], []
        try:
            for index, cfg in enumerate(contract.prepare(config, root / "chunks", config.distribution)):
                cfg.distribution = cfg.distribution.model_copy(update={"enabled": False})
                cfg.export_results = False
                cfg.run_directory = root / "tasks" / f"chunk_{index:05d}"
                child = prepare_workflow_job(tool.workflow_cls(cfg), cfg, backend_name=config.backend)
                configs.append(cfg)
                children.append(child)
                child.metadata["parent_job_id"] = job.id
                child.save_metadata(Path(child.run_directory) / "metadata.json")
                from .job_registry import record_job
                record_job(child, registry_path=config.registry_path)
                job.metadata.setdefault("child_job_ids", []).append(child.id)
                job.metadata.setdefault("child_run_directories", {})[child.id] = str(child.run_directory)
                job.save_metadata(root / "metadata.json")
                record_job(job, registry_path=config.registry_path)
            if not children:
                raise ValueError("Distribution produced no work items")
            atomic_write_json(plan_path, {"version": 1, "config": digest, "inputs": fingerprints,
                "retained_inputs": {str(p): file_sha256(p) for cfg in configs for p in iter_input_paths(cfg, tool.plugin.input_ports)},
                "children": [c.to_metadata_dict() for c in children],
                "configs": [c.model_dump(mode="json") for c in configs]})
        except Exception as error:
            from .lifecycle import persist_preparation_failure, JobPreparationError
            for child in children:
                persist_preparation_failure(child, error, registry_path=config.registry_path)
            persist_preparation_failure(job, error, registry_path=config.registry_path)
            raise JobPreparationError(job, error) from error
    tasks = [Task(child, cfg, tool.workflow_cls(cfg).run, input_ports=tool.plugin.input_ports)
             for child, cfg in zip(children, configs)]
    from .execution import load_result_for_job
    for child, cfg in zip(children, configs):
        previous = load_result_for_job(child)
        if previous is not None and previous.status.value == "COMPLETED":
            if contract.verify is None:
                raise ValueError("Tool must declare verification before completed chunks can be reused")
            contract.verify(child, cfg, previous)
    job.metadata["distribution_inputs_retained"] = contract.retains_inputs
    job.metadata["results_export_include_children"] = True
    finalizer = Task(job, config, Collector(contract.collect, config, children),
                     dependencies=tuple(children), require_success=False)
    options = config.distribution
    bulk = ({"max_concurrent": options.max_concurrent, "task_limit": options.array_task_limit}
            if config.backend == "slurm" and options.submission != "individual" else None)
    from .backends.slurm import SubmissionRejectedError
    try:
        return submit_task_graph(job, tasks, finalizer, backend_options=backend_options,
                                 local_async=local_async, emit=emit, bulk_options=bulk)
    except SubmissionRejectedError as error:
        from .lifecycle import persist_result
        from .job import JobStatus
        persist_result(job, Result(job.id, job.tool_name, JobStatus.FAILED,
                       extra={"submission_error": str(error)}), registry_path=config.registry_path)
        raise
