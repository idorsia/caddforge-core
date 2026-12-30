"""Compile the narrow Host graph grammar to the shared durable coordinator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from caddforge.core.execution import load_result_for_job
from caddforge.core.execution_state import submission_lock
from caddforge.core.filesystem import atomic_write_json, file_sha256
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_resume import plan_job_resume, resume_recorded_job
from caddforge.pipeline.workflow import PipelineRunConfig
from caddforge.plugins import get_tool

from .assets import Assets, ProtocolError, page, result_location
from .drafts import Draft, prepare
from .monitor import family


class Stage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]{0,63}$")
    tool: str
    descriptor: str
    settings: dict[str, Any] = {}
    inputs: dict[str, list[str]] = {}
    links: dict[str, str] = {}
    outputs: list[str] = Field(min_length=1)


class Graph(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1]
    stages: list[Stage] = Field(min_length=1, max_length=64)
    compute: Any = "local"


def compile_graph(root: Path, params: dict[str, Any], features: frozenset[str]) -> Draft:
    """Only accept declared file edges to already reviewed stages."""
    graph = Graph.model_validate(params)
    outputs = {}
    stages = []
    reviews = {}
    for stage in graph.stages:
        if (
            stage.id in reviews
            or stage.inputs.keys() & stage.links.keys()
            or set(stage.links.values()) - outputs.keys()
        ):
            raise ProtocolError("invalid_graph")
        request = stage.model_dump(include={"tool", "descriptor", "settings", "inputs"})
        request["compute"] = graph.compute
        draft = prepare(
            root,
            request,
            features,
            execute=True,
            deferred={k: outputs[v] for k, v in stage.links.items()},
        )
        descriptor = draft.snapshot["descriptor"]
        plugin = draft.tool.plugin
        if (
            draft.provider
            or callable(getattr(plugin, "publish_host_results", None))
            or descriptor["spec"]["setup"]["required"]
            or descriptor["blockers"]["results"]
            or descriptor["spec"]["retained_inputs"]
            or descriptor["spec"]["results"]["required"]
        ):
            raise ProtocolError("unsupported_stage")
        config = draft.config.model_dump(mode="json")
        ports = {p.name: p.config_field for p in plugin.input_ports}
        for port in descriptor["inputs"]:
            name = port["name"]
            if ports.get(name) != port["config_field"] or port["semantics"]["binding"] != "file":
                raise ProtocolError("unsupported_stage_binding")
            if name in stage.links:
                config.pop(ports[name])
        projected = {}
        for port in descriptor["outputs"]:
            name = port["name"]
            if name in stage.outputs:
                if port["kind"] == "directory" or port.get("path_collection_column") or "." in name:
                    raise ProtocolError("unsupported_output")
                outputs[stage.id + "." + name] = port
                projected[name] = {"path": port["result_path_key"], "kind": port["kind"]}
        if len(projected) != len(stage.outputs):
            raise ProtocolError("invalid_projection")
        reviews[stage.id] = draft.snapshot
        stages.append(
            dict(id=stage.id, tool=stage.tool, config=config, inputs=stage.links, outputs=projected)
        )
    base = draft.config.model_dump(
        include=set(PipelineRunConfig.model_fields) & set(type(draft.config).model_fields)
    )
    base = {
        k: v
        for k, v in base.items()
        if k.startswith("slurm_") or k in ("registry_path", "job_name", "backend", "sbatch_options")
    }
    compute = {k: v for k, v in base.items() if k.startswith("slurm_") or k == "sbatch_options"}
    cfg = PipelineRunConfig(
        **base,
        pipeline=dict(stages=stages, orchestration=dict(compute=compute)),
        poll_interval_seconds=1,
    )
    return Draft(
        get_tool("pipeline", "run"),
        cfg,
        dict(
            graph=graph.model_dump(mode="json"),
            stages=reviews,
            compute=draft.snapshot["compute"],
            inputs={},
        ),
        None,
    )


def action(root: Path, job: Job, method: str, params: dict[str, Any]) -> dict[str, Any]:
    if not job.metadata.get("host_stages"):
        raise ProtocolError("not_host_pipeline")
    paths = dict(registry_path=root / "registry.sqlite", runs_root=root / "runs")
    if method == "pipeline.plan_resume":
        plan = plan_job_resume(job, **paths)
        return dict(
            job=job.id,
            eligible=plan.eligible,
            fingerprint=plan.fingerprint,
            tasks=[dict(job=t.job_id, action=t.action) for t in plan.tasks],
            blocked=len(plan.blockers),
        )
    if method == "pipeline.resume":
        if not all(
            isinstance(params.get(k), str) and 16 <= len(params[k]) <= 128
            for k in ("key", "fingerprint")
        ):
            raise ProtocolError("invalid_submission")
        resumed = resume_recorded_job(
            job, **paths, idempotency_key=params["key"], expected_fingerprint=params["fingerprint"]
        )
        return dict(job=resumed.id, status=resumed.status.value)
    directory = Path(job.run_directory)
    path = directory / "pipeline-stages.json"
    ledger = json.loads(path.read_text()) if path.exists() else {}
    children = {j.id: j for j in family(root, job)[1:]}
    offset, limit = page(params)
    rows = []
    snapshot = json.loads((root / "reviews" / (job.metadata["host_review"] + ".json")).read_text())[
        "snapshot"
    ]
    for stage in snapshot["graph"]["stages"]:
        entry = ledger.get(stage["id"], {})
        row = dict(
            stage=stage["id"],
            job=entry.get("job_id"),
            phase=entry.get("phase", "pending"),
            links=stage["links"],
            outputs={},
        )
        rows.append(row)
        if entry.get("phase") != "completed" or not offset < len(rows) <= offset + limit:
            continue
        child = children.get(entry["job_id"])
        if (
            not child
            or child.metadata.get("stage_id") != stage["id"]
            or child.metadata.get("parent_job_id") != job.id
        ):
            raise ProtocolError("invalid_stage_owner")
        result = load_result_for_job(child)
        if not result or result.status != JobStatus.COMPLETED or result.job_id != child.id:
            raise ProtocolError("no_committed_result")
        for port in snapshot["stages"][stage["id"]]["descriptor"]["outputs"]:
            if port["name"] not in stage["outputs"]:
                continue
            key = port["result_path_key"]
            source = Path(result.paths[key]).resolve()
            if Path(child.run_directory).resolve() not in source.parents or entry[
                "bound_sha256"
            ].get(str(source)) != file_sha256(source):
                raise ProtocolError("stale_result")
            location = result_location(root, child.id, result.extra.get("execution_attempt"), key)
            with submission_lock(location):
                record = location / "asset.json"
                if not record.exists():
                    atomic_write_json(
                        record,
                        Assets(root).publish(
                            source, source.suffix, entry["bound_sha256"][str(source)]
                        ),
                    )
                row["outputs"][port["name"]] = json.loads(record.read_text())
    return dict(job=job.id, total=len(rows), rows=rows[offset : offset + limit])
