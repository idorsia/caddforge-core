"""Durable reviewed submissions and bounded, scoped job access."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from caddforge.config import BaseConfig
from caddforge.core.execution import load_result_for_job, submit_workflow
from caddforge.core.execution_state import TERMINAL, submission_lock
from caddforge.core.filesystem import atomic_write_json, file_sha256
from caddforge.core.job import Job
from caddforge.core.job_control import cancel_workflow_job
from caddforge.core.job_logs import iter_job_log_sources
from caddforge.core.lifecycle import JobPreparationError
from caddforge.core.status_refresh import get_refreshed_job

from .assets import Assets, ProtocolError, page, token
from .catalog import fingerprint
from .editors import reviewed


def review(root: Path, params: dict[str, Any], features: frozenset[str]) -> dict[str, Any]:
    """Persist the exact normalized descriptor, bindings and environment reviewed."""
    with reviewed(root, params, features) as draft:
        key = uuid4().hex
        digest = fingerprint(draft.snapshot)
        atomic_write_json(
            root / "reviews" / f"{key}.json",
            {"draft": params, "fingerprint": digest, "snapshot": draft.snapshot},
        )
        return {"review": key, "fingerprint": digest, "snapshot": draft.snapshot}


def submit(root: Path, params: dict[str, Any], features: frozenset[str]) -> dict[str, Any]:
    """Serialize each durable identity. Never retry an uncertain backend call."""
    if params.keys() != {"review", "fingerprint", "key"}:
        raise ProtocolError("invalid_submission")
    key = params["key"]
    if not isinstance(key, str) or not 1 <= len(key) <= 128:
        raise ProtocolError("invalid_key")
    directory = root / "intents" / fingerprint(key)
    path = directory / "intent.json"
    with submission_lock(directory):
        if path.exists():
            intent = json.loads(path.read_text())
            if intent["request"] != params:
                raise ProtocolError("key_conflict")
            if "job_id" not in intent:
                raise ProtocolError("submission_uncertain")
            return {"job": intent["job_id"], "phase": intent["phase"]}
        source = root / "reviews" / f"{token(params['review'])}.json"
        if not source.is_file():
            raise ProtocolError("unknown_review")
        record = json.loads(source.read_text())
        with reviewed(root, record["draft"], features) as draft:
            if (
                record["fingerprint"] != params["fingerprint"]
                or fingerprint(draft.snapshot) != record["fingerprint"]
            ):
                raise ProtocolError("stale_review")
            workflow = draft.tool.workflow_cls(draft.config)
            intent = {"request": params, "phase": "preparing"}
            atomic_write_json(path, intent)

            def prepared(job: Job) -> None:
                if not Path(job.run_directory).resolve().is_relative_to(root / "runs"):
                    raise ProtocolError("invalid_job_root")
                job.metadata["host_review"] = params["review"]
                job.metadata["section"] = draft.tool.section
                if draft.provider is not None:
                    draft.provider.prepared(draft.config, job, draft.snapshot["workbench"])

            def committed(job: Job) -> None:
                intent.update(job_id=job.id, phase="prepared")
                atomic_write_json(path, intent)

            try:
                job = submit_workflow(
                    workflow,
                    draft.config,
                    backend_name="local",
                    runs_root=root / "runs",
                    registry_path=root / "registry.sqlite",
                    submission_cwd=root,
                    local_async=True,
                    prepared_job_callback=prepared,
                    prepared_job_committed=committed,
                    input_ports=getattr(draft.tool.plugin, "input_ports", ()),
                )
            except JobPreparationError as exc:
                intent.update(phase="preparation_failed", job_id=exc.job.id)
                atomic_write_json(path, intent)
                return {"job": exc.job.id, "phase": intent["phase"]}
            except Exception as exc:
                raise ProtocolError("submission_uncertain") from exc
            intent.update(phase="submitted")
            try:
                atomic_write_json(path, intent)
            except OSError as exc:
                raise ProtocolError("submission_uncertain") from exc
            return {"job": job.id, "phase": intent["phase"]}


def _results(root: Path, job: Job, params: dict[str, Any]) -> dict[str, Any]:
    result = load_result_for_job(job)
    if result is None or result.job_id != job.id or result.status not in TERMINAL:
        raise ProtocolError("no_committed_result")
    key = token(job.metadata["host_review"])
    snapshot = json.loads((root / "reviews" / f"{key}.json").read_text())["snapshot"]
    descriptor = snapshot["descriptor"]
    if descriptor["blockers"]["results"] or descriptor["spec"]["results"]["required"]:
        raise ProtocolError("result_integration_blocked")
    offset, limit = page(params)
    entries = [("metric", name) for name in sorted(result.metrics)]
    declared = {port["result_path_key"] for port in snapshot["descriptor"]["outputs"]}
    entries.extend(("artifact", name) for name in sorted(declared.intersection(result.paths)))
    rows = []
    directory = Path(job.run_directory).resolve()
    for kind, name in entries[offset : offset + limit]:
        if kind == "metric":
            rows.append({"kind": kind, "name": name, "value": result.metrics[name]})
            continue
        source = (directory / result.paths[name]).resolve()
        row = {"kind": kind, "name": name, "available": False}
        if directory in source.parents and source.is_file():
            location = (
                root
                / "results"
                / fingerprint([job.id, result.extra.get("execution_attempt"), name])
            )
            with submission_lock(location):
                record = location / "asset.json"
                if not record.exists():
                    asset = Assets(root).publish(source, source.suffix, file_sha256(source))
                    atomic_write_json(record, asset)
                row.update(available=True, asset=json.loads(record.read_text()))
        rows.append(row)
    return {
        "rows": rows,
        "total": len(entries),
        "snapshot": snapshot,
        "status": result.status.value,
    }


def job_action(root: Path, method: str, params: dict[str, Any]) -> dict[str, Any]:
    """Resolve only jobs originating in this workspace's private registry."""
    key = params.get("job")
    if not isinstance(key, str) or not key:
        raise ProtocolError("invalid_job")
    registry = root / "registry.sqlite"
    job = get_refreshed_job(key, registry_path=registry)
    if (
        not job
        or not job.metadata.get("host_review")
        or not Path(job.run_directory).resolve().is_relative_to(root / "runs")
    ):
        raise ProtocolError("unknown_job")
    if method == "cancel" and job.status not in TERMINAL:
        cancel_workflow_job(job, BaseConfig(registry_path=registry))
    if method == "results":
        return _results(root, job, params)
    if method == "logs":
        offset, limit = page(params, 65536)
        sources = list(iter_job_log_sources(job))
        index = params.get("source", 0)
        if type(index) is not int or not 0 <= index < len(sources):
            raise ProtocolError("invalid_log")
        source = sources[index]
        if not source.path.is_relative_to(root / "runs"):
            raise ProtocolError("invalid_log")
        data = b""
        if source.path.is_file():
            with source.path.open("rb") as stream:
                stream.seek(offset)
                data = stream.read(limit)
        return {
            "source": index,
            "label": source.label,
            "count": len(sources),
            "text": data.decode(errors="replace"),
            "next": offset + len(data),
        }
    return {
        "job": job.id,
        "status": job.status.value,
        "recovery": []
        if job.status in TERMINAL
        else [{"method": "submit", "requires": "identical_request"}],
    }
