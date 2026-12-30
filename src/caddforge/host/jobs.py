"""Durable reviewed submissions and bounded, scoped job access."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from caddforge.config import BaseConfig
from caddforge.core.execution import load_result_for_job, submit_workflow
from caddforge.core.execution_state import TERMINAL, submission_lock
from caddforge.core.filesystem import atomic_write_json, file_sha256
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_control import cancel_workflow_job
from caddforge.core.job_registry import get_job
from caddforge.core.lifecycle import JobPreparationError
from caddforge.core.status_refresh import refresh_job_status

from . import monitor
from .assets import Assets, ProtocolError, page, result_location, token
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


def _intent(root: Path, params: dict[str, Any]) -> Path:
    if params.keys() != {"review", "fingerprint", "key"} or not all(
        isinstance(params[k], str) and params[k] for k in ("review", "fingerprint")
    ):
        raise ProtocolError("invalid_submission")
    if not isinstance(params["key"], str) or not 1 <= len(params["key"]) <= 128:
        raise ProtocolError("invalid_key")
    return root / "intents" / fingerprint(params["key"]) / "intent.json"


def _recorded(path: Path, params: dict[str, Any]) -> dict[str, Any] | None:
    try:
        intent = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise ProtocolError("submission_uncertain") from error
    if not isinstance(intent, dict) or not isinstance(intent.get("request"), dict):
        raise ProtocolError("submission_uncertain")
    if intent["request"] != params:
        raise ProtocolError("key_conflict")
    if (
        not isinstance(intent.get("job_id"), str)
        or not intent["job_id"]
        or intent.get("phase") not in ("prepared", "preparation_failed", "submitted")
    ):
        raise ProtocolError("submission_uncertain")
    return {"job": intent["job_id"], "phase": intent["phase"]}


def lookup(root: Path, params: dict[str, Any]) -> dict[str, Any]:
    """Observe an exact durable request without submitting, reserving or running callbacks."""
    path = _intent(root, params)
    try:
        with submission_lock(path.parent, observe_only=True):
            result = _recorded(path, params)
    except FileNotFoundError:
        if _recorded(path, params) is not None:
            raise ProtocolError("submission_uncertain")
        result = None
    except OSError as exc:
        raise ProtocolError("submission_uncertain") from exc
    token(params["review"])
    if not re.fullmatch(r"[0-9a-f]{64}", params["fingerprint"]):
        raise ProtocolError("invalid_submission")
    if result:
        job = get_job(result["job"], registry_path=root / "registry.sqlite")
        if job and job.metadata.get("host_compute"):
            state = monitor.scheduler_state(root, job)
            result.update(state)
            if state["scheduler_id"]:
                result["phase"] = "submitted"
    return result or {"phase": "unobserved"}


def submit(root: Path, params: dict[str, Any], features: frozenset[str]) -> dict[str, Any]:
    """Serialize each durable identity. Never retry an uncertain backend call."""
    path = _intent(root, params)
    with submission_lock(path.parent):
        previous = _recorded(path, params)
        if previous is not None:
            return previous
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
                if "graph" in draft.snapshot:
                    job.metadata["host_stages"] = {
                        k: {
                            "compute": v["compute"],
                            "settings": v["settings"],
                            "inputs": v["inputs"],
                        }
                        for k, v in draft.snapshot["stages"].items()
                    }
                job.metadata["host_review"] = params["review"]
                if callable(getattr(draft.tool.plugin, "publish_host_results", None)):
                    job.metadata["host_projection"] = True
                    job.metadata["host_preparation"] = draft.snapshot["readiness"].get(
                        "producer", {}
                    )
                    job.metadata["host_sources"] = {
                        name: [entry["asset"].get("producer") for entry in entries]
                        for name, entries in draft.snapshot["inputs"].items()
                        if entries and "asset" in entries[0]
                    }
                if "descriptor" in draft.snapshot:
                    job.metadata["host_outputs"] = [
                        p["result_path_key"]
                        for p in draft.snapshot["descriptor"]["outputs"]
                        if p["result_path_key"] != "result_record"
                    ]
                if draft.config.backend == "slurm":
                    job.metadata["host_compute"] = draft.snapshot["compute"]
                job.metadata["section"] = draft.tool.section
                # Preserve the reviewed digests across asynchronous worker dispatch.
                job.metadata["host_input_sha256"] = {
                    name: [entry["asset"]["sha256"] for entry in entries]
                    for name, entries in draft.snapshot["inputs"].items()
                    if entries and "asset" in entries[0]
                }
                if draft.provider is not None:
                    draft.provider.prepared(draft.config, job, draft.snapshot["workbench"])

            def committed(job: Job) -> None:
                intent.update(job_id=job.id, phase="prepared")
                atomic_write_json(path, intent)

            try:
                job = submit_workflow(
                    workflow,
                    draft.config,
                    backend_name=draft.config.backend,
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
    members = result.extra.get("host_members", {})
    declared |= {k for k, v in members.items() if v["port"] in declared}
    entries.extend(("artifact", name) for name in sorted(declared.intersection(result.paths)))
    rows = []
    directory = Path(job.run_directory).resolve()
    for kind, name in entries[offset : offset + limit]:
        if kind == "metric":
            rows.append({"kind": kind, "name": name, "value": result.metrics[name]})
            continue
        source = (directory / result.paths[name]).resolve()
        member = members.get(name, {})
        row = {"kind": kind, "name": name, "available": False}
        if member:
            row["member"] = member
        if directory in source.parents and source.is_file():
            expected = result.extra.get("host_sha256", {}).get(name)
            if name != "result_record" and "host_sha256" in result.extra and (not expected or file_sha256(source) != expected):
                raise ProtocolError("stale_result")
            attempt = result.extra.get("execution_attempt")
            location = result_location(root, job.id, attempt, name)
            with submission_lock(location):
                record = location / "asset.json"
                if not record.exists():
                    digest = expected or file_sha256(source)
                    producer = None
                    hashes = {
                        **result.extra.get("host_sha256", {}),
                        **result.extra.get("retained_sha256", {}),
                    }
                    if (
                        job.status == result.status == JobStatus.COMPLETED
                        and descriptor["id"] == f"{job.metadata.get('section')}/{job.tool_name}"
                        and result.tool_name == job.tool_name
                        and isinstance(hashes, dict)
                        and name in hashes
                        and any(
                            port["result_path_key"] == member.get("port", name)
                            and (port.get("semantics") or {}).get("reusable") is True
                            for port in descriptor["outputs"]
                        )
                    ):
                        if hashes[name] != digest:
                            raise ProtocolError("stale_result")
                        producer = {
                            "tool": descriptor["id"],
                            "attempt": attempt,
                            "job": job.id,
                            "result_path_key": name,
                            "sha256": digest,
                            **({"member": member} if member else {}),
                        }
                    asset = Assets(root).publish(source, source.suffix, digest, producer=producer)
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
    job = get_job(key, registry_path=registry)
    if (
        not job
        or not job.metadata.get("host_review")
        or not Path(job.run_directory).resolve().is_relative_to(root / "runs")
    ):
        raise ProtocolError("unknown_job")
    job = refresh_job_status(job, registry_path=registry, allow_legacy_finalizer=False)
    if method.startswith("pipeline.") or (method == "results" and job.metadata.get("host_stages")):
        from .graphs import action

        return action(root, job, method, params)
    state = {}
    if job.metadata.get("host_compute") and method in ("status", "cancel"):
        state = monitor.scheduler_state(root, job, cancel=method == "cancel")
        if method == "cancel":
            job = refresh_job_status(job, registry_path=registry, allow_legacy_finalizer=False)
            confirmation = monitor.scheduler_state(root, job)
            if state["uncertain"] and confirmation["pin"] == "held":
                confirmation["uncertain"] = True
                confirmation["cancel_confirmed"] = False
            state = confirmation
    elif method == "cancel" and job.status not in TERMINAL:
        cancel_workflow_job(job, BaseConfig(registry_path=registry))
    if method == "results":
        return _results(root, job, params)
    if method == "logs":
        return monitor.logs(root, job, params)
    return {
        **monitor.status(root, job, params),
        **state,
        "recovery": []
        if job.status in TERMINAL
        else [{"method": "submit", "requires": "identical_request"}],
    }
