"""Verified scatter identities for detached pipeline coordinators."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from caddforge.core import Job, JobStatus, Result
from caddforge.core.artifacts import output_checksums
from caddforge.core.execution import (
    build_backend,
    load_result_for_job,
    reconcile_terminal_execution,
)
from caddforge.core.execution_state import ExecutionUncertainError, read_state
from caddforge.core.filesystem import file_sha256
from caddforge.core.job_registry import get_job
from caddforge.core.job_resume import ResumeTask


def digest(value: Any) -> str:
    """Fingerprint a normalized journal entry."""
    return hashlib.sha256(json.dumps(value, default=str, sort_keys=True).encode()).hexdigest()


def hashes(value: Any) -> dict[str, str]:
    """Hash split files and collection members, including nested path entries."""
    if isinstance(value, dict):
        return hashes(list(value.values()))
    if isinstance(value, (list, tuple)):
        return {key: sha for item in value for key, sha in hashes(item).items()}
    if isinstance(value, Path) and value.is_file():
        return {str(value): file_sha256(value)}
    return {}


def verify(files: dict[str, str]) -> None:
    """Reject missing or edited artifacts before reuse."""
    for path, expected in files.items():
        if not Path(path).is_file() or file_sha256(Path(path)) != expected:
            raise ValueError("Recorded scatter input or output changed")


def owned_child(parent: Job, stage: str, index: int, entry: dict, registry: Path) -> Job:
    """Match all ownership declarations before considering reuse or retry."""
    key = entry.get("job_id")
    child = get_job(key, registry_path=registry) if key else None
    if child is None or not child.run_directory:
        raise ExecutionUncertainError("Scatter acknowledgement is unavailable")
    expected = Path(parent.run_directory) / "stages" / stage / f"shard_{index:05d}"
    if (
        child.metadata.get("parent_job_id") != parent.id
        or child.metadata.get("stage_id") != stage
        or child.metadata.get("shard_index") != index
        or child.id not in parent.metadata.get("child_job_ids", [])
        or Path(child.run_directory).resolve() != expected.resolve()
        or not expected.resolve().is_relative_to(Path(parent.run_directory).resolve())
    ):
        raise ValueError("Cannot verify scatter ownership")
    return child


def action(child: Job, config: Any) -> str:
    """Distinguish a live acknowledged worker from a stopped or unknown attempt."""
    state = read_state(child)
    backend = build_backend(child.backend, config)
    if child.status in (JobStatus.PENDING, JobStatus.RUNNING):
        if backend.restore_handle(child) is None:
            raise ExecutionUncertainError("Scatter has no acknowledged backend handle")
        return "monitor existing shard"
    if child.status == JobStatus.COMPLETED:
        result = load_result_for_job(child)
        if result is None or result.job_id != child.id or result.status != JobStatus.COMPLETED:
            raise ValueError("Missing committed scatter result")
        return "reuse verified shard"
    if (
        child.status not in (JobStatus.FAILED, JobStatus.CANCELLED)
        or state.get("phase") not in ("terminal", "cancelled", "rejected")
        or not (
            state.get("confirmed_absent")
            or state.get("stop_verification")
            or reconcile_terminal_execution(child, backend) is True
        )
    ):
        raise ExecutionUncertainError("Unconfirmed scatter termination")
    return "retry stopped shard"


def result_evidence(child: Job, result: Result) -> dict[str, str]:
    """Retain canonical result and output checksums independently of producer metadata."""
    if result.job_id != child.id or result.status != JobStatus.COMPLETED:
        raise ValueError("Unverified scatter result")
    paths = output_checksums(result.paths, child.metadata.get("verify_output_collections", {}))
    if result.extra.get("committed_outputs") != paths:
        raise ValueError("Committed scatter output changed or lacks worker evidence")
    for key, expected in result.extra.get("artifact_sha256", {}).items():
        if paths.get(str(result.paths[key])) != expected:
            raise ValueError("Committed scatter output changed")
    return paths


def inspect_shards(parent: Job, stage: str, record: dict, config: Any) -> list[ResumeTask]:
    """Review the exact shard journal without reading bulk artifact contents."""
    tasks = []
    for index, entry in record["shards"].items():
        try:
            child = owned_child(parent, stage, int(index), entry, config.registry_path)
            decision = action(child, config)
        except (ExecutionUncertainError, ValueError, OSError) as exc:
            tasks.append(ResumeTask(parent.id, stage, "blocked", blockers=(str(exc),)))
        else:
            tasks.append(ResumeTask(child.id, stage, decision, evidence=digest(entry)))
    return tasks


def verify_declarations(parent: Job, stage: str, record: dict) -> None:
    """Never repopulate a previously submitted slot from an incomplete journal."""
    root = Path(parent.run_directory) / "stages" / stage
    entries = record.get("shards", {})
    known = {entry.get("job_id") for entry in entries.values()}
    for key, directory in parent.metadata.get("child_run_directories", {}).items():
        if Path(directory).parent == root and key not in known:
            raise ExecutionUncertainError("Scatter declaration missing from journal")
    if root.exists():
        for path in root.glob("shard_*"):
            index = path.name.removeprefix("shard_")
            if index.isdigit() and str(int(index)) not in entries and any(path.iterdir()):
                raise ExecutionUncertainError("Scatter attempt exists without acknowledgement")


def collections(stage: Any, plugin: Any) -> dict[str, str]:
    """Use explicit output mappings when present, otherwise the plugin ports."""
    if stage.outputs:
        return {
            str(spec.get("path") or spec.get("result_path_key") or alias): spec[
                "path_collection_column"
            ]
            for alias, spec in stage.outputs.items()
            if isinstance(spec, dict) and spec.get("path_collection_column")
        }
    return {
        p.result_path_key: p.path_collection_column
        for p in getattr(plugin, "output_ports", ())
        if p.path_collection_column
    }
