"""Registry-scoped family observations and resumable byte streams."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from caddforge.core.execution_state import TERMINAL
from caddforge.core.job import Job
from caddforge.core.job_logs import iter_job_log_sources
from caddforge.core.job_registry import get_job_tree
from caddforge.core.reporting import read_progress, utc_now
from caddforge.core.status_refresh import refresh_job_status

from .assets import ProtocolError, page
from .catalog import fingerprint


def family(root: Path, parent: Job) -> list[Job]:
    """Only traverse registered, owned descendants inside the workspace."""
    jobs = get_job_tree(parent.id, registry_path=root / "registry.sqlite")
    children = sorted((j for j in jobs if j.id != parent.id), key=lambda j: j.id)
    if any(not Path(j.run_directory).resolve().is_relative_to(root / "runs") for j in children):
        raise ProtocolError("invalid_job_root")
    return [parent, *children]


def observation(job: Job) -> dict[str, Any]:
    """Keep activity and execution outcome independent."""
    record = read_progress(job) or {}
    heartbeat = None if record.get("legacy") else record.get("updated_at")
    return dict(
        job=job.id,
        parent=job.metadata.get("parent_job_id"),
        status=job.status.value,
        attempt=job.metadata.get("attempt_id"),
        stage=record.get("stage"),
        pipeline_stage=job.metadata.get("stage_id"),
        observed_at=utc_now(),
        heartbeat=heartbeat,
        telemetry="unavailable" if not heartbeat else "stale" if record.get("stale") else "current",
        terminal_reason=(job.metadata.get("failure_reason") or job.status.value)
        if job.status in TERMINAL
        else None,
        scheduler_id=job.metadata.get("slurm_job_id"),
        uncertain=bool(job.metadata.get("execution_uncertain")),
    )


def status(root: Path, job: Job, params: dict[str, Any]) -> dict[str, Any]:
    offset, limit = page(params)
    children = family(root, job)[1:]
    return {
        **observation(job),
        "child_count": len(children),
        "children": [
            observation(
                refresh_job_status(
                    child, registry_path=root / "registry.sqlite", allow_legacy_finalizer=False
                )
            )
            for child in children[offset : offset + limit]
        ],
    }


def logs(root: Path, job: Job, params: dict[str, Any]) -> dict[str, Any]:
    """Follow a specific source across reordered declarations and copy-back snapshots."""
    offset, limit = page(params, 65536)
    sources = list(iter_job_log_sources(job))
    owners = sorted(family(root, job), key=lambda j: len(Path(j.run_directory).parts), reverse=True)
    keys = [fingerprint([str(root), job.id, str(s.path)]) for s in sources]
    index = params.get("source", 0)
    cursor = params.get("cursor")
    if cursor is not None:
        if not isinstance(cursor, dict) or cursor.get("stream") not in keys:
            raise ProtocolError("invalid_cursor")
        index = keys.index(cursor["stream"])
        offset, _ = page(cursor)
    if type(index) is not int or not 0 <= index < len(sources):
        raise ProtocolError("invalid_log")
    source = sources[index]
    owner = next(
        (j for j in owners if Path(j.run_directory).resolve() in source.path.parents), None
    )
    if owner is None or source.path.resolve() != source.path:
        raise ProtocolError("invalid_log")
    data = b""
    rotated = False
    anchor = None
    if source.path.is_file():
        with source.path.open("rb") as stream:

            def boundary(position: int) -> str:
                stream.seek(max(0, position - 256))
                return hashlib.sha256(stream.read(min(position, 256))).hexdigest()

            if cursor and (
                offset > os.fstat(stream.fileno()).st_size
                or cursor.get("attempt") != owner.metadata.get("attempt_id")
                or offset
                and cursor.get("anchor") != boundary(offset)
            ):
                offset = 0
                rotated = True
            stream.seek(offset)
            data = stream.read(limit)
            anchor = boundary(offset + len(data))
    elif cursor:
        anchor = cursor.get("anchor")
    end = offset + len(data)
    return dict(
        source=index,
        label=source.label,
        count=len(sources),
        job=owner.id,
        text=data.decode(errors="replace"),
        next=end,
        rotated=rotated,
        cursor=dict(
            stream=keys[index], offset=end, anchor=anchor, attempt=owner.metadata.get("attempt_id")
        ),
    )


def scheduler_state(root: Path, job: Job, *, cancel: bool = False) -> dict[str, Any]:
    """A successful scancel is a request. Retain evidence until the whole family stops."""
    import json
    import subprocess

    from caddforge.core.backends.slurm import SlurmBackend
    from caddforge.core.execution_state import submission_lock
    from caddforge.core.filesystem import atomic_write_json

    registry = root / "registry.sqlite"
    backend = SlurmBackend(registry_path=registry)
    directory = Path(job.run_directory)
    if cancel and job.metadata.get("job_kind") == "pipeline":
        with submission_lock(directory, lock_name=".pipeline.lock"):
            atomic_write_json(directory / "pipeline-cancelled.json", {"job_id": job.id})
    uncertain = False
    active = False
    members = family(root, job)
    observations = (
        backend.observe_statuses(members)
        if len(members) > 1
        else {job.id: backend.observe_status(job)}
    )
    for child in members:
        observed = observations.get(child.id)
        if observed is None:
            uncertain = True
        elif observed not in TERMINAL:
            active = True
            if cancel:
                try:
                    backend.cancel(backend.restore_handle(child), persist=False)
                except (OSError, RuntimeError, subprocess.TimeoutExpired):
                    uncertain = True
    if not set(job.metadata.get("child_job_ids", [])).issubset({j.id for j in members}):
        uncertain = True
    probe = directory / f"worker-readiness-{job.metadata.get('attempt_id')}.json"
    return dict(
        uncertain=uncertain,
        scheduler_id=job.metadata.get("slurm_job_id"),
        pin="held" if active or uncertain else "retirable",
        worker=json.loads(probe.read_text()) if probe.exists() else None,
    )
