"""Declared source-job provenance, independent of execution and file ownership."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .execution_state import read_state, submission_lock
from .job import Job, JobStatus
from .job_registry import get_job, record_job

_TERMINAL = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}
_RECORD_LIMIT = 8 * 1024 * 1024


def merge_source_job_ids(*groups: Any) -> list[str]:
    """Validate and deduplicate explicit IDs without inferring execution parents."""
    result: dict[str, None] = {}
    for group in groups:
        if group is None:
            continue
        if not isinstance(group, list) or len(group) > 2000:
            raise ValueError("Source provenance must be a bounded list of job IDs")
        for identifier in group:
            if not isinstance(identifier, str) or not identifier.strip() or len(identifier) > 256:
                raise ValueError("Source provenance contains an invalid job ID")
            result[identifier] = None
    if len(result) > 2000:
        raise ValueError("Too many source job IDs")
    return list(result)


def _mapping(path: Path) -> dict[str, Any]:
    if path.is_symlink() or path.stat().st_size > _RECORD_LIMIT:
        raise ValueError("Invalid provenance record")
    if path.suffix == ".json":
        data = json.loads(path.read_text())
    else:
        import yaml

        data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Provenance record must be a mapping")
    return data


def restore_recorded_source_job_ids(job: Job, *, registry_path: Path) -> bool:
    """Repair missing terminal metadata from explicit recorded config declarations.

    Called by bounded controller maintenance, never by scientific workers or result
    adapters. Only metadata changes; scientific configs and results remain untouched.
    """
    if job.status not in _TERMINAL or job.metadata.get("source_job_ids") or not job.run_directory:
        return False
    root = Path(job.run_directory).resolve()
    with submission_lock(root, lock_name=".maintenance.lock"), submission_lock(root):
        current = get_job(job.id, registry_path=registry_path)
        if (
            current is None
            or current.status not in _TERMINAL
            or current.metadata.get("source_job_ids")
        ):
            return False
        if (
            Path(current.run_directory).resolve() != root
            or (root / "maintenance_cancelled.json").exists()
        ):
            return False
        state = read_state(current)
        if state and state.get("phase") not in {"terminal", "cancelled"}:
            return False
        recorded = Job.from_metadata_dict(_mapping(root / "metadata.json"))
        if (
            recorded.id != current.id
            or Path(recorded.run_directory).resolve() != root
            or recorded.status != current.status
            or recorded.metadata.get("attempt_id") != current.metadata.get("attempt_id")
        ):
            return False
        config_path = next(
            (
                root / name
                for name in ("config.json", "config.yaml", "config.yml")
                if (root / name).is_file()
            ),
            None,
        )
        if config_path is None:
            return False
        config = _mapping(config_path)
        groups = [recorded.metadata.get("source_job_ids"), config.get("source_job_ids")]
        # Multisource analysis configs may declare provenance on each exact source.
        sources = config.get("sources", [])
        if isinstance(sources, list):
            groups.append(
                [
                    source["source_job_id"]
                    for source in sources
                    if isinstance(source, dict) and source.get("source_job_id")
                ]
            )
        identifiers = merge_source_job_ids(*groups)
        if not identifiers:
            return False
        recorded.metadata["source_job_ids"] = identifiers
        recorded.save_metadata(root / "metadata.json")
        record_job(recorded, registry_path)
        job.metadata["source_job_ids"] = identifiers
        return True
