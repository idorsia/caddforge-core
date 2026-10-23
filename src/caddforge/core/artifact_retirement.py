"""Crash-safe retirement of immutable artifacts replaced by verified archives.

Scientific plugins declare owned files and replacement authorities. Core controls
verification, the durable commit point and idempotent, hash-guarded deletion.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .execution_state import submission_lock
from .filesystem import atomic_write_json, file_sha256

RECORD = "artifact_retirement.json"


def _path(root: Path, name: str) -> Path:
    path = root / name
    if (
        Path(name).is_absolute()
        or ".." in Path(name).parts
        or not path.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Retirement path escapes owned directory")
    if path.is_symlink():
        raise ValueError("Cannot retire symbolic links")
    return path


def read_retirement(root: Path) -> dict[str, Any]:
    """Read an existing intent without changing it."""
    path = root / RECORD
    if not path.exists():
        return {}
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or value.get("version") != 1:
        raise ValueError("Unsupported artifact retirement record")
    for key in ("files", "replacements"):
        entries = value.get(key)
        if not isinstance(entries, dict) or not entries:
            raise ValueError("Invalid retirement inventory")
        for name, digest in entries.items():
            if not isinstance(name, str) or not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("Invalid retirement identity/checksum")
            _path(root, name)
    if not set(value.get("remaining", [])) <= set(value["files"]):
        raise ValueError("Retirement contains unowned files")
    return value


def plan_retirement(
    root: Path,
    *,
    files: dict[str, str],
    replacements: dict[str, str],
) -> None:
    """Persist an immutable intent before publication, with paths relative to root.

    Call this on scratch before queuing the closed tree. No original data is
    deleted here. Replacement authorities include the scientific manifest.
    """
    if not replacements or not files or set(files) & set(replacements):
        raise ValueError("Retirement requires disjoint files and replacement authorities")
    for name in (*files, *replacements):
        _path(root, name)
    existing = read_retirement(root)
    if existing and (
        existing.get("files") != files or existing.get("replacements") != replacements
    ):
        raise ValueError("Cannot replace an existing retirement intent")
    if not existing:
        atomic_write_json(
            root / RECORD,
            {
                "version": 1,
                "files": files,
                "replacements": replacements,
                "authorized": False,
                "state": "pending",
                "remaining": list(files),
            },
        )


def retire_artifacts(root: Path) -> dict[str, Any]:
    """Verify replacements once, commit authority, then retry optional cleanup.

    Call only after producers stop scanning/queuing this tree. A modified owned
    file is preserved and reported. Missing originals are already retired.
    """
    with submission_lock(root, lock_name=".retirement.lock"):
        record = read_retirement(root)
        if not record or record.get("state") == "complete":
            return record
        errors: list[str] = []
        try:
            # Revalidate on a new attempt before deleting anything further.
            for name, digest in record["replacements"].items():
                if file_sha256(_path(root, name)) != digest:
                    raise ValueError(f"Replacement checksum mismatch: {name}")
            if not record.get("authorized"):
                record["authorized"] = True
                atomic_write_json(root / RECORD, record)
            remaining = []
            for name in record.get("remaining", list(record["files"])):
                try:
                    path = _path(root, name)
                    if path.exists():
                        if file_sha256(path) != record["files"][name]:
                            raise ValueError(f"Preserving modified retirement file: {name}")
                        path.unlink()
                except (OSError, ValueError) as error:
                    remaining.append(name)
                    errors.append(str(error))
            record.update(remaining=remaining, state="pending" if remaining else "complete")
        except (OSError, ValueError) as error:
            errors.append(str(error))
        record["errors"] = errors
        atomic_write_json(root / RECORD, record)
        return record


def retirement_roots(job_root: Path) -> list[Path]:
    """Find intents only within this job's results, without traversing children."""
    results = job_root / "results"
    return [p.parent for p in results.rglob(RECORD)] if results.is_dir() else []


def retired_paths(job_root: Path) -> set[str]:
    """Exclude superseded artifacts even if their physical cleanup is pending."""
    excluded: set[str] = set()
    for root in retirement_roots(job_root):
        record = read_retirement(root)
        if record.get("authorized"):
            for name in record["files"]:
                excluded.add(_path(root, name).relative_to(job_root).as_posix())
    return excluded
