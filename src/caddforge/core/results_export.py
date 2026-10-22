"""Verified, repeatable exports of standalone jobs and declared job families."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from .execution_state import submission_lock
from .filesystem import atomic_write_json, copy_verified, file_sha256
from .job import Job, JobStatus

logger = logging.getLogger(__name__)
_SUFFIX_RE = re.compile(r"^(?P<base>.+)_(?P<idx>\d+)$")
_TERMINAL = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}


def _json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Invalid export metadata: {path}")
    return value


def should_auto_export_results(job: Job) -> bool:
    """Honor opt-in and defer family export until its parent finishes."""
    metadata = dict(job.metadata)
    if job.run_directory:
        try:
            metadata = {
                **_json(Path(job.run_directory) / "metadata.json").get("metadata", {}),
                **metadata,
            }
        except (OSError, ValueError, TypeError):
            logger.debug("Export metadata temporarily unavailable", exc_info=True)
    if metadata.get("results_export_include_children") and job.status not in _TERMINAL:
        return False
    value = metadata.get("export_results", False)
    return (
        value
        if isinstance(value, bool)
        else str(value).strip().lower() in {"1", "true", "yes", "on"}
    )


def _export_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("Invalid relative export path")
    result = root / path
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError("Export path escapes its destination")
    return result


def _components(job: Job, root: Path) -> list[tuple[str, Path, dict[str, Any]]]:
    entries = [("", root, {"job_id": job.id, "status": job.status.value})]
    if not job.metadata.get("results_export_include_children"):
        return entries
    names: set[str] = set()
    for identifier, raw_directory in job.metadata.get("child_run_directories", {}).items():
        directory = Path(raw_directory).resolve()
        if directory == root or not directory.is_relative_to(root):
            raise ValueError("Declared export child must belong to its parent directory")
        name = directory.relative_to(root).as_posix()
        if name in names or (root / "results" / name).exists():
            raise ValueError("Child export destination conflicts with other results")
        names.add(name)
        payload = _json(directory / "metadata.json")
        if payload and (
            payload.get("job_id") != identifier
            or payload.get("metadata", {}).get("parent_job_id") != job.id
        ):
            raise ValueError("Cannot verify export child ownership")
        status = payload.get("status", "MISSING")
        available = status in {s.value for s in _TERMINAL}
        info = {"job_id": identifier, "status": status, "available": available}
        if not available:
            # A scheduler may cancel a dependency-blocked child before its
            # worker can write terminal metadata. Export the parent's evidence
            # and other finished children, without reading a possibly live tree.
            info["unavailable_reason"] = (
                "Child has no confirmed terminal metadata; files were not copied"
            )
        entries.append((name, directory, info))
    return entries


def _files(entries: list[tuple[str, Path, dict[str, Any]]]) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for prefix, directory, info in entries:
        if info.get("available") is False:
            continue
        results = directory / "results"
        sources = list(results.rglob("*")) if results.exists() else []
        sources += [directory / name for name in ("stdout.log", "stderr.log", "worker.log")]
        for source in sources:
            if source.is_symlink():
                raise ValueError("Export sources must not contain symlinks")
            if not source.is_file():
                continue
            if not source.resolve().is_relative_to(directory):
                raise ValueError("Export source escapes its job directory")
            relative = (
                source.relative_to(results) if source.is_relative_to(results) else Path(source.name)
            )
            name = (Path(prefix) / relative).as_posix()
            if name in files:
                raise ValueError("Duplicate export artifact destination")
            files[name] = source
    return files


def export_results(job: Job, *, submission_cwd_fallback: Path | str | None = None) -> Path | None:
    """Export to a reserved destination, retrying copies there on later calls.

    Parent-owned family exports include declared terminal children in separate
    subdirectories. Canonical records retain their original provenance paths;
    export_index.json maps job identities to the copied files. Partial exports
    are explicitly marked incomplete and never allocate new sibling targets.
    """
    if not job.run_directory:
        return None
    root = Path(job.run_directory).resolve()
    if not root.is_dir():
        return None
    try:
        with submission_lock(root, lock_name=".results-export.lock"):
            metadata = {**_json(root / "metadata.json").get("metadata", {}), **job.metadata}
            job.metadata.update(metadata)
            family = bool(metadata.get("results_export_include_children"))
            if family and job.status not in _TERMINAL:
                return None
            marker = root / "results_export.json"
            previous = _json(marker)
            cwd = metadata.get("submission_cwd") or submission_cwd_fallback
            reserved = previous.get("exported_to") or metadata.get("results_export_path")
            if not reserved and (not cwd or not (root / "results").is_dir()):
                return None
            entries = _components(job, root)
            files = _files(entries)
            if family and "export_index.json" in files:
                raise ValueError("Reserved export index conflicts with results")
            if reserved:
                target = Path(reserved).expanduser().resolve()
            else:
                destination = Path(cwd).expanduser().resolve()
                if not destination.is_dir():
                    logger.warning("Submission cwd does not exist: %s", destination)
                    return None
                with submission_lock(destination, lock_name=".caddforge-export.lock"):
                    name = metadata.get("job_name")
                    target = (
                        _resolve_named_target(destination, str(name))
                        if name
                        else _resolve_indexed_target(
                            destination,
                            f"caddforge_{metadata.get('section') or 'tool'}_{job.tool_name}",
                        )
                    )
                    if target.parent != destination:
                        raise ValueError("Export job name must be a directory name")
                    atomic_write_json(
                        marker, {"exported_to": str(target), "complete": False, "files": {}}
                    )
                    target.mkdir()
            for _, directory, _ in entries:
                if (
                    target == directory
                    or target.is_relative_to(directory / "results")
                    or directory.is_relative_to(target)
                ):
                    raise ValueError("Export destination overlaps canonical job files")
            owned = previous.get("files", {})
            state = {"exported_to": str(target), "complete": False, "files": dict(owned)}
            atomic_write_json(marker, state)
            target.mkdir(parents=True, exist_ok=True)
            current: dict[str, str] = {}
            try:
                for name, source in files.items():
                    destination = _export_path(target, name)
                    copy_verified(source, destination)
                    current[name] = file_sha256(destination)
                    state["files"][name] = current[name]
                if family:
                    prefixes = [prefix + "/" for prefix, _, _ in entries if prefix]
                    index = {
                        "job_id": job.id,
                        "components": [
                            {
                                **info,
                                "directory": prefix or ".",
                                "files": sorted(
                                    n
                                    for n in files
                                    if (
                                        n.startswith(prefix + "/")
                                        if prefix
                                        else not any(n.startswith(p) for p in prefixes)
                                    )
                                ),
                            }
                            for prefix, _, info in entries
                        ],
                    }
                    atomic_write_json(target / "export_index.json", index)
                    current["export_index.json"] = file_sha256(target / "export_index.json")
                    state["files"]["export_index.json"] = current["export_index.json"]
                    unavailable = [
                        prefix + "/"
                        for prefix, _, info in entries
                        if prefix and info.get("available") is False
                    ]
                    for name, digest in owned.items():
                        if any(name.startswith(prefix) for prefix in unavailable):
                            current[name] = digest
                            continue
                        if name not in current:
                            obsolete = _export_path(target, name)
                            if obsolete.is_file() and file_sha256(obsolete) == digest:
                                obsolete.unlink()
                state.update(complete=True, exported_at=_now_iso(), files=current)
                atomic_write_json(marker, state)
            except Exception as error:
                state["error"] = str(error)
                atomic_write_json(marker, state)
                raise
            job.metadata.update(results_exported=True, results_export_path=str(target))
            payload = _json(root / "metadata.json")
            if payload:
                payload.setdefault("metadata", {}).update(job.metadata)
                atomic_write_json(root / "metadata.json", payload)
            return target
    except Exception:
        logger.exception(
            "Failed to export results for %s; a reserved target is reused on retry", job.id
        )
        return None


def _now_iso() -> str:
    """Return the current timestamp in ISO-8601 format.

    Returns:
        str: Current time as an ISO-8601 string.
    """
    from datetime import datetime

    return datetime.now().astimezone().isoformat()


def _resolve_indexed_target(dest_root: Path, base: str) -> Path:
    """Resolve a unique directory path using an indexed suffix.

    Args:
        dest_root: Root directory to place exports into.
        base: Base name used for the exported folder.

    Returns:
        Path: Path with a unique numeric suffix.
    """
    existing_ids = _existing_suffixes(dest_root, base)
    next_id = (max(existing_ids) + 1) if existing_ids else 0
    return dest_root / f"{base}_{next_id}"


def _resolve_named_target(dest_root: Path, base: str) -> Path:
    """Resolve a target directory for a named export.

    Args:
        dest_root: Root directory to place exports into.
        base: Requested base name.

    Returns:
        Path: Path for the export, possibly with a numeric suffix.
    """
    base_path = dest_root / base
    existing_ids = _existing_suffixes(dest_root, base)
    if not base_path.exists() and not existing_ids:
        return base_path
    next_id = (max(existing_ids) + 1) if existing_ids else 0
    return dest_root / f"{base}_{next_id}"


def _existing_suffixes(dest_root: Path, base: str) -> list[int]:
    """Return existing numeric suffixes for directories matching base.

    Args:
        dest_root: Root directory to scan.
        base: Base name used to detect suffixes.

    Returns:
        list[int]: List of detected suffix indices.
    """
    suffixes: list[int] = []
    prefix = f"{base}_"
    for entry in dest_root.iterdir():
        if not entry.is_dir():
            continue
        name = entry.name
        if not name.startswith(prefix):
            continue
        match = _SUFFIX_RE.match(name)
        if match and match.group("base") == base:
            suffixes.append(int(match.group("idx")))
    return suffixes
