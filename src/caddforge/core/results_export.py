"""Verified, repeatable exports of standalone jobs and declared job families."""

from __future__ import annotations

import errno
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .execution_state import submission_lock
from .filesystem import atomic_write_json, copy_verified, file_sha256
from .job import Job, JobStatus

logger = logging.getLogger(__name__)
_SUFFIX_RE = re.compile(r"^(?P<base>.+)_(?P<idx>\d+)$")
_TERMINAL = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}


# Only failures that can clear without changing inputs/ownership are retried.
_TRANSIENT = {
    errno.EIO,
    errno.EAGAIN,
    errno.EBUSY,
    errno.ETIMEDOUT,
    errno.ECONNRESET,
    errno.ENETDOWN,
    errno.ENETUNREACH,
    errno.EHOSTUNREACH,
    getattr(errno, "EHOSTDOWN", 112),
    getattr(errno, "ESTALE", 116),
}


@dataclass
class ExportReport:
    """Optional publication state, independent of scientific execution status."""

    state: str = "not_requested"
    destination: str | None = None
    verified_files: int = 0
    total_files: int = 0
    pending_components: list[str] = field(default_factory=list)
    error: str | None = None
    next_retry_at: float | None = None
    attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def export_status(job: Job) -> ExportReport:
    """Read status without copying, reserving a destination or scheduling work."""
    if not job.run_directory:
        return ExportReport()
    value = _json(Path(job.run_directory) / "results_export.json")
    keys = ExportReport.__dataclass_fields__
    report = ExportReport(**{k: v for k, v in value.items() if k in keys})
    report.destination = value.get("exported_to") or report.destination
    if "state" not in value and value:
        report.state = "complete" if value.get("complete") else "pending"
        report.verified_files = len(value.get("files", {}))
        report.error = value.get("error")
    return report


def request_export(job: Job, *, submission_cwd_fallback: Path | str | None = None) -> ExportReport:
    """Durably enqueue an export. Controllers perform copies outside HTTP requests."""
    root = Path(job.run_directory)
    with submission_lock(root, lock_name=".maintenance.lock"):
        if (root / "maintenance_cancelled.json").exists():
            raise ValueError("Maintenance was cancelled by job deletion")
        value = _json(root / "results_export.json")
        if submission_cwd_fallback:
            value.setdefault("submission_cwd_fallback", str(submission_cwd_fallback))
        value.update(state="pending", complete=False, next_retry_at=0, error=None)
        atomic_write_json(root / "results_export.json", value)
    return export_status(job)


def _terminal_status(directory: Path, payload: dict[str, Any]) -> str:
    """Prefer committed result/attempt evidence to stale worker metadata."""
    attempt = _json(directory / "execution_attempt.json")
    if attempt and attempt.get("phase") not in {"terminal", "cancelled"}:
        return "UNKNOWN"
    for name in ("result_record.json", "results.json"):
        result = _json(directory / "results" / name)
        if (
            result.get("job_id") == payload.get("job_id")
            and result.get("status") in {s.value for s in _TERMINAL}
            and (
                not attempt
                or attempt.get("attempt_id") == result.get("extra", {}).get("execution_attempt")
            )
        ):
            return result["status"]
    if attempt.get("phase") == "cancelled":
        return "CANCELLED"
    return "UNKNOWN" if attempt else payload.get("status", "MISSING")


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
    pending = [(job.id, root, job.metadata)]
    seen_owners = set()
    while pending:
        owner_id, owner_root, metadata = pending.pop()
        if owner_id in seen_owners:
            raise ValueError("Cyclic export ownership")
        seen_owners.add(owner_id)
        for identifier, raw_directory in metadata.get("child_run_directories", {}).items():
            directory = Path(raw_directory).resolve()
            if directory == owner_root or not directory.is_relative_to(owner_root):
                raise ValueError("Declared export child must belong to its parent directory")
            name = directory.relative_to(root).as_posix()
            if name in names or (root / "results" / name).exists():
                raise ValueError("Child export destination conflicts with other results")
            names.add(name)
            payload = _json(directory / "metadata.json")
            if payload and (
                payload.get("job_id") != identifier
                or payload.get("metadata", {}).get("parent_job_id") != owner_id
            ):
                raise ValueError("Cannot verify export child ownership")
            status = _terminal_status(directory, payload)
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
            if payload:
                pending.append((identifier, directory, payload.get("metadata", {})))
    return entries


def _files(
    entries: list[tuple[str, Path, dict[str, Any]]], errors: list[Exception]
) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for entry in entries:
        try:
            component = _component_files([entry], errors)
            if set(files) & set(component):
                raise ValueError("Duplicate export artifact destination")
            files.update(component)
        except (OSError, ValueError) as error:
            entry[2]["inventory_complete"] = False
            errors.append(error)
    return files


def _component_files(
    entries: list[tuple[str, Path, dict[str, Any]]], errors: list[Exception]
) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for prefix, directory, info in entries:
        if info.get("available") is False:
            continue
        from .artifact_retirement import retire_artifacts, retired_paths, retirement_roots

        for intent_root in retirement_roots(directory):
            try:
                retire_artifacts(intent_root)
            except (OSError, ValueError, RuntimeError):
                logger.warning("Optional artifact retirement deferred", exc_info=True)
        excluded = retired_paths(directory)
        results = directory / "results"
        canonical = _json(results / "result_record.json") or _json(results / "results.json")
        for raw in canonical.get("paths", {}).values():
            if not isinstance(raw, str):
                continue
            declared = Path(raw)
            if (
                declared.is_absolute()
                and declared.is_relative_to(results)
                and not declared.exists()
            ):
                errors.append(
                    FileNotFoundError(
                        errno.ENOENT, f"Declared result artifact is missing: {declared.name}"
                    )
                )
        sources = list(results.rglob("*")) if results.exists() else []
        sources += [directory / name for name in ("stdout.log", "stderr.log", "worker.log")]
        for source in sources:
            if source.name.startswith(".") or source.relative_to(directory).as_posix() in excluded:
                continue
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


def export_results(
    job: Job,
    *,
    submission_cwd_fallback: Path | str | None = None,
    attempts: int = 5,
    sleep: Any = time.sleep,
) -> Path | None:
    """Copy verified artifacts, continuing independent files and reusing one target.

    The compatibility return value is a path only when the entire export is
    complete. Inspect :func:`export_status` for partial results and retry state.
    Workers use only job-side records; they never require registry access.
    """
    if not job.run_directory:
        return None
    root = Path(job.run_directory).resolve()
    if not root.is_dir():
        return None
    try:
        with submission_lock(root, lock_name=".maintenance.lock"):
            if (root / "maintenance_cancelled.json").exists():
                return None
            from .execution_state import read_state

            execution = read_state(job)
            if execution and execution.get("phase") not in {"terminal", "cancelled"}:
                return None  # Never read a resumed, mutating results tree.
            for attempt in range(max(1, attempts)):
                try:
                    result = _export_pass(job, root, submission_cwd_fallback)
                    report = export_status(job)
                except OSError as error:
                    # Metadata reads/reservations can fail during the same outage
                    # as a data copy. Retry without replacing an unreadable intent.
                    if error.errno in _TRANSIENT and attempt + 1 < attempts:
                        sleep(2 ** attempt)
                        continue
                    raise
                if result is not None or report.state != "retrying":
                    return result
                if attempt + 1 < attempts:
                    sleep(2**attempt)
            return None
    except Exception as error:
        logger.warning("Export of %s is incomplete: %s", job.id, error)
        # A busy lock belongs to another process. Never overwrite its progress.
        from .execution_state import ExecutionUncertainError

        if not isinstance(error, ExecutionUncertainError):
            try:
                value = _json(root / "results_export.json")
                _record_error(value, error)
                atomic_write_json(root / "results_export.json", value)
            except Exception:
                logger.warning("Unable to persist export recovery for %s", job.id, exc_info=True)
        return None


def _record_error(state: dict[str, Any], error: Exception) -> None:
    transient = isinstance(error, OSError) and error.errno in _TRANSIENT
    count = state.get("attempts", 0) + 1
    state.update(
        complete=False,
        state="retrying" if transient else "needs_attention",
        error=str(error),
        attempts=count,
        next_retry_at=time.time() + min(300, 30 * 2 ** min(count - 1, 4)) if transient else None,
    )


def _export_pass(job: Job, root: Path, fallback: Path | str | None) -> Path | None:
    marker = root / "results_export.json"
    previous = _json(marker)
    metadata = {**_json(root / "metadata.json").get("metadata", {}), **job.metadata}
    job.metadata.update(metadata)
    family = bool(metadata.get("results_export_include_children"))
    if family and job.status not in _TERMINAL:
        return None
    entries = _components(job, root)
    errors: list[Exception] = []
    files = _files(entries, errors)
    if family and "export_index.json" in files:
        raise ValueError("Reserved export index conflicts with results")
    reserved = previous.get("exported_to") or metadata.get("results_export_path")
    if reserved:
        target = Path(reserved).expanduser().resolve()
    else:
        cwd = metadata.get("submission_cwd") or previous.get("submission_cwd_fallback") or fallback
        if not cwd or not (root / "results").is_dir():
            raise ValueError("Export requires results and a submission directory")
        destination = Path(cwd).expanduser().resolve()
        if not destination.is_dir():
            raise FileNotFoundError("Submission directory does not exist")
        with submission_lock(destination, lock_name=".caddforge-export.lock"):
            name = metadata.get("job_name")
            target = (
                _resolve_named_target(destination, str(name))
                if name
                else _resolve_indexed_target(
                    destination, f"caddforge_{metadata.get('section') or 'tool'}_{job.tool_name}"
                )
            )
            if target.parent != destination:
                raise ValueError("Export job name must be a directory name")
            previous.update(exported_to=str(target), complete=False, files={})
            atomic_write_json(marker, previous)  # Reserve before creating/copying.
            target.mkdir()
    for _, directory, _ in entries:
        if (
            target == directory
            or target.is_relative_to(directory)
            or directory.is_relative_to(target)
        ):
            raise ValueError("Export destination overlaps canonical job files")
    owned = previous.get("files", {})
    pending = [prefix for prefix, _, info in entries if info.get("available") is False or info.get("inventory_complete") is False]
    state = {
        **previous,
        **ExportReport(
            state="running",
            destination=str(target),
            total_files=len(files),
            pending_components=pending,
            attempts=previous.get("attempts", 0),
        ).to_dict(),
        "exported_to": str(target),
        "complete": False,
        "files": dict(owned),
    }
    atomic_write_json(marker, state)
    target.mkdir(parents=True, exist_ok=True)
    current: dict[str, str] = {}
    for name, source in files.items():
        try:
            destination = _export_path(target, name)
            if destination.exists():
                digest = file_sha256(destination)
                source_digest = file_sha256(source)
                if digest != source_digest and (name not in owned or digest != owned[name]):
                    raise FileExistsError(f"Preserving foreign or modified export file: {name}")
            copy_verified(source, destination)
            current[name] = file_sha256(destination)
            state["files"][name] = current[name]
            state["verified_files"] = len(current)
        except Exception as error:
            errors.append(error)  # One failed replica must not suppress the others.
        # Durable per-file progress also makes a killed exporter recoverable.
        atomic_write_json(marker, state)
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
                        for n in current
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
        state["files"]["export_index.json"] = file_sha256(target / "export_index.json")
    # Remove only previously owned, unchanged obsolete outputs. Never clean a
    # component whose availability is still unknown, nor a failed copy.
    for name, digest in (owned.items() if not errors and not pending else ()):
        if (
            name in files
            or name == "export_index.json"
            or any(name.startswith(p + "/") for p in pending)
        ):
            continue
        obsolete = _export_path(target, name)
        try:
            if obsolete.is_file() and file_sha256(obsolete) == digest:
                obsolete.unlink()
                state["files"].pop(name, None)
        except OSError as error:
            errors.append(error)
    if errors:
        # Permanent failures take precedence over retryable ones.
        error = next(
            (e for e in errors if not isinstance(e, OSError) or e.errno not in _TRANSIENT),
            errors[0],
        )
        _record_error(state, error)
    elif pending:
        _record_error(state, OSError(errno.EAGAIN, "Awaiting confirmed terminal child results"))
    else:
        state.update(
            complete=True, state="complete", exported_at=_now_iso(), error=None, next_retry_at=None
        )
        job.metadata.update(results_exported=True, results_export_path=str(target))
    atomic_write_json(marker, state)
    if state["complete"]:
        payload = _json(root / "metadata.json")
        if payload:
            payload.setdefault("metadata", {}).update(
                results_exported=True,
                results_export_path=str(target),
            )
            atomic_write_json(root / "metadata.json", payload)
    return target if state["complete"] else None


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
