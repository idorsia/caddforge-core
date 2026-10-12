"""Helpers for exporting job results to a submission directory."""

from __future__ import annotations

import json
import logging
import shutil
import re
from pathlib import Path

from .job import Job

logger = logging.getLogger(__name__)


_SUFFIX_RE = re.compile(r"^(?P<base>.+)_(?P<idx>\d+)$")


def should_auto_export_results(job: Job) -> bool:
    """Return whether a job opted in to automatic result export."""
    metadata = job.metadata if isinstance(job.metadata, dict) else {}
    value = metadata.get("export_results")
    if value is None and job.run_directory:
        value = _read_export_results_from_metadata(Path(job.run_directory))
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def export_results(job: Job, *, submission_cwd_fallback: Path | str | None = None) -> Path | None:
    """Copy results directory into the submission cwd using a stable naming scheme.

    Args:
        job: Job whose results should be exported.
        submission_cwd_fallback: Optional export destination to use when the job
            does not record a submission cwd, for example for GUI-launched jobs
            later exported manually from the CLI.

    Returns:
        Path | None: Destination path if exported, otherwise None.
    """
    if not job.run_directory:
        return None

    run_dir = Path(job.run_directory)
    submission_cwd = job.metadata.get("submission_cwd")
    if not submission_cwd:
        submission_cwd = _read_submission_cwd_from_metadata(run_dir)
        if not submission_cwd:
            if submission_cwd_fallback is None:
                return None
            submission_cwd = str(Path(submission_cwd_fallback).expanduser().resolve())
    marker = run_dir / "results_export.json"
    if marker.exists():
        return _backfill_logs_for_existing_export(job, run_dir, marker)
    metadata_path = run_dir / "metadata.json"
    if metadata_path.exists():
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
            meta = data.get("metadata", {})
            if meta.get("results_exported"):
                return _backfill_logs_for_existing_export(job, run_dir, marker, metadata=meta)
        except Exception:
            logger.debug("Failed to read metadata.json for export check.", exc_info=True)
    results_dir = run_dir / "results"
    if not results_dir.exists():
        return None

    dest_root = Path(str(submission_cwd)).expanduser()
    if not dest_root.exists():
        logger.warning("Submission cwd does not exist: %s", dest_root)
        return None

    job_name = job.metadata.get("job_name")
    section = job.metadata.get("section") or "tool"
    if job_name:
        target = _resolve_named_target(dest_root, str(job_name))
    else:
        base = f"caddforge_{section}_{job.tool_name}"
        target = _resolve_indexed_target(dest_root, base)

    try:
        shutil.copytree(results_dir, target)
        _copy_run_logs(run_dir, target)
        marker.write_text(
            f'{{"exported_to": "{target}", "exported_at": "{_now_iso()}"}}',
            encoding="utf-8",
        )
        if metadata_path.exists():
            try:
                data = json.loads(metadata_path.read_text(encoding="utf-8"))
                meta = data.get("metadata", {})
                meta["results_exported"] = True
                meta["results_export_path"] = str(target)
                data["metadata"] = meta
                metadata_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            except Exception:
                logger.debug("Failed to update metadata.json after export.", exc_info=True)
    except Exception as exc:
        # On some shared filesystems, chmod/copystat is forbidden. copytree
        # may fail although regular file writes are allowed.
        if _contains_operation_not_permitted(exc):
            logger.warning(
                "Metadata-preserving export failed for %s; retrying without metadata copy.",
                target,
            )
            logger.debug("Export metadata copy failure details.", exc_info=True)
            try:
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                _copytree_without_metadata(results_dir, target)
                _copy_run_logs_without_metadata(run_dir, target)
                marker.write_text(
                    f'{{"exported_to": "{target}", "exported_at": "{_now_iso()}", "mode": "no-metadata"}}',
                    encoding="utf-8",
                )
                if metadata_path.exists():
                    try:
                        data = json.loads(metadata_path.read_text(encoding="utf-8"))
                        meta = data.get("metadata", {})
                        meta["results_exported"] = True
                        meta["results_export_path"] = str(target)
                        data["metadata"] = meta
                        metadata_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                    except Exception:
                        logger.debug("Failed to update metadata.json after fallback export.", exc_info=True)
                return target
            except Exception:
                logger.exception("Failed fallback export to %s", target)
                return None
        logger.exception("Failed to export results to %s", target)
        return None
    return target


def _read_submission_cwd_from_metadata(run_dir: Path) -> str | None:
    """Best-effort fallback to recover submission_cwd from metadata.json."""
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.exists():
        return None
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    metadata = payload.get("metadata", {})
    submission_cwd = metadata.get("submission_cwd")
    if not submission_cwd:
        return None
    return str(submission_cwd)


def _read_export_results_from_metadata(run_dir: Path) -> object | None:
    """Best-effort fallback to recover export_results from metadata.json."""
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.exists():
        return None
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    return metadata.get("export_results")


def _backfill_logs_for_existing_export(
    job: Job,
    run_dir: Path,
    marker_path: Path,
    *,
    metadata: dict | None = None,
) -> Path | None:
    """Sync existing export target with current run outputs.

    This keeps export idempotent while allowing new/updated artifacts from
    `run_dir/results` (plus stdout/stderr logs) to appear in previously
    exported targets. This is required for detached workflows that initially
    export a partial result set and finalize later.
    """
    target = _resolve_existing_export_target(marker_path, metadata)
    if target is None or not target.exists() or not target.is_dir():
        return None
    try:
        results_copied = _sync_results_tree(run_dir / "results", target)
        logs_copied = _copy_run_logs(run_dir, target, only_missing=False)
        return target if (results_copied + logs_copied) >= 0 else None
    except Exception as exc:
        if _contains_operation_not_permitted(exc):
            try:
                results_copied = _sync_results_tree_without_metadata(run_dir / "results", target)
                logs_copied = _copy_run_logs_without_metadata(run_dir, target, only_missing=False)
                return target if (results_copied + logs_copied) >= 0 else None
            except Exception:
                logger.debug("Failed to backfill logs without metadata copy.", exc_info=True)
        else:
            logger.debug("Failed to backfill logs for existing export target.", exc_info=True)
    return None


def _resolve_existing_export_target(
    marker_path: Path,
    metadata: dict | None = None,
) -> Path | None:
    if metadata:
        path = metadata.get("results_export_path")
        if path:
            return Path(str(path))
    if marker_path.exists():
        try:
            payload = json.loads(marker_path.read_text(encoding="utf-8"))
            path = payload.get("exported_to")
            if path:
                return Path(str(path))
        except Exception:
            logger.debug("Failed to parse results_export.json for export target.", exc_info=True)
    return None


def _contains_operation_not_permitted(exc: Exception) -> bool:
    text = str(exc).lower()
    return "operation not permitted" in text or "errno 1" in text


def _copytree_without_metadata(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=False)
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        target = dst / rel
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)


def _sync_results_tree(results_dir: Path, export_target: Path) -> int:
    """Copy/overwrite files from results_dir into export_target recursively."""
    if not results_dir.exists() or not results_dir.is_dir():
        return 0
    copied = 0
    for path in results_dir.rglob("*"):
        rel = path.relative_to(results_dir)
        dst = export_target / rel
        if path.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
        copied += 1
    return copied


def _sync_results_tree_without_metadata(results_dir: Path, export_target: Path) -> int:
    """Copy/overwrite files from results_dir into export_target without metadata copy."""
    if not results_dir.exists() or not results_dir.is_dir():
        return 0
    copied = 0
    for path in results_dir.rglob("*"):
        rel = path.relative_to(results_dir)
        dst = export_target / rel
        if path.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dst)
        copied += 1
    return copied


def _copy_run_logs(run_dir: Path, export_target: Path, *, only_missing: bool = False) -> int:
    """Copy run logs into export target preserving metadata when possible."""
    copied = 0
    for log_name in ("stdout.log", "stderr.log"):
        src = run_dir / log_name
        if not src.exists() or not src.is_file():
            continue
        dst = export_target / log_name
        if only_missing and dst.exists():
            continue
        shutil.copy2(src, dst)
        copied += 1
    return copied


def _copy_run_logs_without_metadata(
    run_dir: Path,
    export_target: Path,
    *,
    only_missing: bool = False,
) -> int:
    """Copy run logs into export target without preserving metadata."""
    copied = 0
    for log_name in ("stdout.log", "stderr.log"):
        src = run_dir / log_name
        if not src.exists() or not src.is_file():
            continue
        dst = export_target / log_name
        if only_missing and dst.exists():
            continue
        shutil.copyfile(src, dst)
        copied += 1
    return copied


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
