"""Lightweight job registry built on SQLite."""

from __future__ import annotations

import errno
import json
import logging
import os
import random
import shutil
import socket
import sqlite3
import time
from uuid import uuid4
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence, TypeVar

from .job import Job, JobStatus

logger = logging.getLogger(__name__)

DEFAULT_REGISTRY_PATH = Path("runs") / "job_registry.sqlite"
DEFAULT_REGISTRY_ATTEMPTS = 8
DEFAULT_REGISTRY_INITIAL_DELAY_SECONDS = 0.1
DEFAULT_REGISTRY_MAX_DELAY_SECONDS = 5.0
DEFAULT_SQLITE_TIMEOUT_SECONDS = 30.0
DEFAULT_REGISTRY_LOCK_TIMEOUT_SECONDS = 300.0
DEFAULT_REGISTRY_LOCK_STALE_SECONDS = 300.0
DEFAULT_REGISTRY_LOCK_INITIAL_DELAY_SECONDS = 0.05
DEFAULT_REGISTRY_LOCK_MAX_DELAY_SECONDS = 1.0
REGISTRY_DISABLED_ENV = "CADD_FORGE_REGISTRY_DISABLED"

_T = TypeVar("_T")
_HOSTNAME = socket.gethostname()
_TRANSIENT_SQLITE_MESSAGES = (
    "disk i/o error",
    "database is locked",
    "database is busy",
    "unable to open database file",
    "locking protocol",
)
_TRANSIENT_OS_ERRORS = {
    errno.EAGAIN,
    errno.EBUSY,
    errno.EIO,
    errno.ENOLCK,
    errno.ETIMEDOUT,
    getattr(errno, "ESTALE", 116),
}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    tool_name TEXT NOT NULL,
    backend TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    run_directory TEXT,
    metadata_json TEXT
);
"""


class JobRegistryError(RuntimeError):
    """Raised when a transient registry operation does not recover after retries."""


def registry_access_disabled() -> bool:
    """Return whether registry access is disabled in the current process."""
    return os.environ.get(REGISTRY_DISABLED_ENV) == "1"


def _registry_path(registry_path: Path | None = None) -> Path:
    """Return the concrete registry path used for locking and SQLite access."""
    return Path(registry_path or DEFAULT_REGISTRY_PATH)


def _lock_path(registry: Path) -> Path:
    """Return the CADDForge lock directory path for a registry database."""
    return registry.with_name(f"{registry.name}.caddforge-lock")


def _releasing_lock_path(lock_path: Path, token: str) -> Path:
    """Return the side path used while cleaning up a released lock directory."""
    return lock_path.with_name(f"{lock_path.name}.releasing-{token}")


def _owner_path(lock_path: Path) -> Path:
    """Return the owner metadata path inside a lock directory."""
    return lock_path / "owner.json"


def _integrity_marker_path(registry: Path) -> Path:
    """Return the marker requiring integrity_check before the next registry operation."""
    return registry.with_name(f"{registry.name}.caddforge-integrity-check")


def _read_lock_owner(lock_path: Path) -> dict[str, Any]:
    """Read lock owner metadata for diagnostics and stale-lock handling."""
    try:
        return json.loads(_owner_path(lock_path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _lock_age_seconds(lock_path: Path, owner: dict[str, Any]) -> float:
    """Return the best-effort age of a lock directory."""
    created_at = owner.get("created_at")
    if isinstance(created_at, str):
        try:
            created = datetime.fromisoformat(created_at)
            now = datetime.now(created.tzinfo).timestamp()
            return max(0.0, now - created.timestamp())
        except Exception:
            pass
    try:
        return max(0.0, time.time() - lock_path.stat().st_mtime)
    except OSError:
        return 0.0


def _pid_is_alive(pid: object) -> bool:
    """Return whether a same-host process id appears to still be alive."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _is_same_host_live_owner(owner: dict[str, Any]) -> bool:
    """Return whether lock metadata points to a currently live same-host process."""
    return owner.get("hostname") == _HOSTNAME and _pid_is_alive(owner.get("pid"))


def _format_lock_owner(owner: dict[str, Any]) -> str:
    """Format lock metadata for error messages."""
    if not owner:
        return "<missing owner metadata>"
    return json.dumps(owner, sort_keys=True, default=str)


def _write_lock_owner(lock_path: Path, registry: Path, token: str) -> None:
    """Persist diagnostic metadata for a held lock."""
    payload = {
        "hostname": _HOSTNAME,
        "pid": os.getpid(),
        "token": token,
        "created_at": datetime.now().astimezone().isoformat(),
        "registry_path": str(registry),
    }
    _owner_path(lock_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _check_registry_integrity(registry: Path) -> None:
    """Run SQLite integrity_check before writing after stale-lock recovery."""
    if not registry.exists():
        return
    try:
        with sqlite3.connect(registry, timeout=DEFAULT_SQLITE_TIMEOUT_SECONDS) as conn:
            row = conn.execute("PRAGMA integrity_check").fetchone()
    except sqlite3.DatabaseError as exc:
        raise JobRegistryError(
            f"Registry integrity check failed for {registry}: {exc}"
        ) from exc
    result = row[0] if row else None
    if result != "ok":
        raise JobRegistryError(
            f"Registry integrity check failed for {registry}: {result}"
        )


def _check_registry_integrity_if_marked(registry: Path) -> None:
    """Run and clear the stale-recovery integrity marker while holding the lock."""
    marker = _integrity_marker_path(registry)
    if not marker.exists():
        return
    _check_registry_integrity(registry)
    marker.unlink(missing_ok=True)


def _break_stale_lock(lock_path: Path, registry: Path, owner: dict[str, Any]) -> bool:
    """Move an old lock directory aside so a fresh lock can be acquired."""
    timestamp = datetime.now().astimezone().strftime("%Y%m%d%H%M%S")
    suffix = f".stale-{timestamp}-{os.getpid()}"
    stale_path = lock_path.with_name(f"{lock_path.name}{suffix}")
    try:
        _integrity_marker_path(registry).touch(exist_ok=True)
        lock_path.rename(stale_path)
    except FileNotFoundError:
        return False
    except OSError:
        return False
    logger.warning(
        "Broke stale CADDForge registry lock %s for %s; owner=%s; moved to %s",
        lock_path,
        registry,
        _format_lock_owner(owner),
        stale_path,
    )
    return True


def _lock_entries(lock_path: Path) -> list[str]:
    """Return best-effort lock directory entries for diagnostics."""
    try:
        return sorted(path.name for path in lock_path.iterdir())
    except Exception:
        return []


def _cleanup_releasing_lock(releasing_path: Path) -> None:
    """Best-effort cleanup for a lock directory after it leaves the canonical path."""
    try:
        shutil.rmtree(releasing_path)
    except FileNotFoundError:
        return
    except Exception:
        logger.warning(
            "Failed to clean released CADDForge registry lock %s; entries=%s",
            releasing_path,
            _lock_entries(releasing_path),
            exc_info=True,
        )


def _cleanup_old_releasing_locks(lock_path: Path) -> None:
    """Remove stale cleanup directories left by interrupted releases."""
    for candidate in lock_path.parent.glob(f"{lock_path.name}.releasing-*"):
        _cleanup_releasing_lock(candidate)


def _release_lock(lock_path: Path, token: str) -> None:
    """Release a held lock by atomically moving it away from the canonical path."""
    owner = _read_lock_owner(lock_path)
    if owner.get("token") != token:
        logger.warning(
            "Not releasing CADDForge registry lock %s because owner token changed; "
            "expected=%s owner=%s entries=%s",
            lock_path,
            token,
            _format_lock_owner(owner),
            _lock_entries(lock_path),
        )
        return
    releasing_path = _releasing_lock_path(lock_path, token)
    lock_path.rename(releasing_path)
    _cleanup_releasing_lock(releasing_path)


@contextmanager
def _registry_lock(
    registry_path: Path | None = None,
    *,
    timeout_seconds: float = DEFAULT_REGISTRY_LOCK_TIMEOUT_SECONDS,
    stale_seconds: float = DEFAULT_REGISTRY_LOCK_STALE_SECONDS,
) -> Iterator[None]:
    """Serialize all CADDForge access to one registry database.

    SQLite's own locks remain enabled, but this outer lock avoids relying on
    byte-range locks on shared filesystems where they may be unavailable.
    """
    registry = _registry_path(registry_path)
    registry.parent.mkdir(parents=True, exist_ok=True)
    lock_path = _lock_path(registry)
    deadline = time.monotonic() + timeout_seconds
    delay = DEFAULT_REGISTRY_LOCK_INITIAL_DELAY_SECONDS
    acquired = False
    token = uuid4().hex

    while not acquired:
        try:
            _cleanup_old_releasing_locks(lock_path)
            lock_path.mkdir()
            try:
                _write_lock_owner(lock_path, registry, token)
                acquired = True
                _check_registry_integrity_if_marked(registry)
            except Exception:
                if acquired:
                    try:
                        _release_lock(lock_path, token)
                    except Exception:
                        logger.warning(
                            "Failed to release CADDForge registry lock %s after "
                            "acquisition error",
                            lock_path,
                            exc_info=True,
                        )
                else:
                    shutil.rmtree(lock_path, ignore_errors=True)
                raise
            break
        except FileExistsError:
            owner = _read_lock_owner(lock_path)
            age = _lock_age_seconds(lock_path, owner)
            if age >= stale_seconds and not _is_same_host_live_owner(owner):
                if _break_stale_lock(lock_path, registry, owner):
                    continue
            if time.monotonic() >= deadline:
                raise JobRegistryError(
                    f"Timed out waiting for CADDForge registry lock {lock_path}; "
                    f"owner={_format_lock_owner(owner)}"
                )
            sleep_for = min(delay, DEFAULT_REGISTRY_LOCK_MAX_DELAY_SECONDS)
            sleep_for += random.uniform(0.0, sleep_for * 0.25)
            time.sleep(sleep_for)
            delay = min(delay * 2.0, DEFAULT_REGISTRY_LOCK_MAX_DELAY_SECONDS)

    try:
        yield
    finally:
        if acquired:
            try:
                _release_lock(lock_path, token)
            except Exception:
                owner = _read_lock_owner(lock_path)
                logger.warning(
                    "Failed to release CADDForge registry lock %s; owner=%s entries=%s",
                    lock_path,
                    _format_lock_owner(owner),
                    _lock_entries(lock_path),
                    exc_info=True,
                )


def _is_transient_registry_error(exc: BaseException) -> bool:
    """Return whether a registry exception is likely to be transient."""
    if isinstance(exc, sqlite3.OperationalError):
        message = str(exc).lower()
        return any(token in message for token in _TRANSIENT_SQLITE_MESSAGES)
    if isinstance(exc, OSError):
        return exc.errno in _TRANSIENT_OS_ERRORS
    return False


def _retry_registry_operation(
    operation: Callable[[], _T],
    *,
    description: str,
    attempts: int = DEFAULT_REGISTRY_ATTEMPTS,
) -> _T:
    """Run a registry operation with bounded retry/backoff for flaky filesystems."""
    delay = DEFAULT_REGISTRY_INITIAL_DELAY_SECONDS
    last_error: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:
            if not _is_transient_registry_error(exc):
                raise
            last_error = exc
            if attempt >= attempts:
                break
            sleep_for = min(delay, DEFAULT_REGISTRY_MAX_DELAY_SECONDS)
            sleep_for += random.uniform(0.0, sleep_for * 0.25)
            logger.warning(
                "Transient job registry error during %s (attempt %s/%s): %s; retrying in %.2fs",
                description,
                attempt,
                attempts,
                exc,
                sleep_for,
            )
            time.sleep(sleep_for)
            delay = min(delay * 2.0, DEFAULT_REGISTRY_MAX_DELAY_SECONDS)
    message = (
        f"Job registry operation failed after {attempts} attempts "
        f"during {description}: {last_error}"
    )
    raise JobRegistryError(message) from last_error


def _configure_connection(conn: sqlite3.Connection) -> None:
    """Apply conservative SQLite settings for short-lived registry connections."""
    conn.execute(f"PRAGMA busy_timeout = {int(DEFAULT_SQLITE_TIMEOUT_SECONDS * 1000)}")
    conn.execute("PRAGMA journal_mode = DELETE")


def _initialize_registry_unlocked(registry: Path) -> Path:
    """Ensure schema exists. Caller must hold the CADDForge registry lock."""
    registry.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(registry, timeout=DEFAULT_SQLITE_TIMEOUT_SECONDS) as conn:
        _configure_connection(conn)
        conn.executescript(_SCHEMA)
        conn.commit()
    return registry


def initialize_registry(registry_path: Path | None = None) -> Path:
    """Ensure the registry database exists and has the expected schema.

    Args:
        registry_path: Optional explicit path to the registry SQLite file.

    Returns:
        Path: Resolved path to the registry database.
    """
    registry = _registry_path(registry_path)
    if registry_access_disabled():
        return registry

    def _initialize() -> Path:
        with _registry_lock(registry):
            return _initialize_registry_unlocked(registry)

    return _retry_registry_operation(_initialize, description=f"initialize {registry}")


def _connect(registry_path: Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection to the registry database.

    Args:
        registry_path: Optional explicit path to the registry SQLite file.

    Returns:
        sqlite3.Connection: Active connection to the registry database.
    """
    registry = _registry_path(registry_path)
    _initialize_registry_unlocked(registry)
    conn = sqlite3.connect(registry, timeout=DEFAULT_SQLITE_TIMEOUT_SECONDS)
    try:
        _configure_connection(conn)
    except Exception:
        conn.close()
        raise
    return conn


def record_job(job: Job, registry_path: Path | None = None) -> None:
    """Insert or replace a job entry in the registry.

    Args:
        job: Job instance to record.
        registry_path: Optional explicit path to the registry SQLite file.
    """
    if registry_access_disabled():
        return
    payload = job.to_metadata_dict()
    metadata_json = json.dumps(payload.get("metadata", {}))

    def _record() -> None:
        with _registry_lock(registry_path):
            with _connect(registry_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO jobs (
                        job_id, tool_name, backend, status, created_at, started_at,
                        finished_at, run_directory, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload["job_id"],
                        payload["tool_name"],
                        payload["backend"],
                        payload["status"],
                        payload["created_at"],
                        payload["started_at"],
                        payload["finished_at"],
                        payload["run_directory"],
                        metadata_json,
                    ),
                )
                conn.commit()

    _retry_registry_operation(_record, description=f"record job {payload['job_id']}")


def update_status(
    job_id: str,
    status: JobStatus,
    *,
    started_at: Optional[datetime] = None,
    finished_at: Optional[datetime] = None,
    registry_path: Path | None = None,
) -> None:
    """Update job status and optional timestamps.

    Args:
        job_id: Job identifier.
        status: New job status.
        started_at: Optional start time to record.
        finished_at: Optional finish time to record.
        registry_path: Optional explicit path to the registry SQLite file.
    """
    if registry_access_disabled():
        return

    def _update() -> None:
        with _registry_lock(registry_path):
            with _connect(registry_path) as conn:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?,
                        started_at = COALESCE(?, started_at),
                        finished_at = COALESCE(?, finished_at)
                    WHERE job_id = ?
                    """,
                    (
                        status.value,
                        started_at.isoformat() if started_at else None,
                        finished_at.isoformat() if finished_at else None,
                        job_id,
                    ),
                )
                conn.commit()

    _retry_registry_operation(_update, description=f"update status for job {job_id}")


def _row_to_job(row: tuple) -> Job:
    """Convert a SQLite row tuple into a Job instance.

    Args:
        row: Row tuple in registry column order.

    Returns:
        Job: Materialized Job instance.
    """
    (
        job_id,
        tool_name,
        backend,
        status,
        created_at,
        started_at,
        finished_at,
        run_directory,
        metadata_json,
    ) = row
    metadata = json.loads(metadata_json) if metadata_json else {}
    return Job(
        id=job_id,
        tool_name=tool_name,
        backend=backend,
        status=JobStatus(status),
        created_at=datetime.fromisoformat(created_at),
        started_at=datetime.fromisoformat(started_at) if started_at else None,
        finished_at=datetime.fromisoformat(finished_at) if finished_at else None,
        run_directory=Path(run_directory) if run_directory else None,
        metadata=metadata,
    )


def get_job(job_id: str, registry_path: Path | None = None) -> Job | None:
    """Fetch a job from the registry by id.

    Args:
        job_id: Job identifier to look up.
        registry_path: Optional explicit path to the registry SQLite file.

    Returns:
        Job | None: Job if found, otherwise None.
    """
    if registry_access_disabled():
        return None

    def _get() -> tuple | None:
        with _registry_lock(registry_path):
            with _connect(registry_path) as conn:
                cursor = conn.execute(
                    """
                    SELECT job_id, tool_name, backend, status, created_at, started_at,
                           finished_at, run_directory, metadata_json
                    FROM jobs
                    WHERE job_id = ?
                    """,
                    (job_id,),
                )
                return cursor.fetchone()

    row = _retry_registry_operation(_get, description=f"get job {job_id}")
    if not row:
        return None
    return _row_to_job(row)


def list_jobs(
    limit: int | None = None,
    registry_path: Path | None = None,
    statuses: Sequence[JobStatus] | None = None,
) -> Iterable[Job]:
    """List recent jobs from the registry.

    Args:
        limit: Optional maximum number of jobs to return.
        registry_path: Optional explicit path to the registry SQLite file.
        statuses: Optional list of statuses to filter by.

    Returns:
        Iterable[Job]: Jobs ordered by most recent creation time.
    """
    if registry_access_disabled():
        return []

    query = """
        SELECT job_id, tool_name, backend, status, created_at, started_at,
               finished_at, run_directory, metadata_json
        FROM jobs
    """
    params: list = []
    if statuses:
        placeholders = ",".join("?" for _ in statuses)
        query += f" WHERE status IN ({placeholders})"
        params.extend([status.value for status in statuses])

    query += " ORDER BY datetime(created_at) DESC"

    if limit is not None and limit > 0:
        query = f"{query} LIMIT {limit}"

    def _list() -> list[tuple]:
        with _registry_lock(registry_path):
            with _connect(registry_path) as conn:
                cursor = conn.execute(query, params)
                return cursor.fetchall()

    rows = _retry_registry_operation(_list, description="list jobs")
    return [_row_to_job(row) for row in rows]


def delete_job(job_id: str, registry_path: Path | None = None) -> None:
    """Delete a job from the registry.

    Args:
        job_id: Job identifier to delete.
        registry_path: Optional explicit path to the registry SQLite file.
    """
    if registry_access_disabled():
        return

    def _delete() -> None:
        with _registry_lock(registry_path):
            with _connect(registry_path) as conn:
                conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
                conn.commit()

    _retry_registry_operation(_delete, description=f"delete job {job_id}")
