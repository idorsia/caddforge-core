"""Filesystem helpers shared by backends and plugin integrations."""

from __future__ import annotations

import errno
import logging
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Callable
from uuid import uuid4


def atomic_write_json(
    path: Path, value: Any, *, default: Callable[[Any], Any] | None = None
) -> None:
    """Publish a complete JSON document without exposing truncated records."""
    encoded = json.dumps(value, indent=2, allow_nan=False, default=default) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.pending")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def file_sha256(path: Path) -> str:
    """Hash a file using bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_verified(source: Path, destination: Path) -> None:
    """Atomically copy an immutable file, verifying SHA-256 before publication."""
    if source == destination:
        return
    checksum = file_sha256(source)
    size = source.stat().st_size
    if destination.is_file() and destination.stat().st_size == size:
        if file_sha256(destination) == checksum:
            return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.caddforge-sync-{uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temporary)
        if temporary.stat().st_size != size or file_sha256(temporary) != checksum:
            raise OSError(f"Copied artifact checksum mismatch for {source} -> {destination}")
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def best_effort_chmod(
    path: Path,
    mode: int,
    *,
    logger: logging.Logger | None = None,
    description: str = "file",
) -> bool:
    """Apply chmod when supported, but tolerate filesystems that reject it.

    Some shared filesystems, notably CIFS/SMB mounts with fixed mode options,
    allow file creation and writing but reject chmod with ``EPERM`` or
    ``EOPNOTSUPP``. Callers that execute scripts through an interpreter only
    need the file to be readable, so permission normalization should not make
    submission fail on those mounts.
    """
    try:
        path.chmod(mode)
        return True
    except OSError as exc:
        if exc.errno not in {errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP}:
            raise
        if logger is not None:
            logger.warning(
                "Unable to chmod generated %s %s; continuing because the "
                "filesystem does not support mode changes (%s).",
                description,
                path,
                exc,
            )
        return False
