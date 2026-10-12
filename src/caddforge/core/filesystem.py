"""Filesystem helpers shared by backends and plugin integrations."""

from __future__ import annotations

import errno
import logging
from pathlib import Path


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
