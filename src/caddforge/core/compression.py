"""Transparent gzip helpers shared across the pipeline and tool integrations.

CADDForge supports reading and writing gzip-compressed tabular and molecule
files (``.csv.gz``, ``.tsv.gz`` and ``.sdf.gz``) without requiring every tool to
understand compression. The strategy is:

* **Input boundary** — a declared ``.gz`` input is stream-decompressed at tool
  execution time into backend-provided scratch, preserving the logical suffix.
* **Output boundary** — a tool writes a plain file; if the user requested a
  ``.gz`` name, the plain output is gzip-compressed into place afterwards.

Compressed scatter sources produce compressed shared shards; each consuming
job expands only its own shard in runtime scratch. Materializations are removed
after the workflow invocation.

Note: the Schrödinger/Glide single-token ``.sdfgz`` extension is a separate,
pre-existing convention handled elsewhere; it is intentionally *not* treated as
a gzip boundary here. Only the dot form (``.sdf.gz``) is recognised.
"""

from __future__ import annotations

import gzip
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

__all__ = [
    "GZIP_SUFFIX",
    "finalize_output",
    "is_gzip_file",
    "is_gzip_path",
    "logical_name",
    "logical_suffix",
    "materialize_uncompressed",
    "smart_open",
    "strip_gz",
    "with_gz",
]

GZIP_SUFFIX = ".gz"

# First two bytes of every gzip stream (RFC 1952).
_GZIP_MAGIC = b"\x1f\x8b"


def is_gzip_path(path: str | os.PathLike[str]) -> bool:
    """Return True when ``path`` ends in the gzip suffix (``.gz``).

    This is a *name-based* check only; it does not inspect file contents.
    """
    return str(path).lower().endswith(GZIP_SUFFIX)


def strip_gz(path: str | os.PathLike[str]) -> Path:
    """Return ``path`` with a trailing ``.gz`` removed, if present.

    ``foo.sdf.gz`` becomes ``foo.sdf``; non-gzip paths are returned unchanged.
    """
    p = Path(path)
    if is_gzip_path(p):
        return p.with_name(p.name[: -len(GZIP_SUFFIX)])
    return p


def with_gz(path: str | os.PathLike[str]) -> Path:
    """Return ``path`` with a trailing ``.gz`` ensured (idempotent)."""
    p = Path(path)
    if is_gzip_path(p):
        return p
    return p.with_name(p.name + GZIP_SUFFIX)


def logical_name(path: str | os.PathLike[str]) -> str:
    """Return the file name with any trailing ``.gz`` removed."""
    return strip_gz(path).name


def logical_suffix(path: str | os.PathLike[str]) -> str:
    """Return the meaningful suffix, seeing through a ``.gz`` wrapper.

    ``foo.sdf.gz`` -> ``.sdf``, ``foo.tsv.gz`` -> ``.tsv``, ``foo.csv`` ->
    ``.csv``. The result is lower-cased for convenient comparison.
    """
    return strip_gz(path).suffix.lower()


def is_gzip_file(path: str | os.PathLike[str]) -> bool:
    """Return True when the file *content* begins with the gzip magic bytes.

    Unlike :func:`is_gzip_path`, this inspects the first two bytes on disk and
    therefore detects compression regardless of the file name. Missing or
    unreadable files return False.
    """
    try:
        with open(path, "rb") as handle:
            return handle.read(2) == _GZIP_MAGIC
    except (OSError, ValueError):
        return False


def smart_open(
    path: str | os.PathLike[str],
    mode: str = "r",
    *,
    encoding: str | None = "utf-8",
    newline: str | None = None,
    errors: str | None = None,
) -> IO:
    """Open ``path`` transparently, using gzip when the name ends in ``.gz``.

    Text modes ("r", "w", "a", "x", optionally with "t") apply ``encoding`` /
    ``newline`` / ``errors``. Binary modes ("rb", "wb", ...) ignore text-only
    arguments. For non-gzip paths this delegates to the builtin ``open``.
    """
    binary = "b" in mode
    if is_gzip_path(path):
        # gzip needs an explicit text mode marker to accept encoding/newline.
        gz_mode = mode if binary else (mode if "t" in mode else mode + "t")
        if binary:
            return gzip.open(path, gz_mode)
        return gzip.open(path, gz_mode, encoding=encoding, newline=newline, errors=errors)
    if binary:
        return open(path, mode)
    return open(path, mode, encoding=encoding, newline=newline, errors=errors)


@contextmanager
def materialize_uncompressed(path: str | os.PathLike[str]) -> Iterator[Path]:
    """Yield a plain (uncompressed) path for ``path``.

    If ``path`` is gzip-compressed (by name), it is decompressed into a
    temporary file whose name preserves the *logical* suffix (e.g. a
    ``ligands.sdf.gz`` yields a temp file ending in ``.sdf``) so downstream
    format detection keeps working. The temporary file is removed on exit.

    If ``path`` is not gzip-compressed, it is yielded unchanged and nothing is
    cleaned up.
    """
    src = Path(path)
    if not is_gzip_path(src):
        yield src
        return

    logical = strip_gz(src)
    suffix = logical.suffix or ""
    # Prefix keeps the temp file recognisable during debugging of a run.
    fd, tmp_name = tempfile.mkstemp(prefix=f"{logical.stem}_", suffix=suffix)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst, gzip.open(src, "rb") as gz:
            shutil.copyfileobj(gz, dst)
        yield tmp_path
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


def finalize_output(
    produced_path: str | os.PathLike[str],
    requested_path: str | os.PathLike[str],
    *,
    retain_source: bool = False,
) -> Path:
    """Place a tool-produced file at ``requested_path``, gzipping if requested.

    * If ``requested_path`` does not end in ``.gz``: the produced file is used as
      the final output (returned unchanged when the paths already match).
    * If ``requested_path`` ends in ``.gz``: the produced file is gzip-compressed
      into ``requested_path`` using an atomic replacement. As a safeguard
      against double-compression, already-gzipped data is copied unchanged.

    Existing destinations remain intact if copying or compression fails. The
    produced and requested paths may refer to the same file. Set retain_source
    when the original remains authoritative until a separate record commits.

    Returns the final output path.
    """
    produced = Path(produced_path)
    requested = Path(requested_path)

    if not is_gzip_path(requested):
        return produced

    requested.parent.mkdir(parents=True, exist_ok=True)
    produced_resolved = produced.resolve()
    requested_resolved = requested.resolve()

    # An already-compressed file at the requested location is complete.
    if produced_resolved == requested_resolved and is_gzip_file(produced):
        return requested

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{requested.name}.", suffix=".tmp", dir=requested.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as raw_dst:
            if is_gzip_file(produced):
                with open(produced, "rb") as src:
                    shutil.copyfileobj(src, raw_dst)
            else:
                with open(produced, "rb") as src, gzip.GzipFile(
                    filename="", mode="wb", fileobj=raw_dst
                ) as gz_dst:
                    shutil.copyfileobj(src, gz_dst)
        os.replace(tmp_path, requested)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise

    if not retain_source and produced_resolved != requested_resolved:
        try:
            produced.unlink()
        except OSError:
            pass
    return requested
