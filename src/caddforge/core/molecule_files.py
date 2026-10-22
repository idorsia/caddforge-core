"""Streaming molecular file records shared by artifacts and presentation layers."""

from __future__ import annotations

import gzip
from collections.abc import Iterable, Iterator
from pathlib import Path


def iter_sdf_records(path: Path) -> Iterator[str]:
    """Yield complete SDF records in source order, including their terminator.

    A source record index is one-based. Blank separators do not create records.
    Reading preserves coordinates and chemistry and does not sanitize molecules.
    """
    opener = gzip.open if path.name.lower().endswith((".gz", ".sdfgz")) else open
    with opener(path, "rt", encoding="utf-8", errors="strict") as handle:
        yield from iter_sdf_records_from_lines(handle)


def iter_sdf_records_from_lines(handle: Iterable[str]) -> Iterator[str]:
    """Stream normalized complete records from an already opened text source."""
    lines: list[str] = []
    for line in handle:
        if line.strip() == "$$$$":
            if any(item.strip() for item in lines):
                yield _terminate_record(lines)
            lines = []
        else:
            lines.append(line)
    if any(item.strip() for item in lines):
        yield _terminate_record(lines)


def _terminate_record(lines: list[str]) -> str:
    body = "".join(lines)
    if not body.endswith(("\n", "\r")):
        body += "\n"
    return body + "$$$$\n"
