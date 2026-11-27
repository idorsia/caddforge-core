"""Scoped, file-only job declarations for allocated orchestration processes.

This is execution evidence, not a second central registry. Only a coordinator
enters this context; ordinary allocated scientific workers remain registry-disabled.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterator
import json
import re

from .filesystem import atomic_write_json
from .job import Job

CURRENT: ContextVar["Family | None"] = ContextVar("execution_family", default=None)


class Family:
    """Owned declarations with bounded metadata reads and atomic publication."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.index = self.root / "execution-family.json"

    def entries(self) -> dict[str, dict]:
        if not self.index.exists():
            return {}
        if self.index.is_symlink() or self.index.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("Invalid execution family index")
        return json.loads(self.index.read_text())

    def record(self, job: Job) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", job.id):
            raise ValueError("Invalid execution identity")
        directory = Path(job.run_directory).resolve()
        if not directory.is_relative_to(self.root):
            raise ValueError("Execution declaration escapes its family")
        entries = self.entries()
        previous = entries.get(job.id)
        if previous is not None and previous["directory"] != str(directory):
            raise ValueError("Execution declaration changed directory")
        # Metadata is published by the shared lifecycle before declarations.
        entries[job.id] = {"directory": str(directory), "attempt_id": job.metadata.get("attempt_id")}
        atomic_write_json(self.index, entries)

    def get(self, identifier: str) -> Job | None:
        declaration = self.entries().get(identifier)
        if declaration is None:
            return None
        root = Path(declaration["directory"]).resolve()
        path = root / "metadata.json"
        if not root.is_relative_to(self.root) or path.is_symlink() or path.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("Invalid execution declaration")
        job = Job.from_metadata_dict(json.loads(path.read_text()))
        if job.id != identifier or Path(job.run_directory).resolve() != root:
            raise ValueError("Execution declaration identity mismatch")
        expected = declaration.get("attempt_id")
        if expected and job.metadata.get("attempt_id") != expected:
            raise ValueError("Execution declaration attempt changed; reconcile the controller")
        return job

    def tree(self, identifier: str) -> list[Job]:
        jobs = {key: self.get(key) for key in self.entries()}
        selected = {identifier}
        while True:
            expanded = selected | {key for key, job in jobs.items() if job and job.metadata.get("parent_job_id") in selected}
            if expanded == selected:
                return [job for key, job in jobs.items() if key in selected and job]
            selected = expanded


@contextmanager
def execution_family(root: Path) -> Iterator[Family]:
    family = Family(root)
    token = CURRENT.set(family)
    try:
        yield family
    finally:
        CURRENT.reset(token)


def reconcile_family(job: Job, registry_path: Path | None) -> None:
    """Import verified owned declarations; SQLite tombstones remain authoritative."""
    from .job_registry import record_job, registry_access_disabled
    if CURRENT.get() is not None or registry_access_disabled() or not job.run_directory:
        return
    family = Family(Path(job.run_directory))
    if not family.index.exists():
        return
    members = family.tree(job.id)
    identifiers = {member.id for member in members}
    for member in members:
        if member.id != job.id and member.metadata.get("parent_job_id") not in identifiers:
            raise ValueError("Unverified execution family ownership")
        if member.id != job.id:
            record_job(member, registry_path=registry_path)
