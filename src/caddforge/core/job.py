"""Job representation and statuses."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
from pathlib import Path
from typing import Any, Optional


class JobStatus(str, Enum):
    """Enumeration of job lifecycle states."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass
class Job:
    """Canonical representation of a workflow execution.

    Args:
        id: Unique job identifier.
        tool_name: Registered tool name (without section).
        backend: Backend name used to execute the job.
        status: Current job status.
        created_at: Timestamp when the job was created.
        started_at: Timestamp when execution began.
        finished_at: Timestamp when execution completed.
        run_directory: Path to the job run directory.
        metadata: Tool/backend-specific metadata.
    """

    id: str
    tool_name: str
    backend: str = "unsubmitted"
    status: JobStatus = JobStatus.PENDING
    created_at: datetime = field(default_factory=lambda: datetime.now().astimezone())
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    run_directory: Optional[Path] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize job metadata to a JSON-friendly dict.

        Returns:
            dict[str, Any]: Serialized metadata suitable for JSON encoding.
        """
        return {
            "job_id": self.id,
            "tool_name": self.tool_name,
            "backend": self.backend,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "run_directory": str(self.run_directory) if self.run_directory else None,
            "metadata": self.metadata,
        }

    @classmethod
    def from_metadata_dict(cls, data: dict[str, Any]) -> "Job":
        """Deserialize job metadata produced by `to_metadata_dict`.

        Args:
            data: Serialized job metadata.

        Returns:
            Job: Deserialized Job instance.
        """
        return cls(
            id=data["job_id"],
            tool_name=data["tool_name"],
            backend=data["backend"],
            status=JobStatus(data["status"]),
            created_at=datetime.fromisoformat(data["created_at"]),
            started_at=datetime.fromisoformat(data["started_at"]) if data.get("started_at") else None,
            finished_at=datetime.fromisoformat(data["finished_at"])
            if data.get("finished_at")
            else None,
            run_directory=Path(data["run_directory"]) if data.get("run_directory") else None,
            metadata=data.get("metadata", {}),
        )

    def save_metadata(self, path: Path) -> None:
        """Persist job metadata to disk.

        Args:
            path: Target metadata JSON file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(self.to_metadata_dict(), file, indent=2)
