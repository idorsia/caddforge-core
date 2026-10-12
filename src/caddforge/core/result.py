"""Result model shared across tools."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from .job import JobStatus


@dataclass
class Result:
    """Standardized result object produced by workflows.

    Args:
        job_id: Job identifier.
        tool_name: Tool name that produced the result.
        status: Completion status for the job.
        metrics: Tool-defined metrics (simple scalar values).
        paths: Paths to key output artifacts.
        extra: Tool-defined extra metadata payload.
    """

    job_id: str
    tool_name: str
    status: JobStatus
    metrics: dict[str, float | int | str] = field(default_factory=dict)
    paths: dict[str, Path] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary.

        Returns:
            dict[str, Any]: Serialized representation of the result.
        """
        return {
            "job_id": self.job_id,
            "tool_name": self.tool_name,
            "status": self.status.value,
            "metrics": self.metrics,
            "paths": {key: str(path) for key, path in self.paths.items()},
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Result":
        """Construct a Result from a dictionary representation.

        Args:
            data: Serialized result dictionary.

        Returns:
            Result: Deserialized Result instance.
        """
        return cls(
            job_id=data["job_id"],
            tool_name=data["tool_name"],
            status=JobStatus(data["status"]),
            metrics=data.get("metrics", {}),
            paths={key: Path(value) for key, value in data.get("paths", {}).items()},
            extra=data.get("extra", {}),
        )

    def save(self, path: Path) -> None:
        """Persist result to disk as JSON.

        Args:
            path: Target JSON file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2)
