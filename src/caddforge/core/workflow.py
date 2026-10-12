"""Workflow abstraction."""

from __future__ import annotations

from abc import ABC, abstractmethod

from .job import Job
from .result import Result
from .runtime_context import RuntimeContext


class Workflow(ABC):
    """Abstract workflow run by CADDForge tools."""

    tool_name: str

    @abstractmethod
    def prepare_job(self) -> Job:
        """Build a job object with metadata and paths.

        Returns:
            Job: Prepared job instance ready for submission.
        """

    @abstractmethod
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Execute the workflow logic and return a result.

        Args:
            job: Job metadata for the execution.
            context: Backend-neutral runtime details supplied by the executor.

        Returns:
            Result: Standardized workflow result.
        """
