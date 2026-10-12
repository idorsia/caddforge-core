"""Backend interfaces for executing workflows."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Iterable, Protocol

from .job import Job, JobStatus
from .result import Result


class JobHandle(Protocol):
    """Opaque handle returned by backends to track execution.

    Attributes:
        job_id: CADDForge job identifier corresponding to the submitted job.
    """

    job_id: str


class Backend(ABC):
    """Abstract compute backend."""

    name: str

    @abstractmethod
    def submit(self, job: Job, run_callable: Callable[[Job], Result]) -> JobHandle:
        """Submit a job for execution using the provided callable.

        Args:
            job: Job metadata to register and execute.
            run_callable: Callable that performs the work and returns a Result.

        Returns:
            JobHandle: Backend-specific handle for tracking execution.
        """

    def submit_shell_commands(self, job: Job, commands: Iterable[str]) -> JobHandle:
        """Submit a shell-command job if the backend supports it.

        Args:
            job: Job metadata to register and execute.
            commands: Shell commands to execute in order.

        Returns:
            JobHandle: Backend-specific handle for tracking execution.

        Raises:
            NotImplementedError: If the backend does not implement shell jobs.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support shell-command jobs.")

    @abstractmethod
    def query_status(self, handle: JobHandle) -> JobStatus:
        """Return current status of a submitted job.

        Args:
            handle: Backend-specific job handle.

        Returns:
            JobStatus: Current status for the job.
        """

    @abstractmethod
    def cancel(self, handle: JobHandle) -> None:
        """Cancel a submitted job if supported.

        Args:
            handle: Backend-specific job handle.
        """
