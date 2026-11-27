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

    def submit_dependent(
        self,
        job: Job,
        run_callable: Callable[[Job], Result],
        dependencies: tuple[JobHandle, ...] = (),
        *,
        require_success: bool = True,
    ) -> JobHandle:
        """Submit with backend-owned dependency semantics when supported."""
        if dependencies:
            raise NotImplementedError(f"{type(self).__name__} does not support queued dependencies")
        return self.submit(job, run_callable)

    def submit_bulk(
        self, entries: list[tuple[Job, Callable[[Job], Result]]], *,
        max_concurrent: int | None = None, task_limit: int = 1000,
    ) -> dict[str, JobHandle]:
        """Submit independent work; backends may optimize its transport."""
        return {job.id: self.submit(job, run) for job, run in entries}

    def restore_handle(self, job: Job) -> JobHandle | None:
        """Restore an execution handle from durable job evidence."""
        raise NotImplementedError(f"{type(self).__name__} cannot restore execution handles")

    def observe_status(self, job: Job) -> JobStatus | None:
        """Return observed state, preserving uncertainty as None."""
        handle = self.restore_handle(job)
        return self.query_status(handle) if handle is not None else None

    def cancel_job(self, job: Job) -> None:
        """Cancel through the backend's durable handle implementation."""
        handle = self.restore_handle(job)
        if handle is None:
            raise RuntimeError(f"No execution handle for job {job.id}")
        self.cancel(handle)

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
