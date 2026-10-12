"""Core abstractions for the CADDForge toolbox."""

from .backend import Backend, JobHandle
from .artifact_sync import ArtifactCopy, ArtifactSyncQueue, ArtifactSyncReport
from .artifacts import (
    ArtifactKind,
    ArtifactRef,
    InputCompressionPolicy,
    InputPort,
    OutputPort,
    SplitContract,
)
from .backends import LocalBackend, LocalJobHandle, SlurmBackend, SlurmJobHandle
from .compression import (
    finalize_output,
    is_gzip_file,
    is_gzip_path,
    logical_name,
    logical_suffix,
    materialize_uncompressed,
    smart_open,
    strip_gz,
    with_gz,
)
from .dataset import Dataset, MoleculeSet
from .execution import (
    BackendOptions,
    ShellChildJobSpec,
    build_backend,
    prepare_runtime_callable,
    resolve_existing_config_paths,
    submit_prepared_workflow_job,
    submit_workflow,
    submit_shell_child_jobs,
)
from .job import Job, JobStatus
from .log_sync import LogSync, LogSyncReport
from .job_registry import (
    DEFAULT_REGISTRY_PATH,
    get_job,
    initialize_registry,
    list_jobs,
    record_job,
    update_status,
)
from .model import Model
from .result import Result
from .runtime_context import RuntimeContext
from .runtime_inputs import materialize_gzip_input
from .status_refresh import get_refreshed_job, refresh_job_status, refresh_jobs_status
from .tool import ToolPlugin, ToolSpec
from .workflow import Workflow

__all__ = [
    "Backend",
    "ArtifactCopy",
    "ArtifactSyncQueue",
    "ArtifactSyncReport",
    "ArtifactKind",
    "ArtifactRef",
    "InputCompressionPolicy",
    "InputPort",
    "OutputPort",
    "SplitContract",
    "Job",
    "JobHandle",
    "JobStatus",
    "LogSync",
    "LogSyncReport",
    "Dataset",
    "MoleculeSet",
    "Model",
    "Result",
    "RuntimeContext",
    "materialize_gzip_input",
    "Workflow",
    "ToolPlugin",
    "ToolSpec",
    "LocalBackend",
    "LocalJobHandle",
    "BackendOptions",
    "ShellChildJobSpec",
    "build_backend",
    "prepare_runtime_callable",
    "resolve_existing_config_paths",
    "submit_prepared_workflow_job",
    "submit_workflow",
    "submit_shell_child_jobs",
    "initialize_registry",
    "record_job",
    "update_status",
    "get_job",
    "list_jobs",
    "DEFAULT_REGISTRY_PATH",
    "SlurmBackend",
    "SlurmJobHandle",
    "refresh_job_status",
    "refresh_jobs_status",
    "get_refreshed_job",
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
