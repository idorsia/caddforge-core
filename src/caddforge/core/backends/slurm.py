"""Slurm backend for submitting jobs to a cluster login node."""

from __future__ import annotations

import hashlib
import json
import re
import logging
import shlex
import shutil
import subprocess
import sys
import textwrap
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Iterator

from ..backend import Backend, JobHandle
from ..env_pack import (
    read_sha256_sidecar,
    shared_packaging_lock_if_present,
    sidecar_path_for,
)
from ..filesystem import best_effort_chmod
from ..execution_state import begin_attempt, restore_handle, save_handle, set_phase, read_state
from ..job import Job, JobStatus
from ..job_registry import get_job, record_job, update_status
from ..result import Result

try:  # pragma: no cover - optional dependency
    import cloudpickle as pickle  # type: ignore
except Exception:  # pragma: no cover - fallback if cloudpickle is unavailable
    import pickle  # type: ignore

logger = logging.getLogger(__name__)

_SCRATCH_CLEANUP = 'cleanup() { if [[ ! -f "$SLURM_TMPDIR/.caddforge-retain" ]]; then rm -rf "$SLURM_TMPDIR" 2>/dev/null || true; fi; }'
_ENV_CACHE_MAX_AGE_DAYS = 14
_ENV_CACHE_LOCK_TIMEOUT_SECONDS = 30 * 60


@contextmanager
def _suppress_callable_registry_path(run_callable: Callable[[Job], Result]) -> Iterator[None]:
    """Serialize bound workflow callables without a worker-side registry path."""
    restored: list[tuple[object, object]] = []
    wrapped_callable = getattr(run_callable, "run_callable", None)
    candidates = [
        run_callable,
        getattr(run_callable, "__self__", None),
        wrapped_callable,
        getattr(wrapped_callable, "__self__", None),
    ]
    bound_self = getattr(wrapped_callable or run_callable, "__self__", None)
    if getattr(bound_self, "registry_coordinator", False):
        # Retain the logical registry location for resume fingerprints, while
        # slurm_runner still disables SQLite and the coordinator uses job files.
        yield
        return
    if bound_self is not None:
        candidates.append(getattr(bound_self, "config", None))
    for candidate in candidates:
        if candidate is None or not hasattr(candidate, "registry_path"):
            continue
        try:
            value = getattr(candidate, "registry_path")
            setattr(candidate, "registry_path", None)
        except Exception:
            continue
        restored.append((candidate, value))
    try:
        yield
    finally:
        for candidate, value in reversed(restored):
            try:
                setattr(candidate, "registry_path", value)
            except Exception:
                logger.debug("Failed to restore registry_path on %r", candidate, exc_info=True)


@lru_cache(maxsize=32)
def _sha256_for_file_version(
    path_value: str,
    size: int,
    mtime_ns: int,
    ctime_ns: int,
) -> str:
    """Hash one observed version of a file and memoize it within the submit process."""
    del size, mtime_ns, ctime_ns
    digest = hashlib.sha256()
    path = Path(path_value)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SubmissionRejectedError(RuntimeError):
    """Slurm explicitly rejected a submission; no execution was accepted."""


class SlurmJobHandle:
    """Handle for jobs submitted through Slurm.

    Args:
        job_id: CADDForge job identifier.
        slurm_job_id: Slurm-assigned job id.
    """

    def __init__(self, job_id: str, slurm_job_id: str):
        """Initialize a SlurmJobHandle.

        Args:
            job_id: CADDForge job identifier.
            slurm_job_id: Slurm-assigned job id.
        """
        self.job_id = job_id
        self.slurm_job_id = slurm_job_id


# Match env_cache._writable_directory without relying on a system Python.
_PRIVATE_CACHE = r"""
private_cache_dir() {
  local target="$1" item mode owner
  [[ "$target" = /* && "$(realpath -m -- "$target")" = "$target" ]] || return 1
  item="$target"
  while [[ "$item" != / ]]; do
    if [[ -e "$item" || -L "$item" ]]; then
      [[ -d "$item" && ! -L "$item" ]] || return 1
      read -r owner mode < <(stat -c '%u %a' -- "$item") || return 1
      (( owner == EUID || owner == 0 )) || return 1
      if (( 8#$mode & 0022 )); then
        [[ "$item" != "$target" ]] && (( 8#$mode & 01000 )) || return 1
      fi
    fi
    item="$(dirname -- "$item")"
  done
  (umask 077; mkdir -p -- "$target") || return 1
  [[ -O "$target" && -w "$target" && -x "$target" && ! -L "$target" ]]
}
""".strip().splitlines()


class SlurmBackend(Backend):
    """Backend that submits jobs to Slurm via `sbatch`.

    The backend writes a small payload and shell script into the run directory, uses `sbatch`
    to submit it, and relies on `sacct`/`squeue` for status tracking. The actual execution
    of the workflow callable happens inside `slurm_runner.py` which is launched on the
    compute node.
    """

    name = "slurm"

    def __init__(
        self,
        runs_root: Path | str = Path("runs"),
        python_executable: str | None = None,
        registry_path: Path | None = None,
        sbatch_options: Iterable[str] | None = None,
        setup_commands: Iterable[str] | None = None,
        nodes: int = 1,
        ntasks: int = 1,
        cpus_per_task: int = 1,
        sbatch_path: str = "sbatch",
        sacct_path: str = "sacct",
        squeue_path: str = "squeue",
        scancel_path: str = "scancel",
        env_pack_path: Path | None = None,
        env_cache_enabled: bool = True,
        env_cache_dir: Path | None = None,
    ) -> None:
        """Initialize a Slurm backend.

        Args:
            runs_root: Root directory for run outputs.
            python_executable: Python executable to use inside the Slurm job.
            registry_path: Optional path to job registry SQLite file.
            sbatch_options: Extra sbatch options to append.
            setup_commands: Shell commands to run before execution.
            sbatch_path: Path/name of the `sbatch` command.
            sacct_path: Path/name of the `sacct` command.
            squeue_path: Path/name of the `squeue` command.
            scancel_path: Path/name of the `scancel` command.
            env_pack_path: Optional packed Conda environment available to compute nodes.
            env_cache_enabled: Whether to reuse unpacked environments in node-local scratch.
            env_cache_dir: Optional compute-node cache root override.
        """
        self.runs_root = Path(runs_root).expanduser().resolve()
        self.python_executable = python_executable or sys.executable
        if registry_path is None:
            self.registry_path = (self.runs_root / "job_registry.sqlite").resolve()
        else:
            self.registry_path = Path(registry_path).expanduser().resolve()
        self.sbatch_options = list(sbatch_options) if sbatch_options else []
        self.setup_commands = list(setup_commands) if setup_commands else []
        self.nodes = nodes
        self.ntasks = ntasks
        self.cpus_per_task = cpus_per_task
        self.sbatch_path = sbatch_path
        self.sacct_path = sacct_path
        self.squeue_path = squeue_path
        self.scancel_path = scancel_path
        self.env_pack_path = Path(env_pack_path).expanduser().resolve() if env_pack_path else None
        self.env_cache_enabled = env_cache_enabled
        self.env_cache_dir = Path(env_cache_dir).expanduser() if env_cache_dir else None
        self._env_pack_sha256: str | None = None
        self._env_cache_key: str | None = None
        self._env_pack_digest_source: str | None = None

    def submit(self, job: Job, run_callable: Callable[[Job], Result]) -> JobHandle:
        """Submit a job script to Slurm and return its handle.

        Args:
            job: Job metadata to execute.
            run_callable: Callable that performs the work and returns a Result.

        Returns:
            JobHandle: Handle for tracking the Slurm job.
        """
        self._assert_slurm_available()
        run_dir = self._prepare_run_directory(job)
        job.backend = self.name
        begin_attempt(job)
        payload_path = run_dir / "slurm_payload.pkl"
        script_path = run_dir / "slurm_job.sh"
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        self._prepare_env_pack(job)

        # Persist initial metadata and registry entry before submission.
        job.status = JobStatus.PENDING
        job.save_metadata(run_dir / "metadata.json")
        if job.metadata.get("job_kind")=="pipeline":
            from ..execution_family import Family
            family=Family(run_dir)
            if job.id in family.entries():
                family.record(job)
        record_job(job, registry_path=self.registry_path)

        self._write_payload(payload_path, job, run_callable)
        self._write_script(script_path, payload_path, run_dir)

        set_phase(job, "submitting")
        original_options=self.sbatch_options
        if job.metadata.get("host_compute"):
            self.sbatch_options=[*original_options,"--job-name=cf-"+job.metadata["attempt_id"]]
        try:
            slurm_job_id = self._submit_script(script_path, run_dir)
        except SubmissionRejectedError:
            set_phase(job, "rejected")
            raise
        finally:
            self.sbatch_options=original_options
        # Keep the submission intent if acknowledgement/handle persistence fails.
        save_handle(job, slurm_job_id=slurm_job_id)
        job.metadata.setdefault("backend", self.name)
        record_job(job, registry_path=self.registry_path)

        return SlurmJobHandle(job.id, slurm_job_id)

    def submit_shell_commands(self, job: Job, commands: Iterable[str]) -> SlurmJobHandle:
        """Submit a plain shell-command job to Slurm without Python payload execution.

        This is useful for lightweight checks where compute nodes may not have
        a CADDForge installation available.

        Args:
            job: Job metadata to execute.
            commands: Shell commands to execute on the compute node.

        Returns:
            SlurmJobHandle: Handle for tracking the Slurm job.
        """
        self._assert_slurm_available()
        run_dir = self._prepare_run_directory(job)
        script_path = run_dir / "slurm_job.sh"
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        self._prepare_env_pack(job)

        # Persist initial metadata and registry entry before submission.
        job.status = JobStatus.PENDING
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.registry_path)

        self._write_shell_script(script_path, run_dir, commands)

        slurm_job_id = self._submit_script(script_path, run_dir)
        job.metadata["slurm_job_id"] = slurm_job_id
        job.metadata.setdefault("backend", self.name)
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.registry_path)
        return SlurmJobHandle(job.id, slurm_job_id)

    def submit_bulk(self, entries: list[tuple[Job, Callable[[Job], Result]]], *,
                    max_concurrent: int | None = None, task_limit: int = 1000) -> dict[str, SlurmJobHandle]:
        """Submit independent prepared callables as bounded, journalled arrays.

        Later array groups wait for earlier groups, preserving a global concurrency
        limit. Never retry an unacknowledged sbatch invocation here.
        """
        from ..filesystem import atomic_write_json
        self._assert_slurm_available()
        if task_limit < 1 or (max_concurrent is not None and max_concurrent < 1):
            raise ValueError("Array limits must be positive")
        if any(o.startswith(("--array", "-a", "--dependency")) for o in self.sbatch_options):
            raise ValueError("Array/dependency options are owned by bulk submission")
        control = shutil.which("scontrol")
        if control:
            try:
                response = subprocess.run([control, "show", "config"], capture_output=True, text=True, timeout=10)
                if response.returncode == 0:
                    for pattern in (r"MaxArraySize\s*=\s*(\d+)", r"max_array_tasks=(\d+)"):
                        match = re.search(pattern, response.stdout)
                        if match:
                            task_limit = min(task_limit, int(match[1]))
            except (OSError, subprocess.TimeoutExpired):
                pass  # Explicit configured cap remains authoritative if discovery is unavailable.
        if task_limit < 1:
            raise ValueError("Slurm job arrays are disabled on this cluster")
        handles = {}
        predecessor = None
        for offset in range(0, len(entries), task_limit):
            group = entries[offset:offset + task_limit]
            scripts = []
            for job, run in group:
                root = self._prepare_run_directory(job)
                job.backend = self.name
                begin_attempt(job)
                self._prepare_env_pack(job)
                payload = root / "slurm_payload.pkl"
                script = root / "slurm_job.sh"
                self._write_payload(payload, job, run)
                self._write_script(script, payload, root)
                scripts.append(str(script))
                record_job(job, registry_path=self.registry_path)
            root = Path(group[0][0].run_directory)
            journal = root / "array-submission.json"
            intent = {"version": 1, "phase": "prepared", "tasks": [j.id for j, _ in group], "scripts": scripts,
                      "attempts": {j.id: j.metadata["attempt_id"] for j, _ in group}}
            atomic_write_json(journal, intent)
            dispatcher = root / "slurm_array.sh"
            # bash case dispatch avoids evaluating any manifest values as shell code.
            lines = ["#!/bin/bash", f"#SBATCH --nodes={self.nodes}",
                     f"#SBATCH --ntasks={self.ntasks}", f"#SBATCH --cpus-per-task={self.cpus_per_task}",
                     "set -euo pipefail", 'case "$SLURM_ARRAY_TASK_ID" in']
            for index, (job, _) in enumerate(group):
                directory = Path(job.run_directory)
                lines.append(f"{index}) exec bash {shlex.quote(scripts[index])} >{shlex.quote(str(directory / 'stdout.log'))} 2>{shlex.quote(str(directory / 'stderr.log'))} ;;")
            lines.extend(['*) exit 64 ;;', 'esac'])
            dispatcher.write_text("\n".join(lines) + "\n")
            original = self.sbatch_options
            self.sbatch_options = [*original, "--output=" + str(root / "array_%A_%a.stdout.log"),
                                  "--error=" + str(root / "array_%A_%a.stderr.log"),
                                  f"--array=0-{len(group)-1}" + (f"%{max_concurrent}" if max_concurrent else "")]
            if predecessor:
                self.sbatch_options.append(f"--dependency=afterany:{predecessor}")
            try:
                for job, _ in group:
                    set_phase(job, "submitting", array_intent=str(journal))
                intent["phase"] = "submitting"
                atomic_write_json(journal, intent)
                identifier = self._submit_script(dispatcher, root)
                intent.update(phase="acknowledged", slurm_array_job_id=identifier)
                atomic_write_json(journal, intent)
                for index, (job, _) in enumerate(group):
                    task_id = f"{identifier}_{index}"
                    save_handle(job, slurm_job_id=task_id, slurm_array_job_id=identifier, slurm_array_task_id=index)
                    record_job(job, registry_path=self.registry_path)
                    handles[job.id] = SlurmJobHandle(job.id, task_id)
                predecessor = identifier
            except SubmissionRejectedError as error:
                from ..lifecycle import persist_result
                intent.update(phase="rejected", error=str(error))
                atomic_write_json(journal, intent)
                for job, _ in group:
                    set_phase(job, "rejected")
                    persist_result(job, Result(job.id, job.tool_name, JobStatus.FAILED,
                                   extra={"submission_error": str(error)}), registry_path=self.registry_path)
                raise
            finally:
                self.sbatch_options = original
        return handles

    def restore_handle(self, job: Job) -> SlurmJobHandle | None:
        restore_handle(job)
        identifier = job.metadata.get("slurm_job_id")
        if not identifier:
            state = read_state(job)
            if job.metadata.get("host_compute") and state.get("phase") in {"submitting","uncertain"}:
                identifier=self.find_attempt(state["attempt_id"])
                if identifier:
                    save_handle(job,slurm_job_id=identifier)
            intent_path = state.get("array_intent")
            if intent_path:
                path = Path(intent_path)
                family = Path(job.run_directory).resolve().parent
                if path.is_symlink() or not path.resolve().is_relative_to(family):
                    raise ValueError("Array acknowledgement escapes its task family")
                if path.stat().st_size > 16 * 1024 * 1024:
                    raise ValueError("Array acknowledgement exceeds inspection budget")
                intent = json.loads(path.read_text())
                if (intent.get("phase") == "acknowledged" and
                    intent.get("attempts", {}).get(job.id) == state.get("attempt_id")):
                    index = intent["tasks"].index(job.id)
                    expected_script = Path(job.run_directory).resolve() / "slurm_job.sh"
                    if Path(intent["scripts"][index]).resolve() != expected_script:
                        raise ValueError("Array acknowledgement task mapping changed")
                    array_id = str(intent["slurm_array_job_id"])
                    if not array_id.isdigit():
                        raise ValueError("Invalid acknowledged Slurm array identifier")
                    identifier = f"{array_id}_{index}"
                    save_handle(job, slurm_job_id=identifier, slurm_array_job_id=array_id, slurm_array_task_id=index)
        return SlurmJobHandle(job.id, str(identifier)) if identifier else None

    def find_attempt(self, attempt: str) -> str | None:
        """Adopt one exact allocation match. Missing observations prove nothing."""
        import getpass
        name="cf-"+attempt
        user=getpass.getuser()
        matches=set()
        for command in ([self.squeue_path,"-h","-u",user,"-n",name,"-o","%i|%j"],
                        [self.sacct_path,"-X","-n","-P","-u",user,"--name",name,"-S","now-30days","-o","JobIDRaw,JobName"]):
            try:
                response=subprocess.run(command,capture_output=True,text=True,timeout=10)
            except (OSError,subprocess.TimeoutExpired):
                return None
            if response.returncode:
                return None
            for row in response.stdout.splitlines():
                number,_,label=row.strip().partition("|")
                if number.isdecimal() and label==name:
                    matches.add(number)
        return matches.pop() if len(matches)==1 else None

    def observe_status(self, job: Job) -> JobStatus | None:
        handle = self.restore_handle(job)
        if handle is None:
            return None
        try:
            state = self._query_sacct(handle.slurm_job_id) or self._query_squeue(handle.slurm_job_id)
        except (OSError,subprocess.TimeoutExpired):
            return None
        return self._observed_state(state,strict=bool(job.metadata.get("host_compute")))

    def _observed_state(self, state:str|None, *, strict:bool)->JobStatus|None:
        """Unrecognized scheduler extensions are never terminal evidence for Host jobs."""
        if state and not state.strip():
            return None
        if state and strict:
            native=state.split()[0].split("+")[0].upper()
            if native in {"REQUEUED","REQUEUE_HOLD","REQUEUE_FED","SPECIAL_EXIT"}:
                return JobStatus.PENDING
            if native in {"SIGNALING","STAGE_OUT","STOPPED"}:
                return JobStatus.RUNNING
            if self._map_slurm_state(state)==JobStatus.FAILED and native not in {
                "FAILED","BOOT_FAIL","DEADLINE","NODE_FAIL","OUT_OF_MEMORY","TIMEOUT","PREEMPTED","REVOKED"}:
                return None
        return self._map_slurm_state(state) if state else None

    def observe_statuses(self, jobs: list[Job]) -> dict[str, JobStatus | None]:
        """Read bounded scheduler batches without one subprocess per graph task."""
        handles = {job.id: self.restore_handle(job) for job in jobs}
        result = {job.id: None for job in jobs}
        identifiers = list(dict.fromkeys(h.slurm_job_id for h in handles.values() if h is not None))
        strict=any(j.metadata.get("host_compute") for j in jobs)
        states = {}
        for start in range(0, len(identifiers), 500):
            batch = identifiers[start : start + 500]
            try:
                accounting = subprocess.run(
                    [
                        self.sacct_path,
                        "--noheader",
                        "--array", "--format=JobID%100,State",
                        "--jobs",
                        ",".join(batch),
                        "--parsable2",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if accounting.returncode == 0:
                    for line in accounting.stdout.splitlines():
                        pieces = line.strip().split("|")
                        if len(pieces) >= 2 and pieces[0] in batch:
                            states[pieces[0]] = self._observed_state(pieces[1], strict=strict)
                missing = [identifier for identifier in batch if identifier not in states]
                if missing:
                    queued = subprocess.run(
                        [self.squeue_path, "--array", "-h", "-j", ",".join(missing), "-o", "%i|%T"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    if queued.returncode == 0:
                        for line in queued.stdout.splitlines():
                            pieces = line.strip().split("|")
                            if len(pieces) == 2 and pieces[0] in missing:
                                states[pieces[0]] = self._observed_state(pieces[1], strict=strict)
            except (OSError, subprocess.TimeoutExpired):
                continue  # Missing observations remain uncertain.
        for identifier, handle in handles.items():
            if handle is not None:
                result[identifier] = states.get(handle.slurm_job_id)
        return result

    def submit_dependent(
        self,
        job: Job,
        run_callable: Callable[[Job], Result],
        dependencies: tuple[JobHandle, ...] = (),
        *,
        require_success: bool = True,
    ) -> JobHandle:
        original = self.sbatch_options
        if dependencies:
            if any(option.startswith("--dependency") for option in original):
                raise ValueError("Explicit sbatch dependencies conflict with graph dependencies")
            condition = "afterok" if require_success else "afterany"
            identifiers = ":".join(str(handle.slurm_job_id) for handle in dependencies)
            self.sbatch_options = [
                *original,
                f"--dependency={condition}:{identifiers}",
                "--kill-on-invalid-dep=yes",
            ]
        try:
            return self.submit(job, run_callable)
        finally:
            self.sbatch_options = original

    def query_status(self, handle: SlurmJobHandle, *, persist: bool = True) -> JobStatus:
        """Return the Slurm-derived status for a job.

        Args:
            handle: Slurm job handle.
            persist: Whether to persist the queried status to the registry.

        Returns:
            JobStatus: Mapped CADDForge job status.
        """
        slurm_state = self._query_sacct(handle.slurm_job_id) or self._query_squeue(
            handle.slurm_job_id
        )
        status = self._map_slurm_state(slurm_state) if slurm_state else JobStatus.PENDING

        if persist and self.registry_path:
            update_status(handle.job_id, status, registry_path=self.registry_path)
            self._sync_metadata_file(handle.job_id)
        return status

    def query_start_time(self, handle: SlurmJobHandle) -> datetime | None:
        """Return the Slurm-derived start time for a job, if available.

        Args:
            handle: Slurm job handle.

        Returns:
            datetime | None: Start time if available.
        """
        return self._query_sacct_start_time(handle.slurm_job_id) or self._query_squeue_start_time(
            handle.slurm_job_id
        )

    def cancel(self, handle: SlurmJobHandle, *, persist: bool=True) -> None:
        """Cancel a submitted Slurm job.

        Args:
            handle: Slurm job handle.

        Raises:
            RuntimeError: If the Slurm cancellation fails.
        """
        result = subprocess.run(
            [self.scancel_path, handle.slurm_job_id],
            capture_output=True, timeout=15,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Failed to cancel Slurm job {handle.slurm_job_id}: {result.stderr}")
        if persist and self.registry_path:
            update_status(handle.job_id, JobStatus.CANCELLED, registry_path=self.registry_path)
            self._sync_metadata_file(handle.job_id)

    def _sync_metadata_file(self, job_id: str) -> None:
        """Mirror registry status into run_dir/metadata.json when possible.

        Slurm polling updates the SQLite registry, but users often inspect
        metadata.json directly. Keep both representations aligned.
        """
        try:
            job = get_job(job_id, registry_path=self.registry_path)
            if not job or not job.run_directory:
                return
            run_dir = Path(job.run_directory).expanduser().resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
            job.save_metadata(run_dir / "metadata.json")
        except Exception:
            # Best-effort only; registry remains source of truth during polling.
            return

    def _prepare_run_directory(self, job: Job) -> Path:
        """Determine and create the run directory for a job.

        Args:
            job: Job metadata object.

        Returns:
            Path: Run directory path.
        """
        if job.run_directory:
            run_dir = Path(job.run_directory)
        else:
            date_prefix = datetime.now().astimezone().strftime("%Y-%m-%d")
            run_dir = self.runs_root / date_prefix / job.id
        run_dir = run_dir.resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        job.run_directory = run_dir
        return run_dir

    def _write_payload(self, path: Path, job: Job, run_callable: Callable[[Job], Result]) -> None:
        """Serialize the job and callable for execution on the compute node.

        Args:
            path: Output payload file path.
            job: Job metadata.
            run_callable: Callable to execute on the node.
        """
        job.backend = self.name
        with _suppress_callable_registry_path(run_callable):
            payload = {
                "job": job.to_metadata_dict(),
                "run_callable": run_callable,
                "registry_path": None,
            }
            with path.open("wb") as handle:
                pickle.dump(payload, handle)

    def _write_script(self, path: Path, payload_path: Path, run_dir: Path) -> None:
        """Create the sbatch-wrapped shell script that invokes the runner module.

        Args:
            path: Output script file path.
            payload_path: Serialized payload path.
            run_dir: Run directory for logs and outputs.
        """
        lines = [
            "#!/bin/bash",
            f"#SBATCH --nodes={self.nodes}",
            f"#SBATCH --ntasks={self.ntasks}",
            f"#SBATCH --cpus-per-task={self.cpus_per_task}",
            "set -euo pipefail",
            "",
            "# Resolve a job-private scratch directory.",
            "# Do not trust an inherited SLURM_TMPDIR from a submitting Slurm job.",
            "# Prefer shared scratch roots and user subdirectories before /tmp.",
            'SCRATCH_BASE=""',
            "for d in /scratch /localscratch /local; do",
            '  for candidate in "$d" "$d/${USER:-}"; do',
            '    if [[ -n "$candidate" && -d "$candidate" && -w "$candidate" ]]; then',
            '      SCRATCH_BASE="$candidate"',
            "      break 2",
            "    fi",
            "  done",
            "done",
            'if [[ -z "$SCRATCH_BASE" && -d /tmp && -w /tmp ]]; then',
            '  SCRATCH_BASE="/tmp"',
            "fi",
            'SLURM_TMPDIR="${SCRATCH_BASE:-/tmp}/slurm_${USER:-unknown}_${SLURM_JOB_ID:-manual_$$}"',
            "export SLURM_TMPDIR",
            'export CADD_FORGE_SCRATCH_DIR="$SLURM_TMPDIR"',
            'mkdir -p -m 700 "$SLURM_TMPDIR"',
            "",
            'CADD_FORGE_TMP="$SLURM_TMPDIR/caddforge"',
            'mkdir -p "$CADD_FORGE_TMP"',
            'if [[ -z "${HOME:-}" || ! -w "${HOME:-/nonexistent}" ]]; then',
            '  export HOME="$CADD_FORGE_TMP/home"',
            "fi",
            'export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CADD_FORGE_TMP/xdg/cache}"',
            'export XDG_DATA_HOME="${XDG_DATA_HOME:-$CADD_FORGE_TMP/xdg/data}"',
            'export XDG_STATE_HOME="${XDG_STATE_HOME:-$CADD_FORGE_TMP/xdg/state}"',
            'export TORCHANI_CACHE_DIR="${TORCHANI_CACHE_DIR:-$CADD_FORGE_TMP/torchani}"',
            'mkdir -p "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$TORCHANI_CACHE_DIR"',
            "",
            _SCRATCH_CLEANUP,
            "trap cleanup EXIT",
            *self.setup_commands,
            f'cd "{run_dir}"',
            f'"{self.python_executable}" -m caddforge.core.backends.slurm_runner --payload "{payload_path}"',
        ]
        script = textwrap.dedent("\n".join(lines) + "\n")
        path.write_text(script, encoding="utf-8")
        self._finalize_script_permissions(path)

    def _prepare_env_pack(self, job: Job) -> None:
        """Prepare env-pack setup commands and provenance before submission."""
        if self.env_pack_path is None:
            return
        reviewed = job.metadata.get("host_compute")
        if reviewed:
            self._env_pack_sha256 = reviewed["pack"]["sha256"]
            self._env_pack_digest_source="review"
            self._env_cache_key=self._build_env_cache_key(self.env_pack_path.name,self._env_pack_sha256)
        if self.env_cache_enabled and self._env_pack_sha256 is None:
            self._env_pack_sha256, self._env_pack_digest_source = self._resolve_env_pack_digest(
                self.env_pack_path
            )
            self._env_cache_key = self._build_env_cache_key(
                self.env_pack_path.name, self._env_pack_sha256
            )
        self.setup_commands = self._env_pack_setup_commands(
            self.env_pack_path,
            self._env_pack_sha256 or "",
            self._env_cache_key or "",
        )
        if reviewed:
            self.setup_commands[2:2]=[
                'unset PYTHONPATH PYTHONHOME',
                'export PYTHONNOUSERSITE=1',
                '[[ -n "${SLURM_JOB_ID:-}" ]] || exit 1',
                'echo "$ENV_PACK_SHA256  $ENV_PACK_SOURCE" | sha256sum -c - >/dev/null',
                'export CADDFORGE_PACK_OUTCOME=reused' if self.env_cache_enabled else 'export CADDFORGE_PACK_OUTCOME=private',
            ]
        job.metadata["slurm_env_pack"] = {
            "path": str(self.env_pack_path),
            "sha256": self._env_pack_sha256,
            "digest_source": self._env_pack_digest_source,
            "cache_enabled": self.env_cache_enabled,
            "cache_key": self._env_cache_key,
            "cache_dir": str(self.env_cache_dir) if self.env_cache_dir else None,
        }

    def _resolve_env_pack_digest(self, path: Path) -> tuple[str, str]:
        """Use a managed sidecar when valid, otherwise hash the environment pack."""
        sidecar_path = sidecar_path_for(path)
        with shared_packaging_lock_if_present(path):
            if sidecar_path.exists():
                try:
                    digest = read_sha256_sidecar(path)
                    if not path.is_file():
                        raise ValueError(f"Environment pack does not exist: {path}")
                    return digest, "sidecar"
                except (OSError, ValueError) as exc:
                    logger.warning(
                        "Ignoring invalid Slurm environment-pack sidecar %s and computing "
                        "the archive SHA-256 instead: %s",
                        sidecar_path,
                        exc,
                    )
            return self._sha256_file(path), "computed"

    @staticmethod
    def _sha256_file(path: Path) -> str:
        """Return the SHA-256 digest of a packed environment."""
        try:
            stat = path.stat()
            return _sha256_for_file_version(
                str(path),
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            )
        except OSError as exc:
            raise RuntimeError(f"Cannot read Slurm environment pack {path}: {exc}") from exc

    @staticmethod
    def _build_env_cache_key(filename: str, digest: str) -> str:
        """Build a filesystem-safe cache key from an archive name and digest."""
        from ..env_cache import environment_cache_key

        return environment_cache_key(filename, digest)

    def _env_pack_setup_commands(
        self,
        env_pack_path: Path,
        digest: str,
        cache_key: str,
    ) -> list[str]:
        """Return shell commands that install or acquire a packed environment."""
        source = shlex.quote(str(env_pack_path))
        commands = [
            f"ENV_PACK_SOURCE={source}",
            f"ENV_PACK_SHA256={shlex.quote(digest)}",
        ]
        if not self.env_cache_enabled:
            commands.extend(
                [
                    'CADD_FORGE_ENV_ROOT="$SLURM_TMPDIR/caddforge_env"',
                    'mkdir -p "$CADD_FORGE_ENV_ROOT"',
                    'if [[ -n "$ENV_PACK_SHA256" ]]; then',
                    '  cp -- "$ENV_PACK_SOURCE" "$SLURM_TMPDIR/verified.tar.gz"',
                    '  ENV_PACK_SOURCE="$SLURM_TMPDIR/verified.tar.gz"',
                    '  echo "$ENV_PACK_SHA256  $ENV_PACK_SOURCE" | sha256sum -c - >/dev/null',
                    'fi',
                    'tar -xzf "$ENV_PACK_SOURCE" -C "$CADD_FORGE_ENV_ROOT"',
                    'if [[ -f "$CADD_FORGE_ENV_ROOT/bin/conda-unpack" ]]; then',
                    '  "$CADD_FORGE_ENV_ROOT/bin/python" '
                    '"$CADD_FORGE_ENV_ROOT/bin/conda-unpack" || [[ -z "$ENV_PACK_SHA256" ]]',
                    "fi",
                ]
            )
        else:
            if self.env_cache_dir is None:
                # The shared parent may be owned by the first user who created it
                # without group/other write access. Fall back to a user-owned root,
                # then to job-private scratch, matching default_environment_cache_root.
                cache_root_lines = [
                    'ENV_CACHE_ROOT=""',
                    (
                        'for candidate in "$SCRATCH_BASE/caddforge_environments/${USER:-unknown}" '
                        '"$SCRATCH_BASE/${USER:-unknown}/caddforge_environments"; do'
                    ),
                    (
                        '  if private_cache_dir "$candidate" 2>/dev/null; then'
                    ),
                    '    ENV_CACHE_ROOT="$candidate"',
                    "    break",
                    "  fi",
                    "done",
                    'if [[ -z "$ENV_CACHE_ROOT" ]]; then',
                    '  ENV_CACHE_ROOT="$SLURM_TMPDIR/caddforge_environments"',
                    (
                        '  echo "Node environment cache roots under $SCRATCH_BASE are not '
                        'writable; using job-private $ENV_CACHE_ROOT" >&2'
                    ),
                    "fi",
                ]
            else:
                cache_root_lines = [f"ENV_CACHE_ROOT={shlex.quote(str(self.env_cache_dir))}"]
            max_age_minutes = _ENV_CACHE_MAX_AGE_DAYS * 24 * 60
            timeout = _ENV_CACHE_LOCK_TIMEOUT_SECONDS
            commands.extend(
                [
                    *_PRIVATE_CACHE,
                    *cache_root_lines,
                    'ENV_CACHE_ENVS="$ENV_CACHE_ROOT/environments"',
                    'ENV_CACHE_LOCKS="$ENV_CACHE_ROOT/locks"',
                    'ENV_CACHE_STAGING="$ENV_CACHE_ROOT/staging"',
                    f"ENV_CACHE_KEY={shlex.quote(cache_key)}",
                    'CADD_FORGE_ENV_ROOT="$ENV_CACHE_ENVS/$ENV_CACHE_KEY"',
                    'ENV_CACHE_LOCK="$ENV_CACHE_LOCKS/$ENV_CACHE_KEY.lock"',
                    'for dir in "$ENV_CACHE_ROOT" "$ENV_CACHE_ENVS" "$ENV_CACHE_LOCKS" "$ENV_CACHE_STAGING"; do',
                    '  private_cache_dir "$dir" || { echo "Unsafe environment cache directory" >&2; exit 1; }',
                    'done',
                    '[[ ! -L "$ENV_CACHE_LOCK" && ! -L "$CADD_FORGE_ENV_ROOT" ]] || exit 1',
                    "# Remove expired entries only when no job holds their shared lock.",
                    "while IFS= read -r -d '' marker; do",
                    '  entry="${marker%/.last_used}"',
                    '  entry_key="${entry##*/}"',
                    '  exec {cleanup_fd}>"$ENV_CACHE_LOCKS/$entry_key.lock"',
                    '  if flock -n -x "$cleanup_fd"; then',
                    f'    if [[ -f "$marker" ]] && find "$marker" -mmin '
                    f"+{max_age_minutes} -print -quit | grep -q .; then",
                    '      rm -rf -- "$entry"',
                    "    fi",
                    "  fi",
                    "  exec {cleanup_fd}>&-",
                    f'done < <(find "$ENV_CACHE_ENVS" -mindepth 2 -maxdepth 2 -type f '
                    f"-name .last_used -mmin +{max_age_minutes} -print0 2>/dev/null)",
                    "# File descriptor 9 retains the shared usage lock for the job lifetime.",
                    'exec 9>"$ENV_CACHE_LOCK"',
                    "while true; do",
                    f"  if ! flock -s -w {timeout} 9; then",
                    '    echo "Timed out waiting for cached environment $ENV_CACHE_KEY" >&2',
                    "    exit 1",
                    "  fi",
                    '  if [[ -f "$CADD_FORGE_ENV_ROOT/bin/python" && -x "$CADD_FORGE_ENV_ROOT/bin/python" &&',
                    '        -f "$CADD_FORGE_ENV_ROOT/.caddforge_complete" &&',
                    '        "$(cat "$CADD_FORGE_ENV_ROOT/.caddforge_complete")" '
                    '== "$ENV_PACK_SHA256" ]]; then',
                    "    break",
                    "  fi",
                    "  flock -u 9",
                    f"  if ! flock -x -w {timeout} 9; then",
                    '    echo "Timed out installing cached environment $ENV_CACHE_KEY" >&2',
                    "    exit 1",
                    "  fi",
                    '  if [[ ! -f "$CADD_FORGE_ENV_ROOT/bin/python" || ! -x "$CADD_FORGE_ENV_ROOT/bin/python" ||',
                    '        ! -f "$CADD_FORGE_ENV_ROOT/.caddforge_complete" ||',
                    '        "$(cat "$CADD_FORGE_ENV_ROOT/.caddforge_complete" '
                    '2>/dev/null || true)" != "$ENV_PACK_SHA256" ]]; then',
                    '    rm -rf -- "$CADD_FORGE_ENV_ROOT"',
                    '    export CADDFORGE_PACK_OUTCOME=installed',
                    '    ENV_STAGE="$ENV_CACHE_STAGING/$ENV_CACHE_KEY.${SLURM_JOB_ID:-manual}.$$"',
                    '    rm -rf -- "$ENV_STAGE"',
                    "    (",
                    '      trap \'rm -rf -- "$ENV_STAGE" "$CADD_FORGE_ENV_ROOT"\' EXIT',
                    '      mkdir -p "$ENV_STAGE"',
                    '      ENV_PACK_COPY="$SLURM_TMPDIR/env-pack-$ENV_PACK_SHA256.tar.gz"',
                    '      cp -- "$ENV_PACK_SOURCE" "$ENV_PACK_COPY"',
                    '      ENV_PACK_ACTUAL_SHA256="$(sha256sum "$ENV_PACK_COPY" '
                    "| awk '{print $1}')\"",
                    '      if [[ "$ENV_PACK_ACTUAL_SHA256" != "$ENV_PACK_SHA256" ]]; then',
                    '        echo "Slurm environment pack checksum changed or copy was corrupted" '
                    ">&2",
                    "        exit 1",
                    "      fi",
                    '      tar -xzf "$ENV_PACK_COPY" -C "$ENV_STAGE"',
                    '      if [[ ! -f "$ENV_STAGE/bin/python" || ! -x "$ENV_STAGE/bin/python" ]]; then',
                    '        echo "Packed environment does not contain executable bin/python" >&2',
                    "        exit 1",
                    "      fi",
                    '      mv -- "$ENV_STAGE" "$CADD_FORGE_ENV_ROOT"',
                    '      if [[ -f "$CADD_FORGE_ENV_ROOT/bin/conda-unpack" ]]; then',
                    '        "$CADD_FORGE_ENV_ROOT/bin/python" '
                    '"$CADD_FORGE_ENV_ROOT/bin/conda-unpack"',
                    "      fi",
                    "      printf '%s\\n' \"$ENV_PACK_SHA256\" "
                    '> "$CADD_FORGE_ENV_ROOT/.caddforge_complete"',
                    '      touch "$CADD_FORGE_ENV_ROOT/.last_used"',
                    "      trap - EXIT",
                    "    )",
                    "  fi",
                    "  flock -u 9",
                    "done",
                    'touch "$CADD_FORGE_ENV_ROOT/.last_used"',
                ]
            )
        commands.extend(
            [
                "# Ignore submit-shell package manager activation state for the unpacked env.",
                "# Variables pointing into the submitting environment (for example RDBASE)",
                "# would make packed libraries load data from a prefix the worker cannot see.",
                'CADD_FORGE_SUBMIT_PREFIX="${CONDA_PREFIX:-}"',
                'if [[ -n "$CADD_FORGE_SUBMIT_PREFIX" && "$CADD_FORGE_SUBMIT_PREFIX" != "$CADD_FORGE_ENV_ROOT" ]]; then',
                "  for name in $(compgen -e); do",
                '    [[ "$name" == PATH || "$name" == CADD_FORGE_* ]] && continue',
                '    value="${!name-}"',
                '    if [[ "$value" == "$CADD_FORGE_SUBMIT_PREFIX" || "$value" == "$CADD_FORGE_SUBMIT_PREFIX"/* ]]; then',
                '      unset "$name"',
                "    fi",
                "  done",
                "fi",
                "unset CADD_FORGE_SUBMIT_PREFIX",
                "unset CONDA_EXE",
                "unset MAMBA_EXE",
                "unset PIXI_EXE PIXI_IN_SHELL PIXI_PROJECT_MANIFEST",
                "export CONDA_SHLVL=0",
                "export CADD_FORGE_ENV_ROOT",
                'export CONDA_PREFIX="$CADD_FORGE_ENV_ROOT"',
                'export PATH="$CADD_FORGE_ENV_ROOT/bin:$PATH"',
            ]
        )
        return commands

    def _write_shell_script(
        self,
        path: Path,
        run_dir: Path,
        commands: Iterable[str],
    ) -> None:
        """Create an sbatch shell script that runs plain shell commands.

        Args:
            path: Output script file path.
            run_dir: Run directory for logs and outputs.
            commands: Shell commands to run in order.
        """
        command_list = [cmd for cmd in commands if cmd and cmd.strip()]
        lines = [
            "#!/bin/bash",
            f"#SBATCH --nodes={self.nodes}",
            f"#SBATCH --ntasks={self.ntasks}",
            f"#SBATCH --cpus-per-task={self.cpus_per_task}",
            "set -euo pipefail",
            "",
            "# Resolve a job-private scratch directory.",
            "# Do not trust an inherited SLURM_TMPDIR from a submitting Slurm job.",
            "# Prefer shared scratch roots and user subdirectories before /tmp.",
            'SCRATCH_BASE=""',
            "for d in /scratch /localscratch /local; do",
            '  for candidate in "$d" "$d/${USER:-}"; do',
            '    if [[ -n "$candidate" && -d "$candidate" && -w "$candidate" ]]; then',
            '      SCRATCH_BASE="$candidate"',
            "      break 2",
            "    fi",
            "  done",
            "done",
            'if [[ -z "$SCRATCH_BASE" && -d /tmp && -w /tmp ]]; then',
            '  SCRATCH_BASE="/tmp"',
            "fi",
            'SLURM_TMPDIR="${SCRATCH_BASE:-/tmp}/slurm_${USER:-unknown}_${SLURM_JOB_ID:-manual_$$}"',
            "export SLURM_TMPDIR",
            'export CADD_FORGE_SCRATCH_DIR="$SLURM_TMPDIR"',
            'mkdir -p -m 700 "$SLURM_TMPDIR"',
            "",
            'CADD_FORGE_TMP="$SLURM_TMPDIR/caddforge"',
            'mkdir -p "$CADD_FORGE_TMP"',
            'if [[ -z "${HOME:-}" || ! -w "${HOME:-/nonexistent}" ]]; then',
            '  export HOME="$CADD_FORGE_TMP/home"',
            "fi",
            'export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CADD_FORGE_TMP/xdg/cache}"',
            'export XDG_DATA_HOME="${XDG_DATA_HOME:-$CADD_FORGE_TMP/xdg/data}"',
            'export XDG_STATE_HOME="${XDG_STATE_HOME:-$CADD_FORGE_TMP/xdg/state}"',
            'export TORCHANI_CACHE_DIR="${TORCHANI_CACHE_DIR:-$CADD_FORGE_TMP/torchani}"',
            'mkdir -p "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$TORCHANI_CACHE_DIR"',
            "",
            _SCRATCH_CLEANUP,
            "trap cleanup EXIT",
            *self.setup_commands,
            f'cd "{run_dir}"',
            'echo "[caddforge][backend-check] Running shell backend check on $(hostname)."',
            "overall_rc=0",
        ]
        for idx, command in enumerate(command_list, start=1):
            escaped = shlex.quote(command)
            lines.extend(
                [
                    f'echo "[caddforge][backend-check] [{idx}/{len(command_list)}] {command}"',
                    f"if bash -lc {escaped}; then",
                    "  rc=0",
                    "else",
                    "  rc=$?",
                    "  overall_rc=$rc",
                    "fi",
                ]
            )
        lines.extend(["exit $overall_rc"])
        script = textwrap.dedent("\n".join(lines) + "\n")
        path.write_text(script, encoding="utf-8")
        self._finalize_script_permissions(path)

    def _finalize_script_permissions(self, path: Path) -> None:
        """Best-effort chmod for generated scripts.

        Some shared filesystems, notably CIFS/SMB mounts with fixed ``file_mode``,
        allow file creation and writing but reject chmod with ``EPERM`` or
        ``EOPNOTSUPP``. ``sbatch`` only needs to read the script path, so mode
        normalization should not make submission fail on those mounts.
        """
        best_effort_chmod(path, 0o755, logger=logger, description="Slurm script")

    def _submit_script(self, script_path: Path, run_dir: Path) -> str:
        """Call sbatch to submit the generated script.

        Args:
            script_path: Path to the generated shell script.
            run_dir: Run directory used for logs.

        Returns:
            str: Slurm job id.

        Raises:
            RuntimeError: If submission fails or job id cannot be parsed.
        """
        cmd = [
            self.sbatch_path,
            "--parsable",
            "--output",
            str(run_dir / "stdout.log"),
            "--error",
            str(run_dir / "stderr.log"),
            "--chdir",
            str(run_dir),
            *self.sbatch_options,
            str(script_path),
        ]
        import os
        from ..execution_family import CURRENT
        host_attempt = any(o.startswith("--job-name=cf-") for o in self.sbatch_options)
        controller = CURRENT.get() is not None or host_attempt
        environment = {key: value for key, value in os.environ.items()
                       if not controller or (not key.startswith("SBATCH_") and key not in {
                           "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_MEM_PER_GPU",
                           "SLURM_CPUS_PER_TASK", "SLURM_TRES_PER_TASK"})}
        result = subprocess.run(cmd, capture_output=True, text=True, env=environment, timeout=60)
        if result.returncode != 0:
            if host_attempt:
                raise RuntimeError("Scheduler acknowledgement unavailable")
            raise SubmissionRejectedError(f"sbatch submission failed: {result.stderr.strip()}")

        job_id_output = result.stdout.strip()
        slurm_job_id = job_id_output.split(";")[0]
        if not slurm_job_id or (host_attempt and not slurm_job_id.isdecimal()):
            raise RuntimeError(f"Could not parse Slurm job id from sbatch output: {job_id_output}")
        return slurm_job_id

    def _query_sacct(self, slurm_job_id: str) -> str | None:
        """Query sacct for job state.

        Args:
            slurm_job_id: Slurm job id.

        Returns:
            str | None: Raw Slurm state string, or None if unavailable.
        """
        result = subprocess.run(
            [
                self.sacct_path,
                "--noheader",
                "--format=State",
                "--jobs",
                slurm_job_id,
                "--parsable2",
            ],
            capture_output=True, timeout=15,
            text=True,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        return result.stdout.strip().splitlines()[0]

    def _query_squeue(self, slurm_job_id: str) -> str | None:
        """Fallback to squeue when sacct has no info yet.

        Args:
            slurm_job_id: Slurm job id.

        Returns:
            str | None: Raw Slurm state string, or None if unavailable.
        """
        result = subprocess.run(
            [self.squeue_path, "-h", "-j", slurm_job_id, "-o", "%T"],
            capture_output=True, timeout=15,
            text=True,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        return result.stdout.strip().splitlines()[0]

    def _query_sacct_start_time(self, slurm_job_id: str) -> datetime | None:
        """Query sacct for job start time.

        Args:
            slurm_job_id: Slurm job id.

        Returns:
            datetime | None: Parsed start time, if available.
        """
        result = subprocess.run(
            [
                self.sacct_path,
                "--noheader",
                "--format=State,Start",
                "--jobs",
                slurm_job_id,
                "--parsable2",
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        line = result.stdout.strip().splitlines()[0]
        parts = line.split("|")
        if len(parts) < 2:
            return None
        return self._parse_slurm_time(parts[1])

    def _query_squeue_start_time(self, slurm_job_id: str) -> datetime | None:
        """Fallback to squeue for start time.

        Args:
            slurm_job_id: Slurm job id.

        Returns:
            datetime | None: Parsed start time, if available.
        """
        result = subprocess.run(
            [self.squeue_path, "-h", "-j", slurm_job_id, "-o", "%S"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        return self._parse_slurm_time(result.stdout.strip().splitlines()[0])

    @staticmethod
    def _parse_slurm_time(value: str) -> datetime | None:
        """Parse Slurm time strings into datetime objects.

        Args:
            value: Slurm time string.

        Returns:
            datetime | None: Parsed timestamp or None if not parseable.
        """
        normalized = value.strip()
        if not normalized or normalized.upper() in {"UNKNOWN", "N/A", "NONE"}:
            return None
        try:
            return datetime.fromisoformat(normalized.replace("Z", "+00:00"))
        except ValueError:
            pass
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(normalized, fmt)
            except ValueError:
                continue
        return None

    @staticmethod
    def _map_slurm_state(state: str) -> JobStatus:
        """Map Slurm state strings to JobStatus enums.

        Args:
            state: Raw Slurm state string.

        Returns:
            JobStatus: Mapped CADDForge job status.
        """
        normalized = state.split()[0].split("+")[0].upper()
        if normalized in {"PENDING", "CONFIGURING", "SUSPENDED", "RESIZING"}:
            return JobStatus.PENDING
        if normalized in {"RUNNING", "COMPLETING"}:
            return JobStatus.RUNNING
        if normalized in {"COMPLETED"}:
            return JobStatus.COMPLETED
        if normalized in {"CANCELLED", "CANCELLED_BY_USER"}:
            return JobStatus.CANCELLED
        return JobStatus.FAILED

    def _assert_slurm_available(self) -> None:
        """Ensure Slurm CLI tools are present on the PATH.

        Raises:
            RuntimeError: If required Slurm commands are missing.
        """
        missing = [
            cmd
            for cmd in [self.sbatch_path, self.sacct_path, self.squeue_path, self.scancel_path]
            if shutil.which(cmd.split()[0]) is None
        ]
        if missing:
            joined = ", ".join(missing)
            raise RuntimeError(
                f"Slurm backend requires Slurm commands on PATH (missing: {joined}). "
                "Run this backend on a Slurm login node."
            )
