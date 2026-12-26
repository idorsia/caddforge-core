from __future__ import annotations

import errno
import hashlib
import json
import os
import subprocess
import tarfile
import time
from datetime import datetime
from pathlib import Path

import pytest

from caddforge.config import BaseConfig
from caddforge.core.backends import slurm as slurm_module
from caddforge.core.backends import slurm_runner
from caddforge.core.backends.slurm import SlurmBackend, SlurmJobHandle
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import get_job, record_job, update_status
from caddforge.core.result import Result


def _dummy_callable(job: Job) -> Result:
    """Return a minimal successful Result for testing."""
    return Result(
        job_id=job.id,
        tool_name=job.tool_name,
        status=JobStatus.COMPLETED,
        metrics={"ok": 1},
        paths={},
    )


class _RegistryWritingWorkflow:
    def __init__(self, config: BaseConfig) -> None:
        self.config = config

    def run(self, job: Job) -> Result:
        update_status(job.id, JobStatus.RUNNING, registry_path=self.config.registry_path)
        return Result(
            job_id=job.id,
            tool_name=job.tool_name,
            status=JobStatus.COMPLETED,
            metrics={"ok": 1},
            paths={},
        )


def _write_env_pack(tmp_path: Path, name: str = "packed env.tar.gz") -> Path:
    """Create a tiny executable environment pack for shell-level cache tests."""
    env_root = tmp_path / f"{name}.contents"
    bin_dir = env_root / "bin"
    bin_dir.mkdir(parents=True)
    python_path = bin_dir / "python"
    python_path.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    python_path.chmod(0o755)
    pack_path = tmp_path / name
    with tarfile.open(pack_path, "w:gz") as archive:
        archive.add(env_root, arcname=".")
    return pack_path


def _env_setup_script(commands: list[str], scratch: Path, job_id: str) -> str:
    """Render generated setup commands in an isolated simulated Slurm job."""
    job_tmp = scratch / f"slurm-{job_id}"
    return "\n".join(
        [
            "set -euo pipefail",
            f"SCRATCH_BASE={scratch}",
            f"SLURM_TMPDIR={job_tmp}",
            f"SLURM_JOB_ID={job_id}",
            "USER=test-user",
            'mkdir -p "$SLURM_TMPDIR"',
            *commands,
            '"$CADD_FORGE_ENV_ROOT/bin/python"',
        ]
    )


def test_slurm_submit_writes_payload_and_records_registry(monkeypatch, tmp_path: Path) -> None:
    """Ensure submission writes payload/script and updates registry metadata."""
    backend = SlurmBackend(
        runs_root=tmp_path,
        registry_path=tmp_path / "registry.sqlite",
        sbatch_path="sbatch",
        sacct_path="sacct",
        squeue_path="squeue",
        scancel_path="scancel",
    )
    job = Job(id="job123", tool_name="dummy", backend="slurm", run_directory=tmp_path / "run_dir")

    monkeypatch.setattr("shutil.which", lambda cmd: f"/usr/bin/{cmd}")

    def fake_run(cmd, capture_output=False, text=False, **kwargs):
        """Simulate sbatch submission behavior."""
        if "sbatch" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, stdout="45678\n", stderr="")
        raise AssertionError(f"Unexpected command {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)

    handle = backend.submit(job, _dummy_callable)
    assert isinstance(handle, SlurmJobHandle)
    assert handle.slurm_job_id == "45678"

    payload_path = job.run_directory / "slurm_payload.pkl"
    script_path = job.run_directory / "slurm_job.sh"
    assert payload_path.exists()
    assert script_path.exists()
    script_text = script_path.read_text(encoding="utf-8")
    assert "#SBATCH --nodes=1" in script_text
    assert "#SBATCH --ntasks=1" in script_text
    assert "#SBATCH --cpus-per-task=1" in script_text
    lines = script_text.splitlines()
    assert lines[0] == "#!/bin/bash"
    assert lines[1].startswith("#SBATCH ")
    assert "set -euo pipefail" in lines[4]
    assert "Do not trust an inherited SLURM_TMPDIR" in script_text
    assert ': "${SLURM_TMPDIR:=' not in script_text
    expected_tmpdir = (
        'SLURM_TMPDIR="${SCRATCH_BASE:-/tmp}/slurm_${USER:-unknown}_${SLURM_JOB_ID:-manual_$$}"'
    )
    assert expected_tmpdir in script_text
    assert 'if [[ ! -f "$SLURM_TMPDIR/.caddforge-retain" ]]' in script_text
    assert 'rm -rf "$SLURM_TMPDIR" 2>/dev/null || true' in script_text

    recorded = get_job(job.id, registry_path=backend.registry_path)
    assert recorded is not None
    assert recorded.backend == "slurm"
    assert recorded.run_directory == job.run_directory

    metadata = json.loads((job.run_directory / "execution_handle.json").read_text())
    assert metadata["slurm_job_id"] == "45678"


def test_slurm_query_status_maps_states(monkeypatch, tmp_path: Path) -> None:
    """Validate Slurm state mapping to JobStatus."""
    backend = SlurmBackend(runs_root=tmp_path)
    handle = SlurmJobHandle("job123", "45678")

    def fake_run(cmd, capture_output=False, text=False, **kwargs):
        """Simulate sacct returning a completed state."""
        if "sacct" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, stdout="COMPLETED\n", stderr="")
        raise AssertionError(f"Unexpected command {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    status = backend.query_status(handle)
    assert status == JobStatus.COMPLETED


def test_slurm_script_includes_custom_resources(monkeypatch, tmp_path: Path) -> None:
    """Ensure custom Slurm resource settings are written into the script."""
    backend = SlurmBackend(
        runs_root=tmp_path,
        registry_path=tmp_path / "registry.sqlite",
        nodes=2,
        ntasks=4,
        cpus_per_task=8,
        sbatch_path="sbatch",
        sacct_path="sacct",
        squeue_path="squeue",
        scancel_path="scancel",
    )
    job = Job(id="job456", tool_name="dummy", backend="slurm", run_directory=tmp_path / "run_dir")

    monkeypatch.setattr("shutil.which", lambda cmd: f"/usr/bin/{cmd}")

    def fake_run(cmd, capture_output=False, text=False, **kwargs):
        if "sbatch" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, stdout="45679\n", stderr="")
        raise AssertionError(f"Unexpected command {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)

    backend.submit(job, _dummy_callable)
    script_text = (job.run_directory / "slurm_job.sh").read_text(encoding="utf-8")
    assert "#SBATCH --nodes=2" in script_text
    assert "#SBATCH --ntasks=4" in script_text
    assert "#SBATCH --cpus-per-task=8" in script_text


def test_slurm_submit_tolerates_unsupported_chmod(monkeypatch, tmp_path: Path) -> None:
    """Ensure submission still succeeds when chmod is rejected by the filesystem."""
    backend = SlurmBackend(
        runs_root=tmp_path,
        registry_path=tmp_path / "registry.sqlite",
        sbatch_path="sbatch",
        sacct_path="sacct",
        squeue_path="squeue",
        scancel_path="scancel",
    )
    job = Job(id="job789", tool_name="dummy", backend="slurm", run_directory=tmp_path / "run_dir")

    monkeypatch.setattr("shutil.which", lambda cmd: f"/usr/bin/{cmd}")

    original_chmod = Path.chmod

    def fake_chmod(self: Path, mode: int, *, follow_symlinks: bool = True) -> None:
        if self.name == "slurm_job.sh":
            raise PermissionError(errno.EPERM, "Operation not permitted", str(self))
        original_chmod(self, mode, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "chmod", fake_chmod)

    def fake_run(cmd, capture_output=False, text=False, **kwargs):
        if "sbatch" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, stdout="45681\n", stderr="")
        raise AssertionError(f"Unexpected command {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)

    handle = backend.submit(job, _dummy_callable)
    assert isinstance(handle, SlurmJobHandle)
    assert handle.slurm_job_id == "45681"
    assert (job.run_directory / "slurm_job.sh").exists()


def test_slurm_submit_shell_commands_does_not_require_python_payload(
    monkeypatch, tmp_path: Path
) -> None:
    """Ensure shell-command submission writes script and skips slurm payload pickle."""
    backend = SlurmBackend(
        runs_root=tmp_path,
        registry_path=tmp_path / "registry.sqlite",
        sbatch_path="sbatch",
        sacct_path="sacct",
        squeue_path="squeue",
        scancel_path="scancel",
    )
    job = Job(
        id="shelljob",
        tool_name="backend-check",
        backend="slurm",
        run_directory=tmp_path / "run_dir",
        metadata={"submission_cwd": str(tmp_path), "job_name": "shell-check"},
    )

    monkeypatch.setattr("shutil.which", lambda cmd: f"/usr/bin/{cmd}")

    def fake_run(cmd, capture_output=False, text=False, **kwargs):
        if "sbatch" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, stdout="45680\n", stderr="")
        raise AssertionError(f"Unexpected command {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)

    handle = backend.submit_shell_commands(job, ["hostname", "python -V"])
    assert isinstance(handle, SlurmJobHandle)
    assert handle.slurm_job_id == "45680"

    script_path = job.run_directory / "slurm_job.sh"
    payload_path = job.run_directory / "slurm_payload.pkl"
    assert script_path.exists()
    assert not payload_path.exists()
    script_text = script_path.read_text(encoding="utf-8")
    assert "caddforge.core.backends.slurm_runner" not in script_text
    assert "[caddforge][backend-check]" in script_text
    assert "bash -lc" in script_text
    assert "unset CONDA_EXE" not in script_text
    assert "unset MAMBA_EXE" not in script_text
    assert "export CONDA_SHLVL=0" not in script_text
    lines = script_text.splitlines()
    assert lines[0] == "#!/bin/bash"
    assert lines[1].startswith("#SBATCH ")


def test_default_env_cache_root_falls_back_from_foreign_shared_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shared parent created read-only by another user must not fail the job."""
    from caddforge.core.env_cache import default_environment_cache_root

    pack_path = _write_env_pack(tmp_path)
    backend = SlurmBackend(env_pack_path=pack_path)
    job = Job(id="foreign-cache-job", tool_name="dummy", backend="slurm")
    backend._prepare_env_pack(job)
    scratch = tmp_path / "scratch"
    shared = scratch / "caddforge_environments"
    shared.mkdir(parents=True)
    shared.parent.chmod(0o700)
    shared.chmod(0o555)
    try:
        if os.access(shared, os.W_OK):
            pytest.skip("permissions are not enforced for this user")
        completed = subprocess.run(
            ["bash", "-c", _env_setup_script(backend.setup_commands, scratch, "9")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        cache_root = scratch / "test-user" / "caddforge_environments"
        key = job.metadata["slurm_env_pack"]["cache_key"]
        assert (cache_root / "environments" / key / ".caddforge_complete").is_file()
        # Engine packs acquired in the worker resolve the same root.
        monkeypatch.setenv("USER", "test-user")
        assert default_environment_cache_root(scratch / "slurm-9") == cache_root
    finally:
        shared.chmod(0o755)


def test_env_pack_cache_installs_once_and_reuses_without_source(tmp_path: Path) -> None:
    """A cache hit must not copy, hash, or lock the original environment pack."""
    pack_path = _write_env_pack(tmp_path)
    cache_root = tmp_path / "node cache"
    backend = SlurmBackend(
        env_pack_path=pack_path,
        env_cache_dir=cache_root,
        python_executable="$CADD_FORGE_ENV_ROOT/bin/python",
    )
    job = Job(id="cache-job", tool_name="dummy", backend="slurm")
    backend._prepare_env_pack(job)

    first = subprocess.run(
        ["bash", "-c", _env_setup_script(backend.setup_commands, tmp_path / "scratch", "1")],
        capture_output=True,
        text=True,
    )
    assert first.returncode == 0, first.stderr

    metadata = job.metadata["slurm_env_pack"]
    expected_digest = hashlib.sha256(pack_path.read_bytes()).hexdigest()
    assert metadata["sha256"] == expected_digest
    cache_key = metadata["cache_key"]
    assert cache_key == f"packed_env.tar.gz--{expected_digest}"
    cached_env = cache_root / "environments" / cache_key
    assert (cached_env / ".caddforge_complete").read_text().strip() == expected_digest
    assert (cache_root / "locks" / f"{cache_key}.lock").exists()
    assert not (pack_path.parent / f"{pack_path.name}.lock").exists()

    pack_path.unlink()
    second = subprocess.run(
        ["bash", "-c", _env_setup_script(backend.setup_commands, tmp_path / "scratch", "2")],
        capture_output=True,
        text=True,
    )
    assert second.returncode == 0, second.stderr


def test_env_pack_drops_variables_of_the_submitting_environment(tmp_path: Path) -> None:
    """Activation variables such as RDBASE must not point workers at the submit prefix."""
    pack_path = _write_env_pack(tmp_path)
    backend = SlurmBackend(env_pack_path=pack_path, env_cache_dir=tmp_path / "node cache")
    job = Job(id="leak-job", tool_name="dummy", backend="slurm")
    backend._prepare_env_pack(job)
    submit = tmp_path / "submit env"
    script = "\n".join(
        [
            _env_setup_script(backend.setup_commands, tmp_path / "scratch", "3"),
            'printf "%s|%s|%s|%s\\n" "${RDBASE-unset}" "${KEEP-unset}" "$CONDA_PREFIX" "$CADD_FORGE_ENV_ROOT"',
        ]
    )
    environment = {
        "PATH": os.environ["PATH"],
        "CONDA_PREFIX": str(submit),
        "RDBASE": f"{submit}/share/RDKit",
        "KEEP": "/other/location",
    }
    completed = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, env=environment, check=False
    )
    assert completed.returncode == 0, completed.stderr
    rdbase, keep, prefix, root = completed.stdout.strip().splitlines()[-1].split("|")
    assert rdbase == "unset"
    assert keep == "/other/location"
    assert prefix == root


def test_env_pack_digest_is_reused_across_backend_instances(tmp_path: Path) -> None:
    """Scattered submissions in one process should hash an unchanged pack once."""
    pack_path = _write_env_pack(tmp_path, "shared.tar.gz")
    slurm_module._sha256_for_file_version.cache_clear()

    for index in range(2):
        backend = SlurmBackend(env_pack_path=pack_path)
        job = Job(id=f"digest-{index}", tool_name="dummy", backend="slurm")
        backend._prepare_env_pack(job)

    cache_info = slurm_module._sha256_for_file_version.cache_info()
    assert cache_info.misses == 1
    assert cache_info.hits == 1


def test_env_pack_valid_sidecar_avoids_submission_hash(tmp_path: Path, monkeypatch) -> None:
    pack_path = _write_env_pack(tmp_path, "sidecar.tar.gz")
    digest = hashlib.sha256(pack_path.read_bytes()).hexdigest()
    Path(f"{pack_path}.sha256").write_text(f"{digest}  {pack_path.name}\n")
    backend = SlurmBackend(env_pack_path=pack_path)
    monkeypatch.setattr(backend, "_sha256_file", lambda _path: pytest.fail("archive was hashed"))
    job = Job(id="sidecar", tool_name="dummy", backend="slurm")

    backend._prepare_env_pack(job)

    assert job.metadata["slurm_env_pack"]["sha256"] == digest
    assert job.metadata["slurm_env_pack"]["digest_source"] == "sidecar"


def test_env_pack_invalid_sidecar_warns_and_hashes(tmp_path: Path, caplog) -> None:
    pack_path = _write_env_pack(tmp_path, "invalid-sidecar.tar.gz")
    Path(f"{pack_path}.sha256").write_text("not-a-digest  wrong.tar.gz\n")
    backend = SlurmBackend(env_pack_path=pack_path)
    job = Job(id="invalid-sidecar", tool_name="dummy", backend="slurm")

    backend._prepare_env_pack(job)

    expected = hashlib.sha256(pack_path.read_bytes()).hexdigest()
    assert job.metadata["slurm_env_pack"]["sha256"] == expected
    assert job.metadata["slurm_env_pack"]["digest_source"] == "computed"
    assert "Ignoring invalid Slurm environment-pack sidecar" in caplog.text


def test_env_pack_cache_serializes_concurrent_installers(tmp_path: Path) -> None:
    """Concurrent jobs sharing one node cache must produce one valid environment."""
    pack_path = _write_env_pack(tmp_path, "concurrent.tar.gz")
    cache_root = tmp_path / "cache"
    backend = SlurmBackend(env_pack_path=pack_path, env_cache_dir=cache_root)
    job = Job(id="concurrent", tool_name="dummy", backend="slurm")
    backend._prepare_env_pack(job)

    processes = [
        subprocess.Popen(
            ["bash", "-c", _env_setup_script(backend.setup_commands, tmp_path / "scratch", str(i))],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for i in range(2)
    ]
    outputs = [process.communicate(timeout=20) for process in processes]
    assert [process.returncode for process in processes] == [0, 0], outputs

    cache_key = job.metadata["slurm_env_pack"]["cache_key"]
    cached_env = cache_root / "environments" / cache_key
    assert (cached_env / "bin" / "python").is_file()
    assert list((cache_root / "staging").iterdir()) == []


def test_env_pack_cache_rejects_changed_archive_without_partial_entry(tmp_path: Path) -> None:
    """The installer must verify the staged archive against the submission digest."""
    pack_path = _write_env_pack(tmp_path, "changing.tar.gz")
    cache_root = tmp_path / "cache"
    backend = SlurmBackend(env_pack_path=pack_path, env_cache_dir=cache_root)
    job = Job(id="changed", tool_name="dummy", backend="slurm")
    backend._prepare_env_pack(job)
    pack_path.write_bytes(b"changed after submission")

    result = subprocess.run(
        ["bash", "-c", _env_setup_script(backend.setup_commands, tmp_path / "scratch", "3")],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "checksum changed or copy was corrupted" in result.stderr
    cache_key = job.metadata["slurm_env_pack"]["cache_key"]
    assert not (cache_root / "environments" / cache_key).exists()
    assert list((cache_root / "staging").iterdir()) == []


def test_env_pack_cache_removes_expired_unlocked_entry(tmp_path: Path) -> None:
    """Opportunistic cleanup removes entries idle longer than the core policy."""
    pack_path = _write_env_pack(tmp_path, "cleanup.tar.gz")
    cache_root = tmp_path / "cache"
    stale_entry = cache_root / "environments" / "stale--digest"
    stale_entry.mkdir(parents=True)
    cache_root.chmod(0o700)
    stale_entry.parent.chmod(0o700)
    stale_marker = stale_entry / ".last_used"
    stale_marker.touch()
    old = time.time() - (15 * 24 * 60 * 60)
    os.utime(stale_marker, (old, old))

    backend = SlurmBackend(env_pack_path=pack_path, env_cache_dir=cache_root)
    job = Job(id="cleanup", tool_name="dummy", backend="slurm")
    backend._prepare_env_pack(job)
    result = subprocess.run(
        ["bash", "-c", _env_setup_script(backend.setup_commands, tmp_path / "scratch", "4")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert not stale_entry.exists()


def test_env_pack_cache_can_be_disabled(tmp_path: Path, monkeypatch) -> None:
    """Disabling caching retains a job-private unpacked environment."""
    pack_path = _write_env_pack(tmp_path, "uncached.tar.gz")
    backend = SlurmBackend(env_pack_path=pack_path, env_cache_enabled=False)
    monkeypatch.setattr(backend, "_sha256_file", lambda _path: pytest.fail("archive was hashed"))
    monkeypatch.setattr(
        slurm_module,
        "read_sha256_sidecar",
        lambda _path: pytest.fail("sidecar was read"),
    )
    job = Job(id="uncached", tool_name="dummy", backend="slurm")
    backend._prepare_env_pack(job)
    script = "\n".join(backend.setup_commands)
    assert 'CADD_FORGE_ENV_ROOT="$SLURM_TMPDIR/caddforge_env"' in script
    assert "ENV_CACHE_LOCK" not in script
    assert job.metadata["slurm_env_pack"]["sha256"] is None
    assert job.metadata["slurm_env_pack"]["digest_source"] is None


def test_slurm_runner_executes_payload_without_registry_writes(tmp_path: Path) -> None:
    """Ensure slurm_runner persists local outputs without touching shared registry."""
    run_dir = tmp_path / "run_dir"
    run_dir.mkdir(parents=True, exist_ok=True)
    registry = tmp_path / "registry.sqlite"
    backend = SlurmBackend(runs_root=tmp_path, registry_path=registry)

    job = Job(
        id="runnerjob",
        tool_name="dummy",
        backend="slurm",
        run_directory=run_dir,
        created_at=datetime.now().astimezone(),
    )
    payload_path = run_dir / "slurm_payload.pkl"
    backend._write_payload(payload_path, job, _dummy_callable)
    record_job(job, registry_path=registry)

    slurm_runner.run_payload(payload_path)

    results_path = run_dir / "results" / "results.json"
    assert results_path.exists()
    results = json.loads(results_path.read_text())
    assert results["status"] == JobStatus.COMPLETED.value
    assert results["metrics"]["ok"] == 1

    recorded = get_job(job.id, registry_path=registry)
    assert recorded is not None
    assert recorded.status == JobStatus.PENDING


def test_slurm_payload_suppresses_worker_config_registry_path(tmp_path: Path) -> None:
    """Serialized Slurm workers should not retain the shared registry path."""
    run_dir = tmp_path / "run_dir"
    run_dir.mkdir(parents=True, exist_ok=True)
    registry = tmp_path / "registry.sqlite"
    backend = SlurmBackend(runs_root=tmp_path, registry_path=registry)
    cfg = BaseConfig(registry_path=registry)
    workflow = _RegistryWritingWorkflow(cfg)
    job = Job(
        id="runner-config-registry",
        tool_name="dummy",
        backend="slurm",
        run_directory=run_dir,
        created_at=datetime.now().astimezone(),
    )
    payload_path = run_dir / "slurm_payload.pkl"

    backend._write_payload(payload_path, job, workflow.run)
    payload = slurm_runner._load_payload(payload_path)

    assert cfg.registry_path == registry
    assert payload["registry_path"] is None
    assert payload["run_callable"].__self__.config.registry_path is None


def test_slurm_runner_ignores_workflow_registry_writes(tmp_path: Path) -> None:
    """Worker-side workflow registry writes should be disabled by core."""
    run_dir = tmp_path / "run_dir"
    run_dir.mkdir(parents=True, exist_ok=True)
    registry = tmp_path / "registry.sqlite"
    backend = SlurmBackend(runs_root=tmp_path, registry_path=registry)
    cfg = BaseConfig(registry_path=registry)
    workflow = _RegistryWritingWorkflow(cfg)
    job = Job(
        id="runner-internal-registry-write",
        tool_name="dummy",
        backend="slurm",
        run_directory=run_dir,
        created_at=datetime.now().astimezone(),
    )
    payload_path = run_dir / "slurm_payload.pkl"
    backend._write_payload(payload_path, job, workflow.run)
    record_job(job, registry_path=registry)

    slurm_runner.run_payload(payload_path)

    recorded = get_job(job.id, registry_path=registry)
    assert recorded is not None
    assert recorded.status == JobStatus.PENDING


def test_slurm_runner_continues_when_registry_update_fails(monkeypatch, tmp_path: Path) -> None:
    """Registry write failures inside a Slurm payload must not abort the payload."""
    run_dir = tmp_path / "run_dir"
    run_dir.mkdir(parents=True, exist_ok=True)
    registry = tmp_path / "registry.sqlite"
    backend = SlurmBackend(runs_root=tmp_path, registry_path=registry)

    job = Job(
        id="runner-registry-failure",
        tool_name="dummy",
        backend="slurm",
        run_directory=run_dir,
        created_at=datetime.now().astimezone(),
    )
    payload_path = run_dir / "slurm_payload.pkl"
    backend._write_payload(payload_path, job, _dummy_callable)
    record_job(job, registry_path=registry)

    def broken_update_status(*args, **kwargs):
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(slurm_runner, "update_status", broken_update_status)

    slurm_runner.run_payload(payload_path)

    results_path = run_dir / "results" / "results.json"
    metadata_path = run_dir / "metadata.json"
    assert results_path.exists()
    assert metadata_path.exists()
    assert json.loads(results_path.read_text())["status"] == JobStatus.COMPLETED.value
    assert json.loads(metadata_path.read_text())["status"] == JobStatus.COMPLETED.value

    recorded = get_job(job.id, registry_path=registry)
    assert recorded is not None
    assert recorded.status == JobStatus.PENDING


def test_cache_refuses_redirected_storage(tmp_path: Path) -> None:
    target = tmp_path / "untrusted"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    backend = SlurmBackend(env_pack_path=_write_env_pack(tmp_path), env_cache_dir=alias)
    backend._prepare_env_pack(Job(id="unsafe", tool_name="dummy", backend="slurm"))
    proc = subprocess.run(["bash", "-c", _env_setup_script(backend.setup_commands, tmp_path / "scratch", "4")],
                          capture_output=True, text=True)
    assert proc.returncode != 0
    assert "Unsafe environment cache" in proc.stderr
    assert not list(target.iterdir())
