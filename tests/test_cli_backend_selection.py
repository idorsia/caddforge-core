from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
from pydantic import BaseModel as PydanticModel
from pydantic import Field

from caddforge.cli import main
from caddforge.config import BaseConfig
from caddforge.core import ArtifactKind, InputPort, execution, status_refresh
from caddforge.core.backends.slurm import SlurmBackend
from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result


class DummyConfig(BaseConfig):
    """Config stub to test backend resolution."""

    input_path: Path | None = None


class NestedRestartConfig(PydanticModel):
    """Nested config stub for restart path rebasing tests."""

    support_path: Path | None = None


class RestartPathConfig(BaseConfig):
    """Config stub with path-based inputs for restart tests."""

    input_path: Path | None = None
    extra_paths: list[Path] = Field(default_factory=list)
    nested: NestedRestartConfig | None = None
    external_path: Path | None = None


def test_build_backend_slurm_options_merge() -> None:
    """Ensure CLI overrides merge with config defaults for Slurm options."""
    cfg = DummyConfig(
        slurm_partition="short",
        slurm_time="00:30:00",
        slurm_account="acct",
        sbatch_options=["--gres=gpu:1"],
    )
    backend = main._build_backend(
        "slurm",
        cfg,
        slurm_partition=None,
        slurm_time="01:00:00",  # override config
        slurm_account=None,
        slurm_nodes=None,
        slurm_ntasks=None,
        slurm_cpus_per_task=None,
        slurm_setup=[],
        slurm_env_pack=None,
        slurm_wheelhouse=None,
        slurm_requirements=None,
        extra_sbatch_options=["--qos=fast"],
    )
    assert isinstance(backend, SlurmBackend)
    assert "--partition=short" in backend.sbatch_options
    assert "--time=01:00:00" in backend.sbatch_options
    assert "--account=acct" in backend.sbatch_options
    assert "--gres=gpu:1" in backend.sbatch_options
    assert "--qos=fast" in backend.sbatch_options


def test_instantiate_workflow_sets_backend_name() -> None:
    """Verify backend_name is injected when a workflow exposes the attribute."""
    class WorkflowStub:
        """Minimal workflow stub for backend injection tests."""

        def __init__(self, cfg):
            """Initialize the workflow stub.

            Args:
                cfg: Config instance.
            """
            self.cfg = cfg
            self.backend_name = "local"

    cfg = DummyConfig(backend="slurm")
    wf = main._instantiate_workflow(WorkflowStub, cfg, "slurm")
    assert wf.backend_name == "slurm"


def test_maybe_refresh_status_from_backend(monkeypatch) -> None:
    """Ensure CLI status refresh delegates to shared refresh helpers."""
    job = Job(id="job1", tool_name="dummy", backend="slurm", metadata={"slurm_job_id": "123"})

    called = {}

    def fake_refresh_job_status(job_obj, *, registry_path=None):
        called["job_id"] = job_obj.id
        called["registry_path"] = registry_path
        job_obj.status = JobStatus.RUNNING
        return job_obj

    monkeypatch.setattr(main, "refresh_job_status", fake_refresh_job_status)

    main._maybe_refresh_status_from_backend(job)
    assert job.status == JobStatus.RUNNING
    assert called["job_id"] == "job1"
    assert called["registry_path"] == main.DEFAULT_REGISTRY_PATH


def test_backend_check_slurm_uses_shell_submission(monkeypatch, tmp_path) -> None:
    """Ensure backend-check on Slurm uses shell command submission (no Python payload dependency)."""
    called = {}

    def fake_submit_shell_commands(self, job, commands):
        called["job_id"] = job.id
        called["commands"] = list(commands)
        return main.SlurmJobHandle(job.id, "9001")

    monkeypatch.setattr(main.SlurmBackend, "submit_shell_commands", fake_submit_shell_commands)
    monkeypatch.setattr(main, "DEFAULT_REGISTRY_PATH", tmp_path / "registry.sqlite")

    main.backend_check(
        backend="slurm",
        command=["hostname", "python -V"],
        run_directory=tmp_path / "runs",
        registry_path=tmp_path / "registry.sqlite",
        slurm_partition=None,
        slurm_time=None,
        slurm_account=None,
        slurm_nodes=None,
        slurm_ntasks=None,
        slurm_cpus_per_task=None,
        slurm_setup=[],
        slurm_env_pack=None,
        slurm_wheelhouse=None,
        slurm_requirements=None,
        job_name=None,
        export_results=False,
        sbatch_option=[],
        wait=False,
        wait_timeout_seconds=1,
        poll_interval_seconds=1,
    )

    assert called["commands"] == ["hostname", "python -V"]


def test_backend_check_slurm_wait_mode_exports(monkeypatch, tmp_path) -> None:
    """Ensure wait mode polls Slurm and triggers shared export."""
    calls = {"submitted": False, "exported": False}

    def fake_submit_shell_commands(self, job, commands):
        calls["submitted"] = True
        return main.SlurmJobHandle(job.id, "9002")

    def fake_query_status(self, handle):
        return JobStatus.COMPLETED

    def fake_export_results(job):
        calls["exported"] = True
        return tmp_path / "exported"

    monkeypatch.setattr(main.SlurmBackend, "submit_shell_commands", fake_submit_shell_commands)
    monkeypatch.setattr(main.SlurmBackend, "query_status", fake_query_status)
    monkeypatch.setattr("caddforge.core.results_export.export_results", fake_export_results)
    monkeypatch.setattr(main, "DEFAULT_REGISTRY_PATH", tmp_path / "registry.sqlite")

    main.backend_check(
        backend="slurm",
        command=["hostname"],
        run_directory=tmp_path / "runs",
        registry_path=tmp_path / "registry.sqlite",
        slurm_partition=None,
        slurm_time=None,
        slurm_account=None,
        slurm_nodes=None,
        slurm_ntasks=None,
        slurm_cpus_per_task=None,
        slurm_setup=[],
        slurm_env_pack=None,
        slurm_wheelhouse=None,
        slurm_requirements=None,
        job_name=None,
        export_results=True,
        sbatch_option=[],
        wait=True,
        wait_timeout_seconds=5,
        poll_interval_seconds=1,
    )

    assert calls["submitted"] is True
    assert calls["exported"] is True


def test_parse_schrodinger_status_mapping() -> None:
    """Ensure Schrodinger status text maps to CADDForge status values."""
    assert status_refresh._parse_schrodinger_status("Status: RUNNING") == JobStatus.RUNNING
    assert status_refresh._parse_schrodinger_status("State=QUEUED") == JobStatus.PENDING
    assert status_refresh._parse_schrodinger_status("Finished: COMPLETED") == JobStatus.COMPLETED
    assert status_refresh._parse_schrodinger_status("State: FAILED") == JobStatus.FAILED
    assert status_refresh._parse_schrodinger_status("CANCELED by user") == JobStatus.CANCELLED


def test_maybe_refresh_status_from_external_job_triggers_finalize(monkeypatch, tmp_path) -> None:
    """Ensure external detached jobs are finalized when jsc reports completion."""
    job = Job(
        id="job-glide",
        tool_name="dummy-tool",
        backend="local",
        status=JobStatus.RUNNING,
        run_directory=tmp_path,
        metadata={
            "external_system": "schrodinger",
            "external_job_id": "abc123",
            "external_home": str(tmp_path),
            "external_finalizer": "pkg.module:finalize",
        },
    )
    calls = {"updated": False, "finalized": False}

    def fake_update_status(job_id, status, registry_path=None, started_at=None, finished_at=None):
        calls["updated"] = True
        calls["status"] = status
        calls["job_id"] = job_id

    def fake_finalize(job_obj, *, metadata, registry_path=None):
        calls["finalized"] = True
        assert job_obj.id == "job-glide"
        assert metadata.get("external_job_id") == "abc123"

    monkeypatch.setattr(status_refresh, "_resolve_jsc_executable", lambda metadata: Path("jsc"))
    monkeypatch.setattr(
        status_refresh.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="Status: COMPLETED", stderr=""),
    )
    monkeypatch.setattr(status_refresh, "update_status", fake_update_status)
    monkeypatch.setattr(status_refresh, "_finalize_external_job", fake_finalize)

    main._maybe_refresh_status_from_backend(job)

    assert job.status == JobStatus.COMPLETED
    assert calls["updated"] is True
    assert calls["status"] == JobStatus.COMPLETED
    assert calls["job_id"] == "job-glide"
    assert calls["finalized"] is True


def test_export_command_uses_current_directory_as_fallback(monkeypatch, tmp_path) -> None:
    """Manual export should fall back to the caller cwd when metadata is missing."""
    job = Job(
        id="job-export",
        tool_name="demo",
        backend="local",
        run_directory=tmp_path / "run",
        metadata={},
    )
    called = {}

    monkeypatch.setattr(main, "get_job", lambda job_id: job if job_id == "job-export" else None)

    def fake_export_results(job_arg, *, submission_cwd_fallback=None):
        called["job"] = job_arg
        called["fallback"] = submission_cwd_fallback
        return tmp_path / "exported"

    monkeypatch.setattr("caddforge.core.results_export.export_results", fake_export_results)
    monkeypatch.chdir(tmp_path)

    main.export("job-export")

    assert called["job"] is job
    assert called["fallback"] == tmp_path


def test_export_command_exits_when_job_missing(monkeypatch) -> None:
    """Export command should exit cleanly for unknown jobs."""
    monkeypatch.setattr(main, "get_job", lambda job_id: None)

    with pytest.raises(typer.Exit) as exc_info:
        main.export("missing-job")

    assert exc_info.value.exit_code == 1



def test_restart_local_creates_new_job_and_ignores_saved_run_directory(monkeypatch, tmp_path, capsys) -> None:
    """Restart should create a fresh job id and ignore pinned run_directory values by default."""
    original_run = tmp_path / "original-run"
    original_run.mkdir()
    pinned_run_dir = tmp_path / "pinned-run"
    config_payload = DummyConfig(backend="local", run_directory=pinned_run_dir).model_dump()
    (original_run / "config.json").write_text(json.dumps(config_payload, indent=2, default=str), encoding="utf-8")
    original_job = Job(
        id="job-original",
        tool_name="dummy-tool",
        backend="local",
        run_directory=original_run,
        metadata={"section": "demo"},
    )

    captured = {"recorded": []}

    class WorkflowStub:
        def __init__(self, cfg, backend_name=None):
            captured["cfg"] = cfg
            self.config = cfg
            self.backend_name = backend_name or cfg.backend
            self.tool_name = "dummy-tool"

        def prepare_job(self):
            job_id = "job-restarted-local"
            run_dir = (Path("runs") / job_id).resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
            return Job(
                id=job_id,
                tool_name=self.tool_name,
                backend=self.backend_name,
                run_directory=run_dir,
                metadata={"section": "demo", "backend": self.backend_name},
            )

        def run(self, job):
            captured["run_job"] = job
            return Result(job_id=job.id, tool_name=job.tool_name, status=JobStatus.COMPLETED)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        main,
        "get_job",
        lambda requested_job_id, registry_path=None: original_job if requested_job_id == "job-original" else None,
    )
    monkeypatch.setattr(
        main,
        "get_tool",
        lambda section, name: SimpleNamespace(config_cls=DummyConfig, workflow_cls=WorkflowStub),
    )
    main.restart(
        "job-original",
        registry=None,
        backend=None,
        run_directory=None,
        slurm_partition=None,
        slurm_time=None,
        slurm_account=None,
        slurm_nodes=None,
        slurm_ntasks=None,
        slurm_cpus_per_task=None,
        slurm_setup=[],
        slurm_env_pack=None,
        slurm_wheelhouse=None,
        slurm_requirements=None,
        job_name=None,
        sbatch_option=[],
    )

    assert captured["cfg"].backend == "local"
    assert captured["cfg"].run_directory is None
    assert captured["run_job"].id == "job-restarted-local"
    assert captured["run_job"].id != original_job.id
    assert captured["run_job"].run_directory != pinned_run_dir.resolve()
    assert captured["run_job"].metadata["submission_cwd"] == str(tmp_path.resolve())
    assert "Ignoring saved run_directory" in capsys.readouterr().out


def test_restart_can_override_run_directory(monkeypatch, tmp_path) -> None:
    """Explicit run_directory overrides should be passed through to the restarted workflow."""
    original_run = tmp_path / "original-run"
    original_run.mkdir()
    override_run_dir = tmp_path / "fresh-run-dir"
    config_payload = DummyConfig(backend="local", run_directory=tmp_path / "stale-run-dir").model_dump()
    (original_run / "config.json").write_text(json.dumps(config_payload, indent=2, default=str), encoding="utf-8")
    original_job = Job(
        id="job-original",
        tool_name="dummy-tool",
        backend="local",
        run_directory=original_run,
        metadata={"section": "demo"},
    )

    captured = {}

    class WorkflowStub:
        def __init__(self, cfg, backend_name=None):
            captured["cfg"] = cfg
            self.config = cfg
            self.backend_name = backend_name or cfg.backend
            self.tool_name = "dummy-tool"

        def prepare_job(self):
            run_dir = Path(self.config.run_directory).resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
            return Job(
                id="job-restarted-override",
                tool_name=self.tool_name,
                backend=self.backend_name,
                run_directory=run_dir,
                metadata={"section": "demo", "backend": self.backend_name},
            )

        def run(self, job):
            return Result(job_id=job.id, tool_name=job.tool_name, status=JobStatus.COMPLETED)

    monkeypatch.setattr(
        main,
        "get_job",
        lambda requested_job_id, registry_path=None: original_job if requested_job_id == "job-original" else None,
    )
    monkeypatch.setattr(
        main,
        "get_tool",
        lambda section, name: SimpleNamespace(config_cls=DummyConfig, workflow_cls=WorkflowStub),
    )
    monkeypatch.setattr(main, "record_job", lambda job, registry_path=None: None)

    main.restart(
        "job-original",
        registry=None,
        backend=None,
        run_directory=override_run_dir,
        slurm_partition=None,
        slurm_time=None,
        slurm_account=None,
        slurm_nodes=None,
        slurm_ntasks=None,
        slurm_cpus_per_task=None,
        slurm_setup=[],
        slurm_env_pack=None,
        slurm_wheelhouse=None,
        slurm_requirements=None,
        job_name=None,
        sbatch_option=[],
    )

    assert captured["cfg"].run_directory == override_run_dir.resolve()


def test_restart_can_use_gui_runs_root_even_when_workflow_prepares_default_runs(
    monkeypatch, tmp_path
) -> None:
    """GUI restarts should create fresh jobs under the GUI configured runs root."""
    original_run = tmp_path / "original-run"
    original_run.mkdir()
    (original_run / "config.json").write_text(
        json.dumps(DummyConfig(backend="local").model_dump(), indent=2, default=str),
        encoding="utf-8",
    )
    original_job = Job(
        id="job-original",
        tool_name="dummy-tool",
        backend="local",
        run_directory=original_run,
        metadata={"section": "demo"},
    )
    gui_runs_root = tmp_path / "gui-runs"
    captured = {}

    class WorkflowStub:
        def __init__(self, cfg, backend_name=None):
            self.config = cfg
            self.backend_name = backend_name or cfg.backend
            self.tool_name = "dummy-tool"

        def prepare_job(self):
            stale_default = (Path("runs") / "job-restarted").resolve()
            stale_default.mkdir(parents=True, exist_ok=True)
            return Job(
                id="job-restarted",
                tool_name=self.tool_name,
                backend=self.backend_name,
                run_directory=stale_default,
                metadata={"section": "demo"},
            )

        def run(self, job):
            captured["run_job"] = job
            return Result(job_id=job.id, tool_name=job.tool_name, status=JobStatus.COMPLETED)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        main,
        "get_tool",
        lambda section, name: SimpleNamespace(config_cls=DummyConfig, workflow_cls=WorkflowStub),
    )

    restarted = main._restart_recorded_job(
        original_job,
        registry_path_override=tmp_path / "registry.sqlite",
        backend_override="local",
        runs_root_override=gui_runs_root,
        emit=None,
    )

    assert restarted.id == "job-restarted"
    assert captured["run_job"].run_directory.parent.parent == gui_runs_root.resolve()
    assert captured["run_job"].run_directory != (tmp_path / "runs" / "job-restarted").resolve()


def test_restart_rebases_old_run_input_paths_into_new_run(monkeypatch, tmp_path) -> None:
    """Restart should copy old-run-bound config inputs into the fresh run directory."""
    original_run = tmp_path / "original-run"
    original_run.mkdir()
    old_upload = original_run / "uploads" / "ligand.sdf"
    old_upload.parent.mkdir(parents=True)
    old_upload.write_text("ligand-data", encoding="utf-8")
    old_support = original_run / "results" / "support.txt"
    old_support.parent.mkdir(parents=True)
    old_support.write_text("support-data", encoding="utf-8")
    external_path = tmp_path / "external.sdf"
    external_path.write_text("external-data", encoding="utf-8")

    config_payload = RestartPathConfig(
        backend="local",
        run_directory=tmp_path / "stale-run-dir",
        input_path=old_upload,
        extra_paths=[old_upload],
        nested=NestedRestartConfig(support_path=old_support),
        external_path=external_path,
    ).model_dump()
    (original_run / "config.json").write_text(json.dumps(config_payload, indent=2, default=str), encoding="utf-8")
    original_job = Job(
        id="job-original",
        tool_name="dummy-tool",
        backend="local",
        run_directory=original_run,
        metadata={"section": "demo"},
    )

    captured = {}

    class WorkflowStub:
        def __init__(self, cfg, backend_name=None):
            captured["cfg"] = cfg
            self.config = cfg
            self.backend_name = backend_name or cfg.backend
            self.tool_name = "dummy-tool"

        def prepare_job(self):
            run_dir = (tmp_path / "runs" / "job-restarted-local").resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "config.json").write_text(
                json.dumps(self.config.model_dump(), indent=2, default=str),
                encoding="utf-8",
            )
            return Job(
                id="job-restarted-local",
                tool_name=self.tool_name,
                backend=self.backend_name,
                run_directory=run_dir,
                metadata={"section": "demo", "backend": self.backend_name},
            )

        def run(self, job):
            captured["run_job"] = job
            return Result(job_id=job.id, tool_name=job.tool_name, status=JobStatus.COMPLETED)

    monkeypatch.setattr(
        main,
        "get_job",
        lambda requested_job_id, registry_path=None: original_job if requested_job_id == "job-original" else None,
    )
    monkeypatch.setattr(
        main,
        "get_tool",
        lambda section, name: SimpleNamespace(config_cls=RestartPathConfig, workflow_cls=WorkflowStub),
    )
    monkeypatch.setattr(main, "record_job", lambda job, registry_path=None: None)

    main.restart(
        "job-original",
        registry=None,
        backend=None,
        run_directory=None,
        slurm_partition=None,
        slurm_time=None,
        slurm_account=None,
        slurm_nodes=None,
        slurm_ntasks=None,
        slurm_cpus_per_task=None,
        slurm_setup=[],
        slurm_env_pack=None,
        slurm_wheelhouse=None,
        slurm_requirements=None,
        job_name=None,
        sbatch_option=[],
    )

    restarted_run_dir = captured["run_job"].run_directory.resolve()
    rebased_upload = restarted_run_dir / "uploads" / "ligand.sdf"
    rebased_support = restarted_run_dir / "results" / "support.txt"

    assert captured["cfg"].input_path == rebased_upload
    assert captured["cfg"].extra_paths == [rebased_upload]
    assert captured["cfg"].nested.support_path == rebased_support
    assert captured["cfg"].external_path == external_path
    assert rebased_upload.read_text(encoding="utf-8") == "ligand-data"
    assert rebased_support.read_text(encoding="utf-8") == "support-data"

    saved_config = json.loads((restarted_run_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_config["input_path"] == str(rebased_upload)
    assert saved_config["extra_paths"] == [str(rebased_upload)]
    assert saved_config["nested"]["support_path"] == str(rebased_support)
    assert saved_config["external_path"] == str(external_path)


def test_restart_slurm_submits_fresh_job_without_stale_backend_metadata(monkeypatch, tmp_path, capsys) -> None:
    """Restarting a Slurm job should create a new job and submit without reusing old Slurm ids."""
    original_run = tmp_path / "original-run"
    original_run.mkdir()
    compressed_input = tmp_path / "input.tsv.gz"
    with gzip.open(compressed_input, "wt", encoding="utf-8") as handle:
        handle.write("id\n1\n")
    config_payload = DummyConfig(
        backend="slurm",
        input_path=compressed_input,
    ).model_dump()
    (original_run / "config.json").write_text(json.dumps(config_payload, indent=2, default=str), encoding="utf-8")
    original_job = Job(
        id="job-original-slurm",
        tool_name="dummy-tool",
        backend="slurm",
        run_directory=original_run,
        metadata={"section": "demo", "slurm_job_id": "12345"},
    )

    captured = {"recorded": []}

    class WorkflowStub:
        def __init__(self, cfg, backend_name=None):
            captured["cfg"] = cfg
            self.config = cfg
            self.backend_name = backend_name or cfg.backend
            self.tool_name = "dummy-tool"

        def prepare_job(self):
            run_dir = (tmp_path / "rerun-slurm").resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
            return Job(
                id="job-restarted-slurm",
                tool_name=self.tool_name,
                backend=self.backend_name,
                run_directory=run_dir,
                metadata={"section": "demo", "backend": self.backend_name},
            )

        def run(self, job):
            raise AssertionError("workflow.run should not be called directly for slurm restarts")

    class FakeSlurmBackend:
        def submit(self, job, run_callable):
            captured["submitted_job"] = job
            captured["run_callable"] = run_callable
            return SimpleNamespace(slurm_job_id="9003")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        main,
        "get_job",
        lambda requested_job_id, registry_path=None: original_job if requested_job_id == "job-original-slurm" else None,
    )
    monkeypatch.setattr(
        main,
        "get_tool",
        lambda section, name: SimpleNamespace(
            config_cls=DummyConfig,
            workflow_cls=WorkflowStub,
            plugin=SimpleNamespace(
                input_ports=(InputPort("input", ArtifactKind.FILE, "input_path"),)
            ),
        ),
    )
    monkeypatch.setattr(execution, "build_backend", lambda *args, **kwargs: FakeSlurmBackend())

    main.restart(
        "job-original-slurm",
        registry=None,
        backend=None,
        run_directory=None,
        slurm_partition=None,
        slurm_time=None,
        slurm_account=None,
        slurm_nodes=None,
        slurm_ntasks=None,
        slurm_cpus_per_task=None,
        slurm_setup=[],
        slurm_env_pack=None,
        slurm_wheelhouse=None,
        slurm_requirements=None,
        job_name=None,
        sbatch_option=[],
    )

    assert captured["cfg"].backend == "slurm"
    assert captured["submitted_job"].id == "job-restarted-slurm"
    assert captured["submitted_job"].id != original_job.id
    assert "slurm_job_id" not in captured["submitted_job"].metadata
    assert captured["submitted_job"].metadata["submission_cwd"] == str(tmp_path.resolve())
    assert captured["run_callable"].staging_mode == "node_local"
    assert captured["run_callable"].plan.bindings[0].source == compressed_input.resolve()
    assert "Submitted to Slurm as job 9003" in capsys.readouterr().out
