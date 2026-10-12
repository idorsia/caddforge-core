"""Tests for backend-neutral execution-time gzip staging."""

from __future__ import annotations

import errno
import gzip
import os
from pathlib import Path

import pytest
from pydantic import BaseModel

from caddforge.config import BaseConfig
from caddforge.core import (
    ArtifactKind,
    InputCompressionPolicy,
    InputPort,
    Job,
    JobStatus,
    LocalBackend,
    Result,
    SlurmBackend,
    prepare_runtime_callable,
)
from caddforge.core.backends import slurm_runner
from caddforge.core.runtime_context import context_from_job
from caddforge.core.runtime_inputs import (
    RuntimeInputAdapter,
    build_runtime_input_plan,
    materialize_gzip_input,
)


class NestedInput(BaseModel):
    path: Path


class RuntimeConfig(BaseConfig):
    input_path: Path
    inputs: list[NestedInput] = []
    native_path: Path | None = None


class RuntimeWorkflow:
    def __init__(self, config: RuntimeConfig):
        self.config = config
        self.seen: list[Path] = []

    def run(self, job: Job, context) -> Result:
        paths = [self.config.input_path, *(item.path for item in self.config.inputs)]
        self.seen = paths
        for path in paths:
            assert path.suffix != ".gz"
            assert path.read_text(encoding="utf-8") == "payload\n"
        return Result(
            job_id=job.id,
            tool_name=job.tool_name,
            status=JobStatus.COMPLETED,
            paths={"seen": paths},
        )


class RecordingWorkflow(RuntimeWorkflow):
    def run(self, job: Job, context) -> Result:
        seen_path = self.config.input_path
        assert seen_path.suffix != ".gz"
        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        record = results_dir / "runtime_input_path.txt"
        record.write_text(str(seen_path), encoding="utf-8")
        return Result(
            job_id=job.id,
            tool_name=job.tool_name,
            status=JobStatus.COMPLETED,
            paths={"record": record, "seen_input": seen_path},
        )


def _gzip(path: Path, value: str = "payload\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(value)
    return path


def test_runtime_adapter_materializes_nested_inputs_and_restores_config(tmp_path: Path) -> None:
    top = _gzip(tmp_path / "top.tsv.gz")
    nested = _gzip(tmp_path / "nested" / "same.tsv.gz")
    config = RuntimeConfig(input_path=top, inputs=[NestedInput(path=nested)])
    workflow = RuntimeWorkflow(config)
    plan = build_runtime_input_plan(
        config,
        (
            InputPort("top", ArtifactKind.FILE, "input_path"),
            InputPort(
                "nested",
                ArtifactKind.FILE,
                "inputs",
                runtime_selector="inputs[].path",
            ),
        ),
    )
    job = Job(id="runtime-test", tool_name="runtime", run_directory=tmp_path / "run")
    scratch = tmp_path / "scratch"
    context = context_from_job(job, allocated_runtime=True, scratch_dir=scratch)

    result = RuntimeInputAdapter(workflow.run, plan, "node_local")(job, context)

    assert config.input_path == top
    assert config.inputs[0].path == nested
    assert result.paths["seen"] == [top.resolve(), nested.resolve()]
    assert all(str(path).startswith(str(scratch)) for path in workflow.seen)
    assert not (scratch / "caddforge" / "runtime_inputs" / job.id).exists()


def test_runtime_plan_deduplicates_one_source_at_execution(tmp_path: Path) -> None:
    source = _gzip(tmp_path / "same.sdf.gz")
    config = RuntimeConfig(input_path=source, inputs=[NestedInput(path=source)])
    workflow = RuntimeWorkflow(config)
    plan = build_runtime_input_plan(
        config,
        (
            InputPort("top", ArtifactKind.FILE, "input_path"),
            InputPort(
                "nested",
                ArtifactKind.FILE,
                "inputs",
                runtime_selector="inputs[].path",
            ),
        ),
    )
    job = Job(id="dedupe", tool_name="runtime", run_directory=tmp_path / "run")
    context = context_from_job(job, allocated_runtime=True, scratch_dir=tmp_path / "scratch")

    RuntimeInputAdapter(workflow.run, plan, "node_local")(job, context)

    assert workflow.seen[0] == workflow.seen[1]


def test_native_policy_leaves_gzip_unplanned(tmp_path: Path) -> None:
    source = _gzip(tmp_path / "native.gz")
    config = RuntimeConfig(input_path=source)
    plan = build_runtime_input_plan(
        config,
        (
            InputPort(
                "native",
                ArtifactKind.FILE,
                "input_path",
                compression=InputCompressionPolicy.NATIVE,
            ),
        ),
    )

    assert not plan


def test_invalid_gzip_data_fails_before_submission(tmp_path: Path) -> None:
    source = tmp_path / "invalid.tsv.gz"
    source.write_text("not gzip", encoding="utf-8")
    config = RuntimeConfig(input_path=source)

    try:
        build_runtime_input_plan(
            config,
            (InputPort("input", ArtifactKind.FILE, "input_path"),),
        )
    except ValueError as exc:
        assert "not valid gzip data" in str(exc)
    else:
        raise AssertionError("invalid gzip input was accepted")


def test_corrupt_gzip_stream_fails_clearly_and_cleans_staging(tmp_path: Path) -> None:
    source = tmp_path / "truncated.tsv.gz"
    source.write_bytes(b"\x1f\x8b\x08\x00")
    config = RuntimeConfig(input_path=source)
    workflow = RuntimeWorkflow(config)
    plan = build_runtime_input_plan(
        config,
        (InputPort("input", ArtifactKind.FILE, "input_path"),),
    )
    job = Job(id="corrupt", tool_name="runtime", run_directory=tmp_path / "run")
    scratch = tmp_path / "scratch"
    context = context_from_job(job, allocated_runtime=True, scratch_dir=scratch)

    with pytest.raises(RuntimeError, match="Corrupt gzip input"):
        RuntimeInputAdapter(workflow.run, plan, "node_local")(job, context)

    assert config.input_path == source
    assert not (scratch / "caddforge" / "runtime_inputs" / job.id).exists()


def test_serialized_slurm_payload_uses_node_local_scratch(tmp_path: Path, monkeypatch) -> None:
    source = _gzip(tmp_path / "input.tsv.gz")
    config = RuntimeConfig(input_path=source, slurm_nodes=1)
    workflow = RecordingWorkflow(config)
    job = Job(id="slurm-runtime", tool_name="runtime", run_directory=tmp_path / "run")
    run_callable = prepare_runtime_callable(
        workflow.run,
        config,
        (InputPort("input", ArtifactKind.FILE, "input_path"),),
        backend_name="slurm",
    )
    backend = SlurmBackend(runs_root=tmp_path / "runs")
    payload = tmp_path / "run" / "slurm_payload.pkl"
    payload.parent.mkdir(parents=True)
    backend._write_payload(payload, job, run_callable)
    scratch = tmp_path / "slurm-tmp"
    scratch.mkdir()
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_TMPDIR", str(scratch))

    slurm_runner.run_payload(payload)

    seen = (tmp_path / "run" / "results" / "runtime_input_path.txt").read_text(
        encoding="utf-8"
    )
    assert seen.startswith(str(scratch / "caddforge" / "runtime_inputs"))
    assert not Path(seen).exists()


def test_local_async_payload_uses_and_cleans_local_temp(
    tmp_path: Path, monkeypatch
) -> None:
    source = _gzip(tmp_path / "input.tsv.gz")
    config = RuntimeConfig(input_path=source)
    workflow = RecordingWorkflow(config)
    job = Job(id="local-async-runtime", tool_name="runtime", run_directory=tmp_path / "run")
    run_callable = prepare_runtime_callable(
        workflow.run,
        config,
        (InputPort("input", ArtifactKind.FILE, "input_path"),),
        backend_name="local",
    )
    backend = LocalBackend(
        runs_root=tmp_path / "runs",
        async_mode=True,
        registry_path=tmp_path / "registry.sqlite",
    )
    source_root = Path(__file__).parents[1] / "src"
    tests_root = Path(__file__).parent
    existing_pythonpath = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH",
        f"{source_root}{os.pathsep}{tests_root}"
        if not existing_pythonpath
        else f"{source_root}{os.pathsep}{tests_root}{os.pathsep}{existing_pythonpath}",
    )

    handle = backend.submit(job, run_callable)
    assert handle.pid is not None
    backend._processes[job.id].wait(timeout=20)

    seen = (tmp_path / "run" / "results" / "runtime_input_path.txt").read_text(
        encoding="utf-8"
    )
    assert "caddforge-local-async-runtime-inputs-" in seen
    assert not Path(seen).exists()


def test_multi_node_slurm_uses_private_shared_staging(tmp_path: Path) -> None:
    source = _gzip(tmp_path / "input.tsv.gz")
    config = RuntimeConfig(input_path=source, slurm_nodes=2)
    workflow = RecordingWorkflow(config)
    job = Job(id="multi-node", tool_name="runtime", run_directory=tmp_path / "run")
    run_callable = prepare_runtime_callable(
        workflow.run,
        config,
        (InputPort("input", ArtifactKind.FILE, "input_path"),),
        backend_name="slurm",
    )
    context = context_from_job(job, allocated_runtime=True, scratch_dir=tmp_path / "scratch")

    run_callable(job, context)

    seen = (tmp_path / "run" / "results" / "runtime_input_path.txt").read_text(
        encoding="utf-8"
    )
    assert seen.startswith(str(tmp_path / "run" / ".caddforge" / "runtime_inputs"))
    assert not Path(seen).exists()


def test_scratch_exhaustion_has_actionable_error(tmp_path: Path, monkeypatch) -> None:
    source = _gzip(tmp_path / "input.tsv.gz")

    def _disk_full(*args, **kwargs):
        del args, kwargs
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("caddforge.core.runtime_inputs.shutil.copyfileobj", _disk_full)

    try:
        materialize_gzip_input(source, tmp_path / "scratch")
    except RuntimeError as exc:
        message = str(exc)
        assert "Insufficient runtime scratch space" in message
        assert str(source) in message
        assert str(tmp_path / "scratch") in message
    else:
        raise AssertionError("scratch exhaustion did not fail")
