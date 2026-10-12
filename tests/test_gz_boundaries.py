"""Tests for the universal gzip input/output boundary in the pipeline executor.

Inputs supplied as ``.gz`` are decompressed at tool runtime;
outputs requested as ``.gz`` are written plain by the tool and gzipped
afterwards. Compressed scatter sources produce compressed shared shards.
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path
from uuid import uuid4

import pytest

from caddforge.config import BaseConfig
from caddforge.core import (
    ArtifactKind,
    InputPort,
    Job,
    JobStatus,
    OutputPort,
    Result,
    Workflow,
)
from caddforge.core.compression import is_gzip_file
from caddforge.core.execution import load_result_for_job
from caddforge.pipeline.executor import PipelineExecutor
from caddforge.pipeline.spec import PipelineDefaults, PipelineSpec, PipelineStageSpec

# ---------------------------------------------------------------------------
# Stub tools
# ---------------------------------------------------------------------------


class GzInputConfig(BaseConfig):
    input_path: Path


class GzInputWorkflow(Workflow):
    """Reads a (plain) TSV and echoes its row count; proves it got plain data."""

    tool_name = "gz-input"

    def __init__(self, config: GzInputConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        # A gzip byte stream would not parse as TSV text; this asserts plain.
        with self.config.input_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        echo = results_dir / "echo.txt"
        echo.write_text(str(len(rows)), encoding="utf-8")
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            metrics={"rows": len(rows)},
            paths={"echo": echo, "seen_input": self.config.input_path},
        )


class GzOutputConfig(BaseConfig):
    output_path: Path


class GzOutputWorkflow(Workflow):
    """Writes a plain TSV to the configured output path and echoes it."""

    tool_name = "gz-output"

    def __init__(self, config: GzOutputConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        out = self.config.output_path
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["id", "score"])
            writer.writerow(["a", "1"])
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            paths={"table": out},
        )


class GzInputPlugin:
    tool_name = "gz-input"
    config_cls = GzInputConfig
    workflow_cls = GzInputWorkflow
    input_ports = (InputPort("input", ArtifactKind.FILE, "input_path"),)
    output_ports = (OutputPort("echo", ArtifactKind.FILE, "echo"),)
    split_contracts = ()


class FailingGzInputWorkflow(GzInputWorkflow):
    tool_name = "failing-gz-input"

    def run(self, job: Job) -> Result:
        raise RuntimeError("intentional failure")


class FailingGzInputPlugin(GzInputPlugin):
    tool_name = "failing-gz-input"
    workflow_cls = FailingGzInputWorkflow


class GzOutputPlugin:
    tool_name = "gz-output"
    config_cls = GzOutputConfig
    workflow_cls = GzOutputWorkflow
    input_ports = ()
    output_ports = (
        OutputPort(
            "table",
            ArtifactKind.TABULAR_SCORES,
            "table",
            config_field="output_path",
        ),
    )
    split_contracts = ()


class ScatterGzConfig(BaseConfig):
    input_path: Path
    output_path: Path


class ScatterGzWorkflow(Workflow):
    tool_name = "scatter-gz"

    def __init__(self, config: ScatterGzConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.config.output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["source"])
            writer.writerow([self.config.input_path.stem])
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            paths={"table": self.config.output_path},
        )


class ScatterGzPlugin:
    tool_name = "scatter-gz"
    config_cls = ScatterGzConfig
    workflow_cls = ScatterGzWorkflow
    input_ports = (InputPort("input", ArtifactKind.FILE, "input_path"),)
    output_ports = (
        OutputPort(
            "table",
            ArtifactKind.TABULAR_SCORES,
            "table",
            config_field="output_path",
        ),
    )
    split_contracts = ()


class ScatterTsvWorkflow(Workflow):
    """Read one transparently staged TSV shard and report its row count."""

    tool_name = "scatter-tsv"

    def __init__(self, config: ScatterGzConfig):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or Path("runs") / job_id)
        return Job(id=job_id, tool_name=self.tool_name, run_directory=run_dir)

    def run(self, job: Job) -> Result:
        assert self.config.input_path.suffix == ".tsv"
        with self.config.input_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.config.output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["rows"])
            writer.writeheader()
            writer.writerow({"rows": len(rows)})
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            paths={"table": self.config.output_path, "seen_input": self.config.input_path},
        )


class ScatterTsvPlugin:
    tool_name = "scatter-tsv"
    config_cls = ScatterGzConfig
    workflow_cls = ScatterTsvWorkflow
    input_ports = (
        InputPort("input", ArtifactKind.TABULAR_SCORES, "input_path"),
    )
    output_ports = (
        OutputPort("table", ArtifactKind.TABULAR_SCORES, "table", config_field="output_path"),
    )
    split_contracts = ()


def _tool_spec(plugin):
    return type(
        "ToolSpec",
        (),
        {
            "section": "dummy",
            "name": plugin.tool_name,
            "config_cls": plugin.config_cls,
            "workflow_cls": plugin.workflow_cls,
            "plugin": plugin,
        },
    )()


def _executor(tmp_path: Path) -> PipelineExecutor:
    return PipelineExecutor(
        PipelineSpec(stages=[], defaults=PipelineDefaults(run_directory=tmp_path / "runs")),
        spec_path=tmp_path / "pipeline.yaml",
    )


# ---------------------------------------------------------------------------
# Direct method tests
# ---------------------------------------------------------------------------


def test_prepare_gz_boundaries_leaves_input_for_runtime(tmp_path: Path) -> None:
    src = tmp_path / "in.tsv.gz"
    with gzip.open(src, "wt", encoding="utf-8") as fh:
        fh.write("id\tscore\na\t1\n")
    executor = _executor(tmp_path)
    stage = PipelineStageSpec(id="s", tool="dummy/gz-input")

    scratch = tmp_path / "scratch"
    prepared, state = executor._prepare_gz_boundaries(
        {"input_path": str(src)},
        GzInputConfig,
        stage,
        GzInputPlugin(),
        scratch_root=scratch,
        input_cache={},
    )

    assert Path(prepared["input_path"]) == src
    assert is_gzip_file(prepared["input_path"])
    assert not scratch.exists()
    assert state.outputs == []


def test_prepare_gz_boundaries_marks_nonexistent_output(tmp_path: Path) -> None:
    executor = _executor(tmp_path)
    stage = PipelineStageSpec(id="s", tool="dummy/gz-output")
    target = tmp_path / "result.tsv.gz"

    prepared, state = executor._prepare_gz_boundaries(
        {"output_path": str(target)},
        GzOutputConfig,
        stage,
        GzOutputPlugin(),
        scratch_root=tmp_path / "scratch",
        input_cache={},
    )

    staging = Path(prepared["output_path"])
    assert staging.parent == target.parent
    assert staging.suffix == ".tsv"
    assert state.outputs[0].requested_path == target
    assert state.outputs[0].result_path_key == "table"


def test_prepare_gz_boundaries_leaves_path_list_for_runtime(tmp_path: Path) -> None:
    class ListConfig(BaseConfig):
        inputs: list[Path]

    a = tmp_path / "one" / "same.sdf.gz"
    same_name = tmp_path / "two" / "same.sdf.gz"
    b = tmp_path / "b.sdf"  # plain, left as-is
    a.parent.mkdir()
    same_name.parent.mkdir()
    with gzip.open(a, "wt", encoding="utf-8") as fh:
        fh.write("molA\n$$$$\n")
    with gzip.open(same_name, "wt", encoding="utf-8") as fh:
        fh.write("molB\n$$$$\n")
    b.write_text("molB\n$$$$\n", encoding="utf-8")
    executor = _executor(tmp_path)
    stage = PipelineStageSpec(id="s", tool="dummy/x")

    plugin = type(
        "P",
        (),
        {"input_ports": (InputPort("inputs", ArtifactKind.FILE, "inputs"),), "output_ports": ()},
    )()
    prepared, _ = executor._prepare_gz_boundaries(
        {"inputs": [str(a), str(same_name), str(b)]},
        ListConfig,
        stage,
        plugin,
        scratch_root=tmp_path / "scratch",
        input_cache={},
    )

    prepared_a, prepared_same_name, prepared_b = [Path(p) for p in prepared["inputs"]]
    assert prepared_a == a
    assert prepared_same_name == same_name
    assert prepared_b == b


def test_finalize_gz_outputs_compresses_and_updates_result(tmp_path: Path) -> None:
    executor = _executor(tmp_path)
    target = tmp_path / "result.tsv.gz"
    stage = PipelineStageSpec(id="s", tool="dummy/gz-output")
    prepared, state = executor._prepare_gz_boundaries(
        {"output_path": target},
        GzOutputConfig,
        stage,
        GzOutputPlugin(),
        scratch_root=tmp_path / "scratch",
        input_cache={},
    )
    produced = Path(prepared["output_path"])
    produced.write_text("id\tscore\na\t1\n", encoding="utf-8")
    job = Job(id="j", tool_name="gz-output", run_directory=tmp_path / "job")
    (Path(job.run_directory) / "results").mkdir(parents=True)
    result = Result(
        job_id="j",
        tool_name="gz-output",
        status=JobStatus.COMPLETED,
        paths={"table": produced},
    )

    executor._finalize_gz_result(job, result, state)

    final = result.paths["table"]
    assert final == target
    assert is_gzip_file(final)
    with gzip.open(final, "rt", encoding="utf-8") as fh:
        assert fh.read() == "id\tscore\na\t1\n"
    assert not produced.exists()


# ---------------------------------------------------------------------------
# End-to-end pipeline runs
# ---------------------------------------------------------------------------


def test_pipeline_decompresses_gz_input_for_tool(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "ligands.tsv.gz"
    with gzip.open(src, "wt", encoding="utf-8") as fh:
        fh.write("id\tscore\na\t1\nb\t2\n")

    plugin = GzInputPlugin()
    monkeypatch.setattr(
        "caddforge.pipeline.executor.get_tool", lambda section, name: _tool_spec(plugin)
    )

    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "gz-in",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "read",
                    "tool": "dummy/gz-input",
                    "config": {"input_path": str(src)},
                    "outputs": {"echo": "echo"},
                }
            ],
        }
    )

    result = PipelineExecutor(spec).run()
    assert result.stage_jobs["read"][0].status == JobStatus.COMPLETED
    job = result.stage_jobs["read"][0]
    persisted = load_result_for_job(job)
    assert persisted is not None
    assert persisted.paths["seen_input"] == src
    assert not (
        Path(result.pipeline_job.run_directory) / "stages" / "read" / "_gz_inputs"
    ).exists()


def test_pipeline_cleans_gzip_input_after_failure(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "ligands.tsv.gz"
    with gzip.open(src, "wt", encoding="utf-8") as fh:
        fh.write("id\tscore\na\t1\n")
    plugin = FailingGzInputPlugin()
    monkeypatch.setattr(
        "caddforge.pipeline.executor.get_tool", lambda section, name: _tool_spec(plugin)
    )
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "gz-failure",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "read",
                    "tool": "dummy/failing-gz-input",
                    "config": {"input_path": str(src)},
                }
            ],
        }
    )
    executor = PipelineExecutor(spec)

    with pytest.raises(RuntimeError, match="intentional failure"):
        executor.run()

    assert not (
        Path(executor.pipeline_job.run_directory) / "stages" / "read" / "_gz_inputs"
    ).exists()


def test_pipeline_compresses_requested_gz_output(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "out" / "scores.tsv.gz"
    target.parent.mkdir()
    target.write_text("stale but not valid gzip\n", encoding="utf-8")

    plugin = GzOutputPlugin()
    monkeypatch.setattr(
        "caddforge.pipeline.executor.get_tool", lambda section, name: _tool_spec(plugin)
    )

    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "gz-out",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "write",
                    "tool": "dummy/gz-output",
                    "config": {"output_path": str(target)},
                    "outputs": {"table": "table"},
                }
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    artifact = result.artifacts["write.table"]
    assert artifact.path == target
    assert is_gzip_file(target)
    with gzip.open(target, "rt", encoding="utf-8") as fh:
        assert fh.read().splitlines() == ["id\tscore", "a\t1"]
    job = result.stage_jobs["write"][0]
    persisted = load_result_for_job(job)
    assert persisted is not None
    assert persisted.paths["table"] == target
    assert persisted.paths["table"].exists()
    # Plain and hidden staging intermediates were removed.
    assert not (tmp_path / "out" / "scores.tsv").exists()
    assert not list(target.parent.glob("*.caddforge.tsv"))


def test_undeclared_supported_gzip_path_is_rejected(tmp_path: Path) -> None:
    class AmbiguousConfig(BaseConfig):
        data_path: Path

    plugin = type("P", (), {"input_ports": (), "output_ports": ()})()
    executor = _executor(tmp_path)

    with pytest.raises(ValueError, match="does not declare"):
        executor._prepare_gz_boundaries(
            {"data_path": tmp_path / "data.csv.gz"},
            AmbiguousConfig,
            PipelineStageSpec(id="s", tool="dummy/ambiguous"),
            plugin,
            scratch_root=tmp_path / "scratch",
            input_cache={},
        )


def test_unrelated_gzip_archive_config_is_untouched(tmp_path: Path) -> None:
    archive = tmp_path / "environment.tar.gz"
    plugin = type("P", (), {"input_ports": (), "output_ports": ()})()
    executor = _executor(tmp_path)

    prepared, state = executor._prepare_gz_boundaries(
        {"slurm_env_pack_path": archive},
        BaseConfig,
        PipelineStageSpec(id="s", tool="dummy/plain"),
        plugin,
        scratch_root=tmp_path / "scratch",
        input_cache={},
    )

    assert prepared["slurm_env_pack_path"] == archive
    assert state.input_remaps == {}
    assert state.outputs == []


def test_exact_result_key_prevents_basename_collision(tmp_path: Path) -> None:
    executor = _executor(tmp_path)
    target = tmp_path / "out" / "scores.tsv.gz"
    prepared, state = executor._prepare_gz_boundaries(
        {"output_path": target},
        GzOutputConfig,
        PipelineStageSpec(id="s", tool="dummy/gz-output"),
        GzOutputPlugin(),
        scratch_root=tmp_path / "scratch",
        input_cache={},
    )
    produced = Path(prepared["output_path"])
    produced.write_text("new\n", encoding="utf-8")
    unrelated = tmp_path / "elsewhere" / "scores.tsv"
    unrelated.parent.mkdir()
    unrelated.write_text("keep\n", encoding="utf-8")
    job = Job(id="j", tool_name="gz-output", run_directory=tmp_path / "job")
    result_dir = Path(job.run_directory) / "results"
    result_dir.mkdir(parents=True)
    result = Result(
        job_id=job.id,
        tool_name=job.tool_name,
        status=JobStatus.COMPLETED,
        paths={"table": produced, "unrelated": unrelated},
    )
    result.save(result_dir / "result_record.json")

    executor._finalize_gz_result(job, result, state)

    assert unrelated.read_text(encoding="utf-8") == "keep\n"
    persisted = load_result_for_job(job)
    assert persisted is not None
    assert persisted.paths == {"table": target, "unrelated": unrelated}


def test_scattered_pipeline_finalizes_unique_gzip_outputs(monkeypatch, tmp_path: Path) -> None:
    inputs = [tmp_path / "a.sdf", tmp_path / "b.sdf"]
    for path in inputs:
        path.write_text("mol\n$$$$\n", encoding="utf-8")
    targets = [tmp_path / "out" / "a.csv.gz", tmp_path / "out" / "b.csv.gz"]
    plugin = ScatterGzPlugin()
    monkeypatch.setattr(
        "caddforge.pipeline.executor.get_tool", lambda section, name: _tool_spec(plugin)
    )
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "scatter-gz",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "write",
                    "tool": "dummy/scatter-gz",
                    "config": {
                        "input_path": [str(path) for path in inputs],
                        "output_path": [str(path) for path in targets],
                    },
                    "scatter": {"by": "input_path", "chunk_size": 1},
                    "outputs": {"table": "table"},
                }
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    assert all(is_gzip_file(path) for path in targets)
    for job, target in zip(result.stage_jobs["write"], targets):
        persisted = load_result_for_job(job)
        assert persisted is not None
        assert persisted.paths["table"] == target
    merged = result.artifacts["write.table"].path
    assert merged is not None and merged.suffix == ".csv"
    with merged.open("r", encoding="utf-8", newline="") as handle:
        assert [row["source"] for row in csv.DictReader(handle)] == ["a", "b"]


def test_pipeline_scatters_gzip_tsv_and_stages_each_compressed_shard(
    monkeypatch, tmp_path: Path
) -> None:
    source = tmp_path / "large.tsv.gz"
    with gzip.open(source, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "score"], delimiter="\t")
        writer.writeheader()
        for index in range(5):
            writer.writerow({"id": f"mol-{index}", "score": index})
    targets = [tmp_path / "out" / f"shard-{index}.csv" for index in range(3)]
    plugin = ScatterTsvPlugin()
    monkeypatch.setattr(
        "caddforge.pipeline.executor.get_tool", lambda section, name: _tool_spec(plugin)
    )
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "scatter-compressed-tsv",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "read",
                    "tool": "dummy/scatter-tsv",
                    "config": {
                        "input_path": source,
                        "output_path": targets,
                    },
                    "scatter": {"by": "input_path", "chunk_size": 2},
                    "outputs": {"table": "table"},
                }
            ],
        }
    )

    result = PipelineExecutor(spec).run()

    shards = sorted(
        (Path(result.pipeline_job.run_directory) / "stages" / "read" / "shards").glob(
            "*.tsv.gz"
        )
    )
    assert len(shards) == 3
    assert all(is_gzip_file(shard) for shard in shards)
    assert not list(shards[0].parent.glob("*.tsv"))
    assert len(result.stage_jobs["read"]) == 3
    for job, shard in zip(result.stage_jobs["read"], shards):
        persisted = load_result_for_job(job)
        assert persisted is not None
        assert persisted.paths["seen_input"] == shard.resolve()
    merged = result.artifacts["read.table"].primary_path()
    with merged.open("r", encoding="utf-8", newline="") as handle:
        assert [int(row["rows"]) for row in csv.DictReader(handle)] == [2, 2, 1]


def test_scattered_pipeline_rejects_shared_gzip_output(monkeypatch, tmp_path: Path) -> None:
    inputs = [tmp_path / "a.sdf", tmp_path / "b.sdf"]
    for path in inputs:
        path.write_text("mol\n$$$$\n", encoding="utf-8")
    target = tmp_path / "out" / "shared.csv.gz"
    plugin = ScatterGzPlugin()
    monkeypatch.setattr(
        "caddforge.pipeline.executor.get_tool", lambda section, name: _tool_spec(plugin)
    )
    spec = PipelineSpec.model_validate(
        {
            "version": 1,
            "name": "scatter-gz-shared",
            "defaults": {
                "backend": "local",
                "run_directory": tmp_path / "runs",
                "registry_path": tmp_path / "registry.sqlite",
            },
            "stages": [
                {
                    "id": "write",
                    "tool": "dummy/scatter-gz",
                    "config": {
                        "input_path": [str(path) for path in inputs],
                        "output_path": str(target),
                    },
                    "scatter": {"by": "input_path", "chunk_size": 1},
                    "outputs": {"table": "table"},
                }
            ],
        }
    )

    with pytest.raises(ValueError, match="one unique path per shard"):
        PipelineExecutor(spec).run()
    assert not target.exists()
