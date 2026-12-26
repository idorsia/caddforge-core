"""Real detached synthetic tool chains; never scientific/user data."""

import importlib
import json
import os
import time
from pathlib import Path

import pytest

from caddforge.core import JobStatus
from caddforge.core.execution import load_result_for_job
from caddforge.core.job_registry import get_job
from caddforge.core.job_resume import plan_job_resume, resume_recorded_job
from caddforge.pipeline import PipelineRunConfig, PipelineSpec, PipelineWorkflow

TOY = """
from pathlib import Path
from uuid import uuid4
from caddforge.config import BaseConfig
from caddforge.core import Job, JobStatus, Result, InputPort, OutputPort, ArtifactKind
from caddforge.core.filesystem import copy_verified
class Config(BaseConfig):
    source: Path
    fail_marker: Path|None = None
    wait_marker: Path|None = None
class Workflow:
    def __init__(self, config): self.config=config
    def prepare_job(self):
        root=self.config.run_directory;root.mkdir(parents=True,exist_ok=True)
        return Job(uuid4().hex,'copy',run_directory=root,metadata={'section':'synthetic'})
    def run(self,job,context=None):
        if self.config.wait_marker:
            import time
            while not self.config.wait_marker.exists(): time.sleep(.02)
        if self.config.fail_marker and not self.config.fail_marker.exists():
            self.config.fail_marker.write_text('failed once')
            raise RuntimeError('synthetic interruption')
        out=Path(job.run_directory)/'results/copy.txt';out.parent.mkdir(exist_ok=True)
        copy_verified(self.config.source,out)
        return Result(job.id,job.tool_name,JobStatus.COMPLETED,paths={'copy':out})
class Tool:
    section='synthetic';name='copy';config_cls=Config;workflow_cls=Workflow
    input_ports=(InputPort('source',ArtifactKind.FILE,'source'),)
    output_ports=(OutputPort('copy',ArtifactKind.FILE,'copy'),)
"""


def fixture(tmp_path, monkeypatch, *, fail=False):
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "synthetic_chain.py").write_text(TOY)
    monkeypatch.syspath_prepend(str(modules))
    monkeypatch.setenv("PYTHONPATH", str(modules) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "synthetic_chain:Tool")
    importlib.invalidate_caches()
    source = tmp_path / "input.txt"
    source.write_text("synthetic immutable input")
    second = {"fail_marker": str(tmp_path / "failed-once")} if fail else {}
    spec = PipelineSpec.model_validate(
        {
            "stages": [
                {"id": "prepare", "tool": "synthetic/copy", "config": {"source": str(source)}},
                {
                    "id": "calculate",
                    "tool": "synthetic/copy",
                    "config": second,
                    "inputs": {"source": "prepare.copy"},
                },
            ]
        }
    )
    cfg = PipelineRunConfig(
        pipeline=spec,
        run_directory=tmp_path / "runs/chain",
        registry_path=tmp_path / "registry.sqlite",
        poll_interval_seconds=0.05,
    )
    return cfg, PipelineWorkflow(cfg)


def wait_stopped(plan):
    for _ in range(100):
        review = plan()
        if review.eligible:
            return review
        time.sleep(0.05)
    return review


def test_real_chain_uses_verified_artifacts_and_registered_child_ownership(tmp_path, monkeypatch):
    cfg, workflow = fixture(tmp_path, monkeypatch)
    job = workflow.submit(local_async=False)
    result = load_result_for_job(job)
    assert result.status == JobStatus.COMPLETED, result.to_dict()
    ledger = json.loads((Path(job.run_directory) / "pipeline-stages.json").read_text())
    for stage in ("prepare", "calculate"):
        child = get_job(ledger[stage]["job_id"], registry_path=cfg.registry_path)
        assert child.metadata["parent_job_id"] == job.id
        assert load_result_for_job(child).paths["copy"].read_text() == "synthetic immutable input"
    assert len(ledger["prepare"]["bound_sha256"]) == 1


def test_reviewed_recovery_reuses_preparation_and_retries_stopped_failed_stage(
    tmp_path, monkeypatch
):
    cfg, workflow = fixture(tmp_path, monkeypatch, fail=True)
    job = workflow.submit(local_async=False)
    assert load_result_for_job(job).status == JobStatus.FAILED
    before = json.loads((Path(job.run_directory) / "pipeline-stages.json").read_text())
    review = wait_stopped(
        lambda: plan_job_resume(job, registry_path=cfg.registry_path, runs_root=tmp_path / "runs")
    )
    assert review.eligible, review.blockers
    resumed = resume_recorded_job(
        job,
        registry_path=cfg.registry_path,
        runs_root=tmp_path / "runs",
        idempotency_key="recover-synthetic-chain-12345",
        expected_fingerprint=review.fingerprint,
        local_async=False,
    )
    assert load_result_for_job(resumed).status == JobStatus.COMPLETED
    after = json.loads((Path(job.run_directory) / "pipeline-stages.json").read_text())
    assert before["prepare"]["job_id"] == after["prepare"]["job_id"]
    assert before["calculate"]["job_id"] != after["calculate"]["job_id"]


def test_changed_preparation_is_rejected_on_recovery(tmp_path, monkeypatch):
    cfg, workflow = fixture(tmp_path, monkeypatch, fail=True)
    job = workflow.submit(local_async=False)
    ledger = json.loads((Path(job.run_directory) / "pipeline-stages.json").read_text())
    Path(next(iter(ledger["prepare"]["bound_sha256"]))).write_text("changed")
    review = plan_job_resume(job, registry_path=cfg.registry_path, runs_root=tmp_path / "runs")
    assert not review.eligible
    assert any("preparation output changed" in reason for reason in review.blockers)


def test_coordinator_recovery_requires_worker_exit_after_a_failed_result(tmp_path, monkeypatch):
    from caddforge.core.backends.local import LocalBackend
    from caddforge.core.execution_state import read_state

    cfg, workflow = fixture(tmp_path, monkeypatch, fail=True)
    job = workflow.submit(local_async=False)
    ledger = json.loads((Path(job.run_directory) / "pipeline-stages.json").read_text())
    failed = get_job(ledger["calculate"]["job_id"], registry_path=cfg.registry_path)
    assert read_state(failed)["phase"] == "terminal"
    assert load_result_for_job(failed).status == JobStatus.FAILED

    exited = False
    observe_status = LocalBackend.observe_status

    def observe_worker(backend, child):
        if child.id == failed.id:
            return JobStatus.FAILED if exited else JobStatus.RUNNING
        return observe_status(backend, child)

    monkeypatch.setattr(LocalBackend, "observe_status", observe_worker)
    args = {"registry_path": cfg.registry_path, "runs_root": tmp_path / "runs"}
    review = plan_job_resume(job, **args)
    assert not review.eligible
    assert any(failed.id in reason for reason in review.blockers)

    exited = True
    review = plan_job_resume(job, **args)
    assert review.eligible, review.blockers
    assert any(task.job_id == failed.id and task.action == "retry stopped stage" for task in review.tasks)


def wait_for_stage(job, registry, *, terminal=False):
    from caddforge.core.status_refresh import refresh_job_status

    for _ in range(500):
        latest = get_job(job.id, registry_path=registry)
        if terminal:
            latest = refresh_job_status(latest, registry_path=registry)
            if latest.status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
                return latest
        elif latest.metadata.get("child_job_ids"):
            child = get_job(latest.metadata["child_job_ids"][0], registry_path=registry)
            if child.status == JobStatus.RUNNING:
                return latest
        time.sleep(0.02)
    raise AssertionError("Synthetic stage did not reach the expected state")


def test_cancel_stops_the_chain_before_calculation_submission(tmp_path, monkeypatch):
    from caddforge.config import BaseConfig
    from caddforge.core.job_control import cancel_workflow_job

    cfg, workflow = fixture(tmp_path, monkeypatch)
    cfg.pipeline.stages[0].config["wait_marker"] = str(tmp_path / "release")
    job = workflow.submit(local_async=True)
    try:
        latest = wait_for_stage(job, cfg.registry_path)
        cancel_workflow_job(latest, BaseConfig(registry_path=cfg.registry_path))
        assert get_job(job.id, registry_path=cfg.registry_path).status == JobStatus.CANCELLED
        assert not (job.run_directory / "stages/calculate").exists()
    finally:
        (tmp_path / "release").touch()


def test_coordinator_recovery_monitors_live_stage_without_duplicate_submission(
    tmp_path, monkeypatch
):
    import signal

    from caddforge.core.status_refresh import refresh_job_status

    cfg, workflow = fixture(tmp_path, monkeypatch)
    cfg.pipeline.stages[0].config["wait_marker"] = str(tmp_path / "release")
    job = workflow.submit(local_async=True)
    latest = wait_for_stage(job, cfg.registry_path)
    original_child = latest.metadata["child_job_ids"][0]
    try:
        os.killpg(latest.metadata["local_pid"], signal.SIGTERM)
        for _ in range(100):
            latest = refresh_job_status(
                get_job(job.id, registry_path=cfg.registry_path), registry_path=cfg.registry_path
            )
            if latest.status == JobStatus.FAILED:
                break
            time.sleep(0.02)
        review = wait_stopped(
            lambda: plan_job_resume(
                latest, registry_path=cfg.registry_path, runs_root=tmp_path / "runs"
            )
        )
        assert review.eligible, review.blockers
        assert any(t.action == "monitor existing stage" for t in review.tasks)
        resumed = resume_recorded_job(
            latest,
            registry_path=cfg.registry_path,
            runs_root=tmp_path / "runs",
            idempotency_key="coordinator-recovery-123456",
            expected_fingerprint=review.fingerprint,
        )
        (tmp_path / "release").touch()
        finished = wait_for_stage(resumed, cfg.registry_path, terminal=True)
        assert finished.status == JobStatus.COMPLETED, load_result_for_job(finished).to_dict()
        ledger = json.loads((job.run_directory / "pipeline-stages.json").read_text())
        assert ledger["prepare"]["job_id"] == original_child
    finally:
        (tmp_path / "release").touch()


@pytest.mark.parametrize("failed", [False, True])
def test_slurm_stage_compute_is_preserved_and_failure_blocks_downstream(
    tmp_path, monkeypatch, failed
):
    import caddforge.pipeline.workflow as pipeline
    from caddforge.core import Result
    from caddforge.core.job_registry import record_job
    from caddforge.core.lifecycle import persist_result

    cfg, workflow = fixture(tmp_path, monkeypatch)
    cfg.pipeline.stages[0].config.update(
        backend="slurm", slurm_cpus_per_task=1, sbatch_options=["--mem=2G"]
    )
    cfg.pipeline.stages[1].config.update(
        backend="slurm", slurm_cpus_per_task=8, sbatch_options=["--gres=gpu:1"]
    )
    calls = []
    original_submit = pipeline.submit_workflow

    def fake_submit(science, config, **kwargs):
        if isinstance(science, PipelineWorkflow):
            return original_submit(science, config, **kwargs)
        calls.append((config.slurm_cpus_per_task, config.sbatch_options))
        child = science.prepare_job()
        child.backend = "slurm"
        kwargs["prepared_job_callback"](child)
        record_job(child, cfg.registry_path)
        result = (
            Result(child.id, child.tool_name, JobStatus.FAILED) if failed else science.run(child)
        )
        persist_result(child, result, registry_path=cfg.registry_path)
        return child

    monkeypatch.setattr(pipeline, "submit_workflow", fake_submit)
    # The coordinator is now scheduled too; run this synthetic allocation inline.
    def scheduled(backend, parent, run):
        from caddforge.core.lifecycle import execute_job
        from caddforge.core.runtime_context import local_runtime_context
        from caddforge.core.backends.slurm import SlurmJobHandle
        execute_job(parent, run, local_runtime_context(parent), registry_path=cfg.registry_path)
        return SlurmJobHandle(parent.id, "100")
    monkeypatch.setattr("caddforge.core.backends.slurm.SlurmBackend.submit", scheduled)
    job = workflow.submit(local_async=False)
    assert calls == ([(1, ["--mem=2G"])] if failed else [(1, ["--mem=2G"]), (8, ["--gres=gpu:1"])])
    assert load_result_for_job(job).status == (JobStatus.FAILED if failed else JobStatus.COMPLETED)


def test_recovery_inspection_reads_metadata_without_hashing_scientific_inputs(
    tmp_path, monkeypatch
):
    import caddforge.pipeline.workflow as pipeline

    cfg, workflow = fixture(tmp_path, monkeypatch, fail=True)
    job = workflow.submit(local_async=False)
    monkeypatch.setattr(
        pipeline,
        "file_sha256",
        lambda *a: (_ for _ in ()).throw(AssertionError("request must not hash data")),
    )
    tasks = pipeline.inspect_pipeline(job, cfg)
    assert any(t.action == "reuse verified stage" for t in tasks)


def test_prepared_workflow_is_discoverable_under_the_calculation_tool(tmp_path):
    from caddforge.core import Job
    from caddforge.core.job_registry import query_jobs, record_job

    registry = tmp_path / "registry.sqlite"
    parent = Job(
        "parent", "run", metadata={"section": "pipeline", "source_tool_id": "example/science"}
    )
    record_job(parent, registry)
    assert query_jobs(registry_path=registry, tool="example/science")[1] == 1
    assert query_jobs(registry_path=registry, tool="pipeline/run")[1] == 1
    assert query_jobs(registry_path=registry, search="example/science")[1] == 1
    assert query_jobs(registry_path=registry, tool="other/science")[1] == 0


def test_unacknowledged_stage_cannot_be_mistaken_for_monitorable_work(tmp_path, monkeypatch):
    from caddforge.core import Job
    from caddforge.core.job_registry import record_job
    from caddforge.pipeline.workflow import inspect_pipeline

    cfg, workflow = fixture(tmp_path, monkeypatch)
    parent = workflow.prepare_job()
    child = Job(
        "unacknowledged",
        "copy",
        backend="local",
        run_directory=parent.run_directory / "stages/prepare/unknown",
        metadata={"section": "synthetic", "parent_job_id": parent.id},
    )
    child.save_metadata(child.run_directory / "metadata.json")
    record_job(child, cfg.registry_path)
    (parent.run_directory / "pipeline-stages.json").write_text(
        json.dumps({"prepare": {"job_id": child.id, "phase": "submitting"}})
    )
    tasks = inspect_pipeline(parent, cfg)
    assert any(
        "no acknowledged backend handle" in blocker for task in tasks for blocker in task.blockers
    )
    assert not any(task.action == "monitor existing stage" for task in tasks)


def table_fixture(tmp_path, monkeypatch, *, fail=False, pause=False):
    """Filter a CSV, then run a real local copy worker per retained row."""
    cfg, _ = fixture(tmp_path, monkeypatch)
    module = tmp_path / "modules/synthetic_tables.py"
    module.write_text(
        TOY.replace("copy.txt", "copy.csv")
        .replace(
            "paths={'copy':out}",
            "paths={'copy':out},extra={'artifact_sha256':{'copy':__import__('hashlib').sha256(out.read_bytes()).hexdigest()}}",
        )
        .replace("    source: Path", "    source: Path\n    output: Path | None = None")
        .replace("out=Path(job.run_directory)", "out=self.config.output or Path(job.run_directory)")
        .replace("ArtifactKind.FILE,'copy')", "ArtifactKind.FILE,'copy',config_field='output')")
        .replace("import time", 'import time; (Path(job.run_directory)/"entered").touch()')
        .replace(
            "if self.config.fail_marker and",
            "if self.config.fail_marker and job.metadata['shard_index'] == int(self.config.fail_marker.name[-1]) and",
        )
    )
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "synthetic_tables:Tool")
    source = tmp_path / "input.csv"
    source.write_text("id,rank\nc,3\na,1\nb,2\n")
    settings = {}
    if fail:
        settings["fail_marker"] = str(tmp_path / "failed-1")
    if pause:
        settings["wait_marker"] = str(tmp_path / "release")
    cfg.pipeline = PipelineSpec.model_validate(
        {
            "defaults": {
                "registry_path": str(cfg.registry_path),
                "run_directory": str(tmp_path / "blocking"),
            },
            "stages": [
                {
                    "id": "select",
                    "type": "filter.tabular",
                    "config": {"input_path": str(source), "sort_by": "rank", "top_n": 2},
                },
                {
                    "id": "split",
                    "tool": "synthetic/copy",
                    "config": settings,
                    "inputs": {"source": "select.filtered_table"},
                    "scatter": {"by": "source", "strategy": "csv", "chunk_size": 1},
                },
            ],
        }
    )
    return cfg, PipelineWorkflow(cfg)


def test_detached_table_matches_blocking(tmp_path, monkeypatch):
    from caddforge.pipeline.executor import PipelineExecutor

    cfg, workflow = table_fixture(tmp_path, monkeypatch)
    blocking = PipelineExecutor(cfg.pipeline.model_copy(deep=True)).run()
    job = workflow.submit(local_async=False)
    result = load_result_for_job(job)
    assert result.status == JobStatus.COMPLETED, result.to_dict()
    manifest = json.loads(result.paths["artifact_manifest"].read_text())
    assert [job["status"] for job in manifest["stages"]["split"]] == ["COMPLETED"] * 2
    reduced = manifest["artifacts"]["split.copy"]
    assert Path(reduced["path"]).read_bytes() == blocking.artifacts["split.copy"].path.read_bytes()
    assert Path(reduced["path"]).read_text().splitlines() == ["id,rank", "a,1", "b,2"]
    assert len(reduced["paths"]) == 2


def test_detached_parallel_table_cancellation(tmp_path, monkeypatch):
    from caddforge.config import BaseConfig
    from caddforge.core.job_control import cancel_workflow_job

    cfg, workflow = table_fixture(tmp_path, monkeypatch, pause=True)
    parent = workflow.submit(local_async=True)
    try:
        for _ in range(160):
            current = get_job(parent.id, registry_path=cfg.registry_path)
            children = [
                get_job(key, registry_path=cfg.registry_path)
                for key in current.metadata["child_job_ids"]
            ]
            active = [
                job for job in children if job and (Path(job.run_directory) / "entered").exists()
            ]
            if len(active) == 2:
                # Workers can enter before the coordinator commits both submissions.
                journal = json.loads((parent.run_directory / "pipeline-stages.json").read_text())
                submitted = {
                    entry["job_id"] for entry in journal["split"]["shards"].values()
                    if entry["phase"] == "submitted"
                }
                if submitted == {job.id for job in active}:
                    break
            time.sleep(0.05)
        cancel_workflow_job(current, BaseConfig(registry_path=cfg.registry_path))
        assert len(active) == 2
        assert len(children) == 3
        for child in active:
            assert get_job(child.id, registry_path=cfg.registry_path).status == JobStatus.CANCELLED
        assert get_job(parent.id, registry_path=cfg.registry_path).status == JobStatus.CANCELLED
        assert not (parent.run_directory / "stages/split/reduced").exists()
    finally:
        (tmp_path / "release").touch()


def test_partial_scatter_retry(tmp_path, monkeypatch):
    cfg, workflow = table_fixture(tmp_path, monkeypatch, fail=True)
    parent = workflow.submit(local_async=False)
    assert load_result_for_job(parent).status == JobStatus.FAILED
    journal = parent.run_directory / "pipeline-stages.json"
    before = json.loads(journal.read_text())
    assert before["split"]["shards"]["0"]["outputs"]
    assert not (parent.run_directory / "stages/split/reduced").exists()
    args = dict(registry_path=cfg.registry_path, runs_root=tmp_path / "runs")
    review = wait_stopped(lambda: plan_job_resume(parent, **args))
    assert review.eligible, review.blockers
    resumed = resume_recorded_job(
        parent,
        **args,
        expected_fingerprint=review.fingerprint,
        idempotency_key="retry-stopped-shard",
        local_async=False,
    )
    result = load_result_for_job(resumed)
    assert result.status == JobStatus.COMPLETED, result.to_dict()
    after = json.loads(journal.read_text())
    assert after["select"] == before["select"]
    assert after["split"]["shards"]["0"] == before["split"]["shards"]["0"]
    assert after["split"]["shards"]["1"]["job_id"] == before["split"]["shards"]["1"]["job_id"]
    assert after["split"]["phase"] == "completed"
    assert (parent.run_directory / "stages/split/reduced/copy.csv").read_text().splitlines() == [
        "id,rank",
        "a,1",
        "b,2",
    ]


@pytest.mark.parametrize("mutation", ["output", "split", "unknown", "foreign", "missing"])
def test_scatter_recovery_rejects_changed_evidence(tmp_path, monkeypatch, mutation):
    cfg, workflow = table_fixture(tmp_path, monkeypatch, fail=True)
    parent = workflow.submit(local_async=False)
    root = parent.run_directory
    journal = root / "pipeline-stages.json"
    record = json.loads(journal.read_text())
    stage = record["split"]
    first = stage["shards"]["0"]
    if mutation == "missing":
        del stage["shards"]["0"]
        journal.write_text(json.dumps(record))
    elif mutation == "unknown":
        stage["shards"]["1"] = {"phase": "submitting"}
        journal.write_text(json.dumps(record))
    elif mutation == "foreign":
        first["job_id"] = record["select"]["job_id"]
        journal.write_text(json.dumps(record))
    else:
        path = next(
            Path(p)
            for p in (first["outputs"] if mutation == "output" else first["inputs"])
            if p.endswith(".csv")
        )
        path.write_text("changed")
    args = dict(registry_path=cfg.registry_path, runs_root=tmp_path / "runs")
    if mutation in {"unknown", "foreign", "missing"}:
        plan = plan_job_resume(parent, **args)
        assert not plan.eligible and any("scatter" in s.lower() for s in plan.blockers)
        return
    plan = wait_stopped(lambda: plan_job_resume(parent, **args))
    if plan.eligible:
        resumed = resume_recorded_job(
            parent,
            **args,
            expected_fingerprint=plan.fingerprint,
            idempotency_key="reject-stale-shard",
            local_async=False,
        )
        result = load_result_for_job(resumed)
        assert result.status == JobStatus.FAILED and "changed" in result.metrics["error"]
    else:
        assert any("changed" in s for s in plan.blockers)
    assert not (root / "stages/split/reduced").exists()


def test_resume_monitors_both_live_shards(tmp_path, monkeypatch):
    cfg, workflow = table_fixture(tmp_path, monkeypatch, pause=True)
    cfg.wait_timeout_seconds = 1
    parent = workflow.submit(local_async=False)
    try:
        assert load_result_for_job(parent).status == JobStatus.FAILED
        args = dict(registry_path=cfg.registry_path, runs_root=tmp_path / "runs")
        journal = parent.run_directory / "pipeline-stages.json"
        before = json.loads(journal.read_text())["split"]["shards"]
        assert len(before) == 2
        review = wait_stopped(lambda: plan_job_resume(parent, **args))
        assert review.eligible, review.blockers
        assert sum(task.action == "monitor existing shard" for task in review.tasks) == 2
        resumed = resume_recorded_job(
            parent,
            **args,
            expected_fingerprint=review.fingerprint,
            idempotency_key="monitor-live-shards",
        )
        (tmp_path / "release").touch()
        end = wait_for_stage(resumed, cfg.registry_path, terminal=True)
        assert end.status == JobStatus.COMPLETED, load_result_for_job(end).to_dict()
        after = json.loads(journal.read_text())["split"]["shards"]
        assert [row["job_id"] for row in before.values()] == [
            row["job_id"] for row in after.values()
        ]
        assert len(end.metadata["child_job_ids"]) == 3
    finally:
        (tmp_path / "release").touch()


def test_failed_first_shard_cannot_hide_modified_sibling(tmp_path, monkeypatch):
    from caddforge.core.status_refresh import refresh_job_status

    cfg, workflow = table_fixture(tmp_path, monkeypatch, fail=True)
    cfg.pipeline.stages[1].config["fail_marker"] = str(tmp_path / "failed-0")
    parent = workflow.submit(local_async=False)
    root = parent.run_directory
    stage = json.loads((root / "pipeline-stages.json").read_text())["split"]
    assert "outputs" not in stage["shards"]["1"]
    args = dict(registry_path=cfg.registry_path, runs_root=tmp_path / "runs")
    for _ in range(100):
        child = get_job(stage["shards"]["1"]["job_id"], registry_path=cfg.registry_path)
        if refresh_job_status(child, registry_path=cfg.registry_path).status == JobStatus.COMPLETED:
            break
        time.sleep(0.05)
    result = load_result_for_job(child)
    assert result.extra["committed_outputs"]
    result.paths["copy"].write_text("id,rank\nchanged,8\n")
    review = wait_stopped(lambda: plan_job_resume(parent, **args))
    assert review.eligible, review.blockers
    resumed = resume_recorded_job(
        parent,
        **args,
        expected_fingerprint=review.fingerprint,
        idempotency_key="reverse-failure-evidence",
        local_async=False,
    )
    assert load_result_for_job(resumed).status == JobStatus.FAILED
    assert not (root / "stages/split/reduced").exists()
    assert not (root / "stages/split/shard_00000/results/attempts").exists()


@pytest.mark.parametrize("interrupt", [None, "before", "after"])
def test_single_scatter_gzip_output(tmp_path, monkeypatch, interrupt):
    import gzip

    cfg, workflow = table_fixture(tmp_path, monkeypatch)
    stage = cfg.pipeline.stages[1]
    stage.scatter.chunk_size = 10
    path = tmp_path / "selected.csv.gz"
    stage.config["output"] = str(path)
    from caddforge.pipeline.executor import PipelineExecutor

    original = PipelineExecutor._persist_completed_result

    def save(job, result):
        if interrupt == "before":
            raise OSError("interruption before canonical commit")
        original(job, result)
        if interrupt == "after":
            raise OSError("interruption after canonical commit")

    with monkeypatch.context() as patch:
        patch.setattr(PipelineExecutor, "_persist_completed_result", staticmethod(save))
        parent = workflow.submit(local_async=False)
    if interrupt:
        assert load_result_for_job(parent).status == JobStatus.FAILED
        args = dict(registry_path=cfg.registry_path, runs_root=tmp_path / "runs")
        review = wait_stopped(lambda: plan_job_resume(parent, **args))
        assert review.eligible, review.blockers
        parent = resume_recorded_job(
            parent,
            **args,
            expected_fingerprint=review.fingerprint,
            idempotency_key="recover-compression",
            local_async=False,
        )
    result = load_result_for_job(parent)
    assert result.status == JobStatus.COMPLETED, result.to_dict()
    with gzip.open(path, "rt") as data:
        assert data.read().splitlines() == ["id,rank", "a,1", "b,2"]


def test_unconfirmed_cancelled_shard_is_not_retryable(tmp_path):
    from caddforge.config import BaseConfig
    from caddforge.core import Job
    from caddforge.core.execution_state import ExecutionUncertainError, set_phase
    from caddforge.pipeline.shard_journal import action

    child = Job("missing", "copy", status=JobStatus.CANCELLED, run_directory=tmp_path)
    set_phase(child, "cancelled")
    with pytest.raises(ExecutionUncertainError):
        action(child, BaseConfig())


def test_concurrent_shards_use_distinct_gzip_staging(tmp_path, monkeypatch):
    import gzip

    cfg, workflow = table_fixture(tmp_path, monkeypatch)
    paths = [tmp_path / f"{label}.csv.gz" for label in ("a", "b")]
    cfg.pipeline.stages[1].config["output"] = [str(path) for path in paths]
    parent = workflow.submit(local_async=False)
    result = load_result_for_job(parent)
    assert result.status == JobStatus.COMPLETED, result.to_dict()
    from caddforge.core.filesystem import file_sha256

    journal = json.loads((parent.run_directory / "pipeline-stages.json").read_text())
    for index, path in enumerate(paths):
        key = journal["split"]["shards"][str(index)]["job_id"]
        child = get_job(key, registry_path=cfg.registry_path)
        extra = load_result_for_job(child).extra
        assert extra["artifact_sha256"]["copy"] == file_sha256(path)
        assert extra["worker_artifact_sha256"]["copy"] != file_sha256(path)
    for path, expected in zip(paths, ["a,1", "b,2"], strict=True):
        with gzip.open(path, "rt") as data:
            assert data.read().splitlines() == ["id,rank", expected]
