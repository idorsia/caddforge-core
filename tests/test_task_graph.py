"""Dependent execution, failure reduction and scheduler submission ordering."""

from pathlib import Path
from dataclasses import dataclass
import json

import pytest

from caddforge.config import BaseConfig
from caddforge.core import Job, JobStatus, Result
from caddforge.core.task_graph import Task, TaskRunner, submit_task_graph, read_task_result
from caddforge.core.backends.local import LocalBackend
from caddforge.core.backends.slurm import SlurmBackend, SlurmJobHandle
from caddforge.core.execution_state import save_handle
from caddforge.core.lifecycle import persist_result


@dataclass
class DummyRun:
    fail: bool

    def __call__(self, job):
        return Result(
            job.id,
            "dummy",
            JobStatus.FAILED if self.fail and job.id == "pilot" else JobStatus.COMPLETED,
        )


@dataclass
class DummyReduce:
    replicas: list

    def __call__(self, job):
        results = [read_task_result(child) for child in self.replicas]
        status = (
            JobStatus.COMPLETED
            if all(r and r.status == JobStatus.COMPLETED for r in results)
            else JobStatus.FAILED
        )
        return Result(job.id, "dummy", status, metrics={"reduced": 1})


def graph(tmp_path, fail=False, backend="local"):
    cfg = BaseConfig(registry_path=tmp_path / "registry.sqlite", backend=backend)
    pilot = Job(id="pilot", tool_name="dummy", run_directory=tmp_path / "pilot")
    replicas = [
        Job(id=f"replica-{i}", tool_name="dummy", run_directory=tmp_path / f"r{i}")
        for i in range(3)
    ]
    root = Job(id="parent", tool_name="dummy", backend=backend, run_directory=tmp_path / "parent")
    run, reduce = DummyRun(fail), DummyReduce(replicas)
    tasks = [Task(pilot, cfg, run), *[Task(j, cfg, run, dependencies=(pilot,)) for j in replicas]]
    final = Task(root, cfg, reduce, dependencies=tuple([pilot, *replicas]), require_success=False)
    return root, tasks, final


@pytest.mark.parametrize("fail", [False, True])
def test_graph_reduces_success_and_failed_pilot(tmp_path, fail):
    root, tasks, final = graph(tmp_path, fail)
    submit_task_graph(root, tasks, final)
    result = read_task_result(root)
    assert result.status == (JobStatus.FAILED if fail else JobStatus.COMPLETED)
    assert result.metrics["reduced"] == 1
    assert len(root.metadata["child_job_ids"]) == 4
    assert all((Path(t.job.run_directory) / "metadata.json").exists() for t in tasks)


def test_family_export_is_owned_by_parent_including_reused_children(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root, tasks, final = graph(tmp_path / "jobs", fail=True)
    root.metadata.update(results_export_include_children=True, submission_cwd=str(tmp_path), job_name="family")
    final.config.export_results = True
    # The existing fixture deliberately shares config objects between tasks.
    for task in tasks:
        task.job.run_directory = root.run_directory / task.job.id
    submit_task_graph(root, tasks, final)
    assert final.config.export_results is True
    assert len(list(tmp_path.glob("family*"))) == 1
    assert (tmp_path / "family/pilot/results.json").is_file()
    for task in tasks:
        metadata = json.loads((task.job.run_directory / "metadata.json").read_text())
        assert metadata["metadata"]["export_results"] is False
        # Simulate older completed child metadata reappearing on resume.
        persist_result(task.job, Result(task.job.id, "dummy", JobStatus.COMPLETED), registry_path=final.config.registry_path)
        metadata["status"] = "COMPLETED"
        metadata["metadata"]["export_results"] = True
        (task.job.run_directory / "metadata.json").write_text(json.dumps(metadata))
    submit_task_graph(root, tasks, final)
    assert read_task_result(root).status == JobStatus.COMPLETED
    assert len(list(tmp_path.glob("family*"))) == 1
    assert all(json.loads((t.job.run_directory / "metadata.json").read_text())["metadata"]["export_results"] is False for t in tasks)
    from caddforge.core.job_registry import get_job
    assert all(get_job(t.job.id, registry_path=final.config.registry_path).metadata["export_results"] is False for t in tasks)


def test_slurm_submits_all_nodes_with_native_dependencies(tmp_path, monkeypatch):
    root, tasks, final = graph(tmp_path, backend="slurm")
    calls = []

    class Backend(SlurmBackend):
        def submit(self, job, run):
            calls.append((job.id, list(self.sbatch_options)))
            save_handle(job, slurm_job_id=str(len(calls)))
            return SlurmJobHandle(job.id, str(len(calls)))

    monkeypatch.setattr("caddforge.core.task_graph.build_backend", lambda *a, **k: Backend())
    submit_task_graph(root, tasks, final)
    assert [c[0] for c in calls] == ["pilot", "replica-0", "replica-1", "replica-2", "parent"]
    assert all("--dependency=afterok:1" in c[1] for c in calls[1:4])
    assert "--dependency=afterany:1:2:3:4" in calls[4][1]
    assert "--kill-on-invalid-dep=yes" in calls[1][1]


def test_refuses_unsatisfied_or_cyclic_graph(tmp_path):
    root, tasks, final = graph(tmp_path)
    with pytest.raises(ValueError, match="topologically"):
        submit_task_graph(root, list(reversed(tasks)), final)


def test_task_failure_preserves_canonical_scientific_result(tmp_path):
    root, tasks, final = graph(tmp_path, fail=True)
    LocalBackend(registry_path=final.config.registry_path).submit(
        tasks[0].job, TaskRunner(tasks[0])
    )
    assert read_task_result(tasks[0].job).status == JobStatus.FAILED


def test_detached_coordinator_finishes_without_status_side_effects(tmp_path, monkeypatch):
    import os
    import time

    monkeypatch.setenv(
        "PYTHONPATH", str(Path(__file__).parent) + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    root, tasks, final = graph(tmp_path)
    submit_task_graph(root, tasks, final, local_async=True)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        result = read_task_result(root)
        if result is not None:
            break
        time.sleep(0.05)
    assert result is not None and result.status == JobStatus.COMPLETED
    assert all(read_task_result(t.job).status == JobStatus.COMPLETED for t in tasks)


def test_resume_archives_failures_and_reuses_completed_jobs(tmp_path):
    root, tasks, final = graph(tmp_path, fail=True)
    submit_task_graph(root, tasks, final)
    completed_pilot = Result(tasks[0].job.id, "dummy", JobStatus.COMPLETED)
    persist_result(tasks[0].job, completed_pilot, registry_path=final.config.registry_path)
    for task in tasks[1:]:
        task.run = lambda job: Result(job.id, "dummy", JobStatus.COMPLETED)
    submit_task_graph(root, tasks, final)
    assert read_task_result(root).status == JobStatus.COMPLETED
    assert list((tmp_path / "parent/results/attempts").glob("*/results.json"))


def test_slurm_live_graph_is_not_duplicated(tmp_path, monkeypatch):
    root, tasks, final = graph(tmp_path, backend="slurm")
    root.metadata["slurm_job_id"] = "42"

    class Backend(SlurmBackend):
        def observe_status(self, job):
            return JobStatus.PENDING

        def submit(self, *a, **k):
            pytest.fail("duplicate live submission")

    monkeypatch.setattr("caddforge.core.task_graph.build_backend", lambda *a, **k: Backend())
    assert submit_task_graph(root, tasks, final) is root


def test_incomplete_terminal_dependencies_are_rejected(tmp_path):
    root, tasks, final = graph(tmp_path)
    final.dependencies = (tasks[0].job,)
    with pytest.raises(ValueError, match="every child"):
        submit_task_graph(root, tasks, final)


def test_local_success_only_finalizer_obeys_failed_dependencies(tmp_path):
    root, tasks, final = graph(tmp_path, fail=True)
    final.require_success = True
    submit_task_graph(root, tasks, final)
    result = read_task_result(root)
    assert result.status == JobStatus.FAILED
    assert "reduced" not in result.metrics
    assert result.extra["blocked_by"] == "pilot"


def test_uncertain_scheduler_state_does_not_resubmit(tmp_path, monkeypatch):
    from caddforge.core.execution_state import ExecutionUncertainError

    root, tasks, final = graph(tmp_path, backend="slurm")
    root.metadata["slurm_job_id"] = "42"

    class Backend(SlurmBackend):
        def observe_status(self, job):
            return None

        def submit(self, *args, **kwargs):
            pytest.fail("uncertain execution must not be duplicated")

    monkeypatch.setattr("caddforge.core.task_graph.build_backend", lambda *a, **k: Backend())
    with pytest.raises(ExecutionUncertainError, match="still active"):
        submit_task_graph(root, tasks, final)


def test_concurrent_submit_is_serialized(tmp_path, monkeypatch):
    import threading
    from caddforge.core.execution_state import ExecutionUncertainError

    root, tasks, final = graph(tmp_path, backend="slurm")
    entered, release = threading.Event(), threading.Event()
    calls, errors = [], []

    class Backend(SlurmBackend):
        def submit(self, job, run):
            if job.id == "pilot":
                entered.set()
                assert release.wait(5)
            calls.append(job.id)
            save_handle(job, slurm_job_id=str(len(calls)))
            return SlurmJobHandle(job.id, str(len(calls)))

    monkeypatch.setattr("caddforge.core.task_graph.build_backend", lambda *a, **k: Backend())

    def first():
        try:
            submit_task_graph(root, tasks, final)
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=first)
    thread.start()
    try:
        assert entered.wait(5)
        other, other_tasks, other_final = graph(tmp_path, backend="slurm")
        with pytest.raises(ExecutionUncertainError, match="in progress"):
            submit_task_graph(other, other_tasks, other_final)
    finally:
        release.set()
        thread.join(5)
    assert not errors
    assert calls == ["pilot", "replica-0", "replica-1", "replica-2", "parent"]


def test_lost_submission_acknowledgement_blocks_automatic_retry(tmp_path, monkeypatch):
    from caddforge.core.execution_state import ExecutionUncertainError, set_phase

    root, tasks, final = graph(tmp_path, backend="slurm")
    calls = []

    class Backend(SlurmBackend):
        def submit(self, job, run):
            calls.append(job.id)
            set_phase(job, "submitting")
            raise OSError("connection lost after submission")

    monkeypatch.setattr("caddforge.core.task_graph.build_backend", lambda *a, **k: Backend())
    with pytest.raises(ExecutionUncertainError, match="acknowledgement"):
        submit_task_graph(root, tasks, final)
    with pytest.raises(ExecutionUncertainError, match="acknowledged handle"):
        submit_task_graph(root, tasks, final)
    assert calls == ["pilot"]


def test_graph_cancellation_restores_handles_missing_from_metadata(tmp_path, monkeypatch):
    from caddforge.core.task_graph import cancel_task_graph

    root, tasks, final = graph(tmp_path, backend="slurm")
    cancelled = []

    class Backend(SlurmBackend):
        def submit(self, job, run):
            save_handle(job, slurm_job_id=job.id)
            return SlurmJobHandle(job.id, job.id)

        def cancel(self, handle):
            cancelled.append(handle.slurm_job_id)

    monkeypatch.setattr("caddforge.core.task_graph.build_backend", lambda *a, **k: Backend())
    submit_task_graph(root, tasks, final)
    for task in [*tasks, final]:
        task.job.metadata.pop("slurm_job_id", None)
        task.job.save_metadata(Path(task.job.run_directory) / "metadata.json")
    cancel_task_graph(root, final.config)
    assert cancelled == ["parent", "pilot", "replica-0", "replica-1", "replica-2"]
    assert root.status == JobStatus.CANCELLED


def test_dead_coordinator_status_does_not_remain_running(tmp_path):
    from caddforge.core.execution_state import begin_attempt, set_phase
    from caddforge.core.status_refresh import refresh_job_status

    root, tasks, final = graph(tmp_path)
    root.metadata["job_kind"] = "execution_graph"
    begin_attempt(root)
    save_handle(root, local_pid=999999999)
    root.status = JobStatus.RUNNING
    set_phase(root, "running")
    root.save_metadata(Path(root.run_directory) / "metadata.json")
    refresh_job_status(root, registry_path=final.config.registry_path)
    assert root.status == JobStatus.FAILED


def test_known_submission_failure_blocks_dependants_and_preserves_finalizer(tmp_path, monkeypatch):
    from caddforge.core.execution_state import set_phase

    root, tasks, final = graph(tmp_path, backend="slurm")
    submitted = []

    class Backend(SlurmBackend):
        def submit(self, job, run):
            submitted.append(job.id)
            if job.id == "pilot":
                set_phase(job, "rejected")
                raise RuntimeError("submission rejected")
            save_handle(job, slurm_job_id=job.id)
            return SlurmJobHandle(job.id, job.id)

    monkeypatch.setattr("caddforge.core.task_graph.build_backend", lambda *a, **k: Backend())
    submit_task_graph(root, tasks, final)
    assert submitted == ["pilot", "parent"]
    assert all(read_task_result(t.job).status == JobStatus.FAILED for t in tasks)
    assert all(read_task_result(t.job).extra["blocked_by"] == "pilot" for t in tasks[1:])


def test_cancelled_attempt_cannot_be_overwritten_by_late_worker(tmp_path):
    from caddforge.core.execution_state import begin_attempt, set_phase, ExecutionCancelledError
    from caddforge.core.lifecycle import persist_result

    root, tasks, final = graph(tmp_path)
    begin_attempt(root)
    set_phase(root, "cancelled", status="CANCELLED")
    with pytest.raises(ExecutionCancelledError):
        persist_result(
            root,
            Result(root.id, root.tool_name, JobStatus.COMPLETED),
            registry_path=final.config.registry_path,
        )
    assert read_task_result(root) is None


def test_explicit_reconciliation_allows_retry_of_confirmed_absent_submission(tmp_path):
    from caddforge.core.execution_state import (
        begin_attempt,
        set_phase,
        reconcile_submission,
        read_state,
    )

    root, tasks, final = graph(tmp_path)
    begin_attempt(root)
    previous = root.metadata["attempt_id"]
    set_phase(root, "uncertain")
    reconcile_submission(root, confirmed_absent=True)
    submit_task_graph(root, tasks, final)
    assert read_task_result(root).status == JobStatus.COMPLETED
    assert root.metadata["attempt_id"] != previous


@dataclass
class SlowRun:
    def __call__(self, job):
        import time

        (Path(job.run_directory) / "started").write_text("running")
        time.sleep(30)
        return Result(job.id, job.tool_name, JobStatus.COMPLETED)


def test_detached_graph_cancellation_stops_its_process_group(tmp_path, monkeypatch):
    import os
    import signal
    import time
    from caddforge.core.execution_state import local_process_alive
    from caddforge.core.task_graph import cancel_task_graph
    from caddforge.core.status_refresh import refresh_job_status

    monkeypatch.setenv(
        "PYTHONPATH", str(Path(__file__).parent) + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    root, tasks, final = graph(tmp_path)
    tasks[0].run = SlowRun()
    submit_task_graph(root, tasks, final, local_async=True)
    pid = root.metadata["local_pid"]
    try:
        deadline = time.monotonic() + 10
        while not (tmp_path / "pilot/started").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert (tmp_path / "pilot/started").exists()
        cancel_task_graph(root, final.config)
        deadline = time.monotonic() + 5
        while local_process_alive(root) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert local_process_alive(root) is False
        refresh_job_status(root, registry_path=final.config.registry_path)
        assert root.status == JobStatus.CANCELLED
    finally:
        if local_process_alive(root):
            os.killpg(pid, signal.SIGKILL)
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass


def test_nested_local_graph_cancellation_stops_coordinator_before_inline_child(tmp_path, monkeypatch):
    from caddforge.core.job_registry import record_job, get_job
    from caddforge.core.task_graph import cancel_task_graph

    registry = tmp_path / 'registry.sqlite'
    root = Job('outer', 'run', backend='local', status=JobStatus.RUNNING, run_directory=tmp_path / 'outer')
    graph = Job('z-graph', 'dummy', backend='local', status=JobStatus.RUNNING, run_directory=root.run_directory / 'graph', metadata={'parent_job_id': root.id})
    inline = Job('a-inline', 'dummy', backend='local', status=JobStatus.RUNNING, run_directory=graph.run_directory / 'task', metadata={'parent_job_id': graph.id, 'local_coordinator_job_id': graph.id})
    root.metadata.update(child_job_ids=[graph.id], child_run_directories={graph.id: str(graph.run_directory)})
    graph.metadata.update(child_job_ids=[inline.id], child_run_directories={inline.id: str(inline.run_directory)})
    for job in (root, graph, inline):
        job.save_metadata(job.run_directory / 'metadata.json')
        record_job(job, registry)
    cancelled = []
    class Backend:
        def restore_handle(self, job):
            return None if job.id == inline.id else job.id
        def cancel_job(self, job):
            cancelled.append(job.id)
    monkeypatch.setattr('caddforge.core.task_graph.build_backend', lambda *a, **k: Backend())
    cancel_task_graph(root, BaseConfig(registry_path=registry))
    assert cancelled == [root.id, graph.id]
    assert get_job(inline.id, registry_path=registry).status == JobStatus.CANCELLED


def test_workflow_can_opt_into_durable_deferred_slurm_submission(tmp_path, monkeypatch):
    from caddforge.core.execution import submit_workflow

    class GraphWorkflow:
        defer_slurm_submission = True
        def prepare_job(self):
            return Job("deferred", "dummy")

    def defer(workflow, config, job, **kwargs):
        assert workflow.defer_slurm_submission
        assert config.backend == job.backend == "slurm"
        assert (job.run_directory / "metadata.json").is_file()
        job.metadata["deferred"] = True
        return job

    monkeypatch.setattr("caddforge.core.submission_operation.defer_workflow_submission", defer)
    config = BaseConfig(backend="slurm", registry_path=tmp_path / "registry.sqlite")
    job = submit_workflow(GraphWorkflow(), config, backend_name="slurm",
                          runs_root=tmp_path / "runs", defer_submission=True)
    assert job.metadata["deferred"]


def test_completed_graph_does_not_start_new_children(tmp_path):
    cfg = BaseConfig(registry_path=tmp_path / "registry.sqlite", backend="local")
    root = Job(id="parent", tool_name="dummy", backend="local", run_directory=tmp_path / "parent")
    original = Job(id="original", tool_name="dummy", run_directory=Path(root.run_directory) / "original")
    added = Job(id="missing", tool_name="dummy", run_directory=Path(root.run_directory) / "missing")
    run = DummyRun(False)
    first = Task(original, cfg, run)
    submit_task_graph(root, [first], Task(root, cfg, DummyReduce([original]), (original,)))
    old_child = read_task_result(original).extra["execution_attempt"]
    old_parent = read_task_result(root).extra["execution_attempt"]
    finalizer = Task(root, cfg, DummyReduce([original, added]), (original, added))
    submit_task_graph(root, [first, Task(added, cfg, run)], finalizer)
    assert read_task_result(root).extra["execution_attempt"] == old_parent
    assert read_task_result(original).extra["execution_attempt"] == old_child
    assert read_task_result(added) is None
    assert not Path(added.run_directory).exists()


@pytest.mark.parametrize("outcome", [JobStatus.CANCELLED, JobStatus.COMPLETED, JobStatus.FAILED])
def test_graph_cancel_during_terminal_publication(tmp_path, monkeypatch, outcome):
    """A worker has written terminal metadata but has not yet updated SQLite."""
    from caddforge.core import lifecycle
    from caddforge.core.execution_state import begin_attempt
    from caddforge.core.job_registry import get_job, record_job
    from caddforge.core.task_graph import cancel_task_graph

    parent, _, final = graph(tmp_path)
    registry = final.config.registry_path
    parent.run_directory.mkdir()
    begin_attempt(parent)
    parent.status = JobStatus.RUNNING
    record_job(parent, registry_path=registry)
    stale = get_job(parent.id, registry_path=registry)
    observed = []

    def pause_before_registry(job, *, registry_path):
        assert get_job(job.id, registry_path=registry).status == JobStatus.RUNNING
        cancel_task_graph(stale, final.config)
        observed.append(get_job(job.id, registry_path=registry).status)
        record_job(job, registry_path=registry_path)

    monkeypatch.setattr(lifecycle, "record_job", pause_before_registry)
    persist_result(parent, Result(parent.id, parent.tool_name, outcome), registry_path=registry)
    assert observed == [outcome]
    assert stale.status == outcome
    assert read_task_result(parent).status == outcome


@pytest.mark.parametrize("outcome", [JobStatus.COMPLETED, JobStatus.FAILED, None])
def test_graph_cancel_rechecks_attempt_after_backend(tmp_path, monkeypatch, outcome):
    """A worker finishes or another attempt takes over during backend cancellation."""
    from caddforge.core import lifecycle, task_graph
    from caddforge.core.execution_state import begin_attempt, read_state, ExecutionUncertainError
    from caddforge.core.job_registry import get_job, record_job

    parent, _, final = graph(tmp_path)
    registry = final.config.registry_path
    parent.run_directory.mkdir()
    begin_attempt(parent)
    parent.status = JobStatus.RUNNING
    metadata = parent.run_directory / "metadata.json"
    parent.save_metadata(metadata)
    record_job(parent, registry_path=registry)
    stale = get_job(parent.id, registry_path=registry)

    def pause(*args, **kwargs):
        raise InterruptedError

    class Backend:
        def restore_handle(self, job):
            return job.id

        def cancel_job(self, job):
            if outcome is None:
                parent.metadata.pop("attempt_id")
                begin_attempt(parent)
                parent.save_metadata(metadata)
                return
            with pytest.raises(InterruptedError):
                persist_result(parent, Result(parent.id, parent.tool_name, outcome),
                               registry_path=registry)

    monkeypatch.setattr(task_graph, "build_backend", lambda *args: Backend())
    monkeypatch.setattr(lifecycle, "record_job", pause)
    if outcome is None:
        with pytest.raises(ExecutionUncertainError, match="superseded"):
            task_graph.cancel_task_graph(stale, final.config)
        assert read_state(parent)["phase"] == "prepared"
    else:
        task_graph.cancel_task_graph(stale, final.config)
        assert stale.status == get_job(parent.id, registry_path=registry).status == outcome
        assert read_state(parent)["phase"] == "publishing"
    assert Job.from_metadata_dict(json.loads(metadata.read_text())).status == parent.status


@pytest.mark.parametrize("override", [None, 3])
def test_bulk_profile_keeps_registry_and_effective_nodes(tmp_path, monkeypatch, override):
    from caddforge.core.execution import BackendOptions
    from dataclasses import replace

    root, tasks, final = graph(tmp_path, backend="slurm")
    tasks = [replace(t, dependencies=()) for t in tasks]
    profiles = []

    class Backend(SlurmBackend):
        def submit_bulk(self, entries, **kwargs):
            handles = {}
            for i, (job, runner) in enumerate(entries):
                assert runner.slurm_nodes == (override or 2)
                save_handle(job, slurm_job_id=str(i+1))
                handles[job.id] = SlurmJobHandle(job.id, str(i+1))
            return handles

        def submit(self, job, run):
            assert job.id == root.id
            assert run.slurm_nodes == override
            save_handle(job, slurm_job_id="5")
            return SlurmJobHandle(job.id, "5")

    def build(name, config, **kwargs):
        profiles.append((config.registry_path, config.slurm_nodes))
        return Backend()

    monkeypatch.setattr("caddforge.core.task_graph.build_backend", build)
    bulk = BaseConfig(slurm_nodes=2, backend="slurm")
    submit_task_graph(root, tasks, final, backend_options=BackendOptions(slurm_nodes=override),
                      bulk_config=bulk, bulk_options={})
    assert all(registry == final.config.registry_path for registry, _ in profiles)
    assert profiles[-2:] == [(final.config.registry_path, 2), (final.config.registry_path, final.config.slurm_nodes)]
