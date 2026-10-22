"""Tool-neutral contracts used by the scientific workbench."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from caddforge.config import BaseConfig
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_control import cancel_workflow_job
from caddforge.core.job_logs import LogCursor
from caddforge.core.job_registry import get_job, initialize_registry, query_jobs, summarize_jobs
from caddforge.gui import GuiEditorSpec, GuiToolSpec


def test_registry_pages_filter_in_sql_and_count_all_matches(tmp_path):
    registry = tmp_path / "jobs.sqlite"
    initialize_registry(registry)
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(registry) as conn:
        conn.executemany(
            "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    f"job-{i:05d}",
                    "tool",
                    "slurm" if i % 2 else "local",
                    "RUNNING" if i % 3 else "FAILED",
                    now,
                    None,
                    None,
                    None,
                    json.dumps({"section": "demo", "job_name": f"Calculation {i:05d}"}),
                )
                for i in range(10000)
            ],
        )
    jobs, total = query_jobs(
        registry_path=registry, tool="demo/tool", backend="slurm", limit=5, offset=10, sort="name"
    )
    assert total == 5000 and len(jobs) == 5 and jobs[0].id == "job-00021"
    assert query_jobs(registry_path=registry, search="%_' OR 1=1", limit=5) == ([], 0)
    with pytest.raises(ValueError):
        query_jobs(registry_path=registry, sort="SQL; DROP TABLE jobs")
    summary = summarize_jobs(registry_path=registry, today=now[:10], since=now)
    assert summary["totals"]["total_jobs"] == 10000
    assert summary["status"] == {"FAILED": 3334, "RUNNING": 6666}


def test_cancel_uses_verified_backend_and_preserves_result_absence(tmp_path, monkeypatch):
    calls = []

    class Backend:
        def cancel_job(self, job):
            calls.append(job.id)

    monkeypatch.setattr("caddforge.core.job_control.build_backend", lambda *args: Backend())
    config = BaseConfig(registry_path=tmp_path / "jobs.sqlite")
    initialize_registry(config.registry_path)
    job = Job(
        id="active",
        tool_name="tool",
        backend="slurm",
        status=JobStatus.RUNNING,
        run_directory=tmp_path / "job",
    )
    cancel_workflow_job(job, config)
    assert (
        calls == ["active"]
        and get_job(job.id, registry_path=config.registry_path).status == JobStatus.CANCELLED
    )
    assert not (job.run_directory / "results" / "results.json").exists()
    with pytest.raises(ValueError):
        cancel_workflow_job(job, config)


def test_log_reads_are_bounded_and_keep_partial_events(tmp_path):
    path = tmp_path / "stdout.log"
    path.write_text("first\nsecond\n")
    cursor = LogCursor()
    assert cursor.read(path, max_bytes=8) == ["first\n"]
    assert cursor.read(path, max_bytes=8) == ["second\n"]
    assert cursor.read(path, max_bytes=8) == []
    path.write_text("rotated\n")
    assert cursor.read(path, max_bytes=8) == ["rotated\n"]


def test_contract_rejects_ambiguous_tools_and_editors():
    with pytest.raises(ValueError):
        GuiToolSpec("wrong", "Title", "Description")
    editor = GuiEditorSpec("network", "Network", "network.js")
    with pytest.raises(ValueError):
        GuiToolSpec("demo/tool", "Title", "Description", editors=(editor, editor))


def test_parent_scoped_views_keep_task_rows_out_of_primary_jobs(tmp_path):
    from caddforge.core.job_registry import record_job

    registry = tmp_path / "jobs.sqlite"
    initialize_registry(registry)
    now = datetime.now(timezone.utc)
    record_job(
        Job(id="parent", tool_name="tool", backend="local", created_at=now), registry_path=registry
    )
    for index in range(2):
        record_job(
            Job(
                id=f"child-{index}",
                tool_name="tool",
                backend="local",
                created_at=now,
                metadata={"parent_job_id": "parent"},
            ),
            registry_path=registry,
        )
    parents, total = query_jobs(registry_path=registry, include_children=False)
    assert total == 1 and parents[0].id == "parent"
    children, total = query_jobs(registry_path=registry, parent_job_id="parent", limit=1)
    assert total == 2 and len(children) == 1
    summary = summarize_jobs(
        registry_path=registry,
        today=now.date().isoformat(),
        since=now.isoformat(),
        include_children=False,
    )
    assert summary["totals"]["total_jobs"] == 1


def test_interactive_refresh_never_runs_legacy_scientific_finalizer(tmp_path, monkeypatch):
    from caddforge.core.job_registry import record_job
    from caddforge.core.status_refresh import refresh_job_status

    registry = tmp_path / "jobs.sqlite"
    initialize_registry(registry)
    root = tmp_path / "parent"
    root.mkdir()
    child = Job(id="child", tool_name="tool", backend="local", status=JobStatus.COMPLETED)
    record_job(child, registry_path=registry)
    parent = Job(
        id="parent",
        tool_name="tool",
        backend="local",
        status=JobStatus.RUNNING,
        run_directory=root,
        metadata={"job_kind": "repeat_parent", "child_job_ids": ["child"]},
    )
    record_job(parent, registry_path=registry)
    calls = []
    monkeypatch.setattr(
        "caddforge.core.status_refresh._finalize_repeat_parent",
        lambda *args, **kwargs: calls.append(1),
    )
    refresh_job_status(parent, registry_path=registry, allow_legacy_finalizer=False)
    assert not calls and not (root / "results").exists()


def test_completed_submission_can_cancel_remaining_children(tmp_path, monkeypatch):
    from caddforge.core.job_registry import record_job

    registry = tmp_path / "jobs.sqlite"
    initialize_registry(registry)
    root = tmp_path / "parent"
    root.mkdir()
    child_dir = root / "child"
    child_dir.mkdir()
    parent = Job(
        id="parent",
        tool_name="tool",
        backend="slurm",
        status=JobStatus.COMPLETED,
        run_directory=root,
        metadata={"child_job_ids": ["child"], "completion_scope": "submission"},
    )
    child = Job(
        id="child",
        tool_name="tool",
        backend="slurm",
        status=JobStatus.RUNNING,
        run_directory=child_dir,
        metadata={"parent_job_id": "parent"},
    )
    for job in (parent, child):
        job.save_metadata(job.run_directory / "metadata.json")
        record_job(job, registry_path=registry)
    calls = []

    class Backend:
        def restore_handle(self, job):
            return object()

        def cancel_job(self, job):
            calls.append(job.id)

    monkeypatch.setattr("caddforge.core.task_graph.build_backend", lambda *args: Backend())
    cancel_workflow_job(parent, BaseConfig(registry_path=registry))
    assert calls == ["child"]
    assert get_job("parent", registry_path=registry).status == JobStatus.COMPLETED
    assert get_job("child", registry_path=registry).status == JobStatus.CANCELLED


def test_configured_run_root_is_used_during_preparation_and_scoped_to_call(tmp_path, monkeypatch):
    from caddforge.core.execution import default_run_directory, prepare_workflow_job

    monkeypatch.chdir(tmp_path)
    config = BaseConfig(registry_path=tmp_path / "registry.sqlite")

    class Workflow:
        def prepare_job(self):
            root = default_run_directory(Path("runs"), "actual-job-id")
            root.mkdir(parents=True)
            (root / "prepared.txt").write_text("retained")
            return Job(id="actual-job-id", tool_name="tool", backend="local", run_directory=root)

    owned = tmp_path / "owned"
    job = prepare_workflow_job(Workflow(), config, backend_name="local", runs_root=owned)
    assert job.run_directory.name == job.id
    assert job.run_directory.parent.parent == owned
    assert (job.run_directory / "prepared.txt").read_text() == "retained"
    assert not (tmp_path / "runs").exists()
    assert default_run_directory(Path("runs"), "outside").parent.parent == Path("runs")


def test_shared_sdf_reader_preserves_property_terminating_blank_lines(tmp_path):
    from caddforge.core.molecule_files import iter_sdf_records
    from caddforge.pipeline.filters import _extract_sdf_property

    record = "ligand\nprogram\n\n  0  0  0  0  0  0            999 V2000\nM  END\n> <score>\n-7.5\n\n$$$$\n"
    path = tmp_path / "poses.sdf"
    path.write_text(record + record)
    records = list(iter_sdf_records(path))
    assert records == [record, record]
    assert _extract_sdf_property(records[0], "score") == "-7.5"
