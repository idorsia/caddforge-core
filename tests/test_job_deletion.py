"""Deletion must preserve active work, unrelated data and recoverable failure evidence."""

from pathlib import Path

import pytest

from caddforge.core.execution_state import submission_lock
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_deletion import delete_workflow_job, plan_job_deletion
from caddforge.core.job_registry import get_job, initialize_registry, record_job


@pytest.fixture
def workspace(tmp_path):
    runs = tmp_path / "runs"
    registry = runs / "registry.sqlite"
    initialize_registry(registry)

    def job(
        identifier="job", *, status=JobStatus.COMPLETED, parent=None, directory=None, **metadata
    ):
        root = directory or runs / identifier
        root.mkdir(parents=True, exist_ok=True)
        if parent:
            metadata["parent_job_id"] = parent
        item = Job(
            id=identifier,
            tool_name="example",
            backend="local",
            status=status,
            run_directory=root,
            metadata=metadata,
        )
        item.save_metadata(root / "metadata.json")
        (root / "stdout.log").write_text("Retained output\n")
        record_job(item, registry_path=registry)
        return item

    return runs, registry, job


def test_default_deletion_keeps_files_and_refresh_cannot_resurrect_job(workspace):
    runs, registry, make_job = workspace
    job = make_job()
    result = delete_workflow_job(job.id, registry_path=registry, runs_root=runs)
    assert result["deleted"] and not result["files_deleted"]
    assert get_job(job.id, registry_path=registry) is None
    assert (job.run_directory / "stdout.log").read_text() == "Retained output\n"
    record_job(job, registry_path=registry)
    assert get_job(job.id, registry_path=registry) is None


def test_optional_file_removal_cascades_nested_and_legacy_descendants(workspace):
    runs, registry, make_job = workspace
    parent = make_job("parent", child_job_ids=["legacy"])
    child = make_job("child", parent="parent", directory=parent.run_directory / "tasks/child")
    grandchild = make_job("grandchild", parent="child")
    legacy = make_job("legacy")
    unrelated = make_job("unrelated")
    plan = plan_job_deletion(parent.id, registry_path=registry, runs_root=runs)
    assert plan.to_dict()["child_count"] == 3
    assert child.run_directory not in plan.directories
    result = delete_workflow_job(
        parent.id, registry_path=registry, runs_root=runs, delete_files=True
    )
    assert result["files_deleted"] and not result["cleanup_paths"]
    for job in (parent, child, grandchild, legacy):
        assert get_job(job.id, registry_path=registry) is None
        assert not job.run_directory.exists()
    assert get_job(unrelated.id, registry_path=registry) is not None
    assert unrelated.run_directory.exists()


@pytest.mark.parametrize("status", [JobStatus.PENDING, JobStatus.RUNNING])
def test_terminal_campaign_with_active_legacy_child_cannot_be_deleted(workspace, status):
    runs, registry, make_job = workspace
    parent = make_job("parent", child_job_ids=["child"])
    child = make_job("child", status=status)
    with pytest.raises(ValueError, match="cancel"):
        delete_workflow_job(parent.id, registry_path=registry, runs_root=runs, delete_files=True)
    assert get_job(parent.id, registry_path=registry) and child.run_directory.exists()


def test_children_are_deleted_through_parent_and_local_active_evidence_blocks(workspace):
    runs, registry, make_job = workspace
    parent = make_job("parent")
    child = make_job("child", parent=parent.id)
    with pytest.raises(ValueError, match="parent workflow"):
        plan_job_deletion(child.id, registry_path=registry, runs_root=runs)
    child.status = JobStatus.RUNNING
    child.save_metadata(child.run_directory / "metadata.json")
    with pytest.raises(ValueError, match="active execution evidence"):
        delete_workflow_job(parent.id, registry_path=registry, runs_root=runs)


@pytest.mark.parametrize(
    "kind", ["outside", "symlink", "unrelated_child", "missing_metadata", "registry"]
)
def test_unsafe_file_deletion_can_still_keep_files(workspace, tmp_path, kind):
    runs, registry, make_job = workspace
    job = make_job(directory=tmp_path / "outside" if kind == "outside" else None)
    if kind == "symlink":
        alias = runs / "alias"
        alias.symlink_to(job.run_directory, target_is_directory=True)
        job.run_directory = alias
        record_job(job, registry_path=registry)
    elif kind == "unrelated_child":
        make_job("other", directory=job.run_directory / "other")
    elif kind == "missing_metadata":
        (job.run_directory / "metadata.json").unlink()
    elif kind == "registry":
        # A custom run directory containing the registry is never recursively removed.
        job.run_directory = runs
        job.save_metadata(runs / "metadata.json")
        record_job(job, registry_path=registry)
    plan = plan_job_deletion(job.id, registry_path=registry, runs_root=runs)
    assert plan.file_deletion_error
    with pytest.raises(ValueError):
        delete_workflow_job(job.id, registry_path=registry, runs_root=runs, delete_files=True)
    assert get_job(job.id, registry_path=registry) is not None
    delete_workflow_job(job.id, registry_path=registry, runs_root=runs)
    assert job.run_directory.exists() and registry.exists()


@pytest.mark.parametrize("change", ["metadata", "new_child"])
def test_concurrent_record_change_restores_quarantined_files(workspace, monkeypatch, change):
    from caddforge.core.job_registry import delete_job_tree_records

    runs, registry, make_job = workspace
    job = make_job()

    def changed(job_id, expected, **kwargs):
        if change == "metadata":
            job.metadata["new_attempt"] = True
            record_job(job, registry_path=registry)
        else:
            make_job("new-child", parent=job.id)
        return delete_job_tree_records(job_id, expected, **kwargs)

    monkeypatch.setattr("caddforge.core.job_deletion.delete_job_tree_records", changed)
    with pytest.raises(ValueError, match="changed during deletion"):
        delete_workflow_job(job.id, registry_path=registry, runs_root=runs, delete_files=True)
    assert (job.run_directory / "stdout.log").exists()
    assert get_job(job.id, registry_path=registry) is not None
    assert not list(runs.glob(".caddforge-deleting-*"))


def test_unregistered_declared_child_blocks_deletion(workspace):
    runs, registry, make_job = workspace
    parent = make_job("parent", child_job_ids=["unknown-child"])
    with pytest.raises(ValueError, match="Cannot verify declared task"):
        delete_workflow_job(parent.id, registry_path=registry, runs_root=runs)
    assert get_job(parent.id, registry_path=registry) is not None


def test_rename_failure_restores_previously_staged_directories(workspace, monkeypatch):
    runs, registry, make_job = workspace
    parent = make_job("a-parent")
    child = make_job("z-child", parent=parent.id)
    rename = Path.rename

    def unavailable(path, target):
        if path == child.run_directory:
            raise OSError("Temporary filesystem failure")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", unavailable)
    with pytest.raises(OSError, match="filesystem failure"):
        delete_workflow_job(parent.id, registry_path=registry, runs_root=runs, delete_files=True)
    assert get_job(parent.id, registry_path=registry) is not None
    assert parent.run_directory.exists() and child.run_directory.exists()


def test_cleanup_failure_reports_recoverable_path_without_resurrecting_job(workspace, monkeypatch):
    runs, registry, make_job = workspace
    job = make_job()

    def unavailable(path):
        raise OSError("Shared storage unavailable")

    monkeypatch.setattr("caddforge.core.job_deletion.shutil.rmtree", unavailable)
    result = delete_workflow_job(job.id, registry_path=registry, runs_root=runs, delete_files=True)
    assert result["deleted"] and not result["files_deleted"]
    assert get_job(job.id, registry_path=registry) is None
    assert len(result["cleanup_paths"]) == 1
    assert (Path(result["cleanup_paths"][0]) / "stdout.log").exists()


def test_resume_lock_and_cancelled_live_worker_block_deletion(workspace, monkeypatch):
    runs, registry, make_job = workspace
    job = make_job()
    with submission_lock(job.run_directory), pytest.raises(RuntimeError, match="Submission"):
        delete_workflow_job(job.id, registry_path=registry, runs_root=runs)
    job.status = JobStatus.CANCELLED
    job.save_metadata(job.run_directory / "metadata.json")
    record_job(job, registry_path=registry)

    class Backend:
        def restore_handle(self, job):
            return object()

        def observe_status(self, job):
            return JobStatus.RUNNING

    monkeypatch.setattr("caddforge.core.job_deletion.build_backend", lambda *args: Backend())
    with pytest.raises(ValueError, match="verified stopped"):
        delete_workflow_job(job.id, registry_path=registry, runs_root=runs)


def test_job_identity_mismatch_never_deletes_the_directory(workspace):
    runs, registry, make_job = workspace
    job = make_job()
    (job.run_directory / "metadata.json").write_text('{"job_id":"other"}')
    with pytest.raises(ValueError, match="identity"):
        delete_workflow_job(job.id, registry_path=registry, runs_root=runs, delete_files=True)
    assert job.run_directory.exists()


def test_source_deletion_does_not_own_or_remove_independent_analyses(workspace):
    runs, registry, make_job = workspace
    source = make_job("source")
    analysis = make_job("analysis", source_job_ids=[source.id])
    plan = plan_job_deletion(source.id, registry_path=registry, runs_root=runs)
    assert plan.to_dict()["child_count"] == 0
    delete_workflow_job(source.id, registry_path=registry, runs_root=runs, delete_files=True)
    assert get_job(analysis.id, registry_path=registry) is not None
    assert analysis.run_directory.is_dir()
