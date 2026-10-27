"""Repair only explicit provenance declarations in synthetic registered jobs."""

import json

import pytest

from caddforge.core import Job, JobStatus
from caddforge.core.filesystem import file_sha256
from caddforge.core.job_provenance import merge_source_job_ids, restore_recorded_source_job_ids
from caddforge.core.job_registry import get_job, query_jobs, record_job
from caddforge.core.maintenance import MaintenanceController


def fixture(tmp_path, *, status=JobStatus.COMPLETED, source_ids=None):
    registry = tmp_path / "registry.sqlite"
    job = Job(
        "analysis",
        "analysis",
        backend="local",
        status=status,
        run_directory=tmp_path / "analysis",
        metadata={"source_job_ids": source_ids or []},
    )
    job.save_metadata(job.run_directory / "metadata.json")
    (job.run_directory / "config.json").write_text(
        json.dumps({"source_job_ids": ["simulation"], "sources": [{"source_job_id": "replica"}]})
    )
    (job.run_directory / "result.json").write_text("immutable scientific result")
    record_job(job, registry)
    return job, registry


def test_maintenance_restores_links_without_changing_scientific_records(tmp_path):
    job, registry = fixture(tmp_path)
    before = {
        name: file_sha256(job.run_directory / name) for name in ["config.json", "result.json"]
    }
    MaintenanceController(registry).tick(work_limit=0)
    current = get_job(job.id, registry_path=registry)
    assert current.metadata["source_job_ids"] == ["simulation", "replica"]
    assert not current.metadata.get("parent_job_id")
    assert query_jobs(registry_path=registry, source_job_id="simulation")[1] == 1
    assert json.loads((job.run_directory / "metadata.json").read_text())["metadata"][
        "source_job_ids"
    ] == ["simulation", "replica"]
    assert before == {name: file_sha256(job.run_directory / name) for name in before}
    assert not restore_recorded_source_job_ids(current, registry_path=registry)


@pytest.mark.parametrize("status", [JobStatus.RUNNING, JobStatus.PENDING])
def test_active_job_provenance_is_not_rewritten(tmp_path, status):
    job, registry = fixture(tmp_path, status=status)
    assert not restore_recorded_source_job_ids(job, registry_path=registry)
    assert get_job(job.id, registry_path=registry).metadata["source_job_ids"] == []


def test_existing_links_and_uncertain_attempts_are_preserved(tmp_path):
    job, registry = fixture(tmp_path, source_ids=["original"])
    assert not restore_recorded_source_job_ids(job, registry_path=registry)
    job.metadata["source_job_ids"] = []
    from caddforge.core.execution_state import begin_attempt, set_phase

    begin_attempt(job)
    set_phase(job, "uncertain")
    job.save_metadata(job.run_directory / "metadata.json")
    record_job(job, registry)
    assert not restore_recorded_source_job_ids(job, registry_path=registry)


def test_missing_or_untrusted_config_does_not_guess_source_paths(tmp_path):
    job, registry = fixture(tmp_path)
    (job.run_directory / "config.json").write_text(
        json.dumps({"source_result_path": "/some/simulation/results.json"})
    )
    assert not restore_recorded_source_job_ids(job, registry_path=registry)
    external = tmp_path / "external.json"
    external.write_text('{"source_job_ids":["external"]}')
    (job.run_directory / "config.json").unlink()
    (job.run_directory / "config.json").symlink_to(external)
    with pytest.raises(ValueError, match="Invalid provenance record"):
        restore_recorded_source_job_ids(job, registry_path=registry)


def test_source_alias_query_has_exact_counts_without_duplicate_rows(tmp_path):
    registry = tmp_path / "registry.sqlite"
    for identifier, sources in [
        ("both", ["parent", "calculate"]),
        ("parent-only", ["parent"]),
        ("child-only", ["calculate"]),
        ("other", ["unrelated"]),
    ]:
        record_job(Job(identifier, "analysis", metadata={"source_job_ids": sources}), registry)
    page, total = query_jobs(
        registry_path=registry, source_job_ids=["parent", "calculate"], limit=2, offset=1
    )
    assert total == 3 and len(page) == 2 and len({job.id for job in page}) == 2
    assert query_jobs(registry_path=registry, source_job_ids=[])[1] == 0
    assert query_jobs(registry_path=registry, source_job_ids=["parent' OR 1=1 --"])[1] == 0


def test_sources_merge_validates_both_native_and_draft_provenance():
    assert merge_source_job_ids(["native"], ["draft", "native"]) == ["native", "draft"]
    with pytest.raises(ValueError):
        merge_source_job_ids(["native"], [{"not": "an ID"}])
