from __future__ import annotations

import json
from pathlib import Path

from caddforge.tools.backend_check import BackendCheckConfig, BackendCheckWorkflow
from caddforge.core.job import JobStatus
from caddforge.core.job_registry import get_job


def test_backend_check_workflow_runs_commands(tmp_path: Path) -> None:
    """Validate backend check execution and registry updates."""
    cfg = BackendCheckConfig(
        backend="local",
        commands=["echo hello"],
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = BackendCheckWorkflow(cfg)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    results_json = json.loads((cfg.run_directory / "results" / "results.json").read_text())
    assert results_json["metrics"]["commands_total"] == 1
    assert results_json["extra"]["commands"][0]["stdout"].strip() == "hello"

    recorded = get_job(job.id, registry_path=cfg.registry_path)
    assert recorded is not None
    assert recorded.status == JobStatus.COMPLETED


def test_backend_check_default_commands_present() -> None:
    """Ensure default backend check commands are present."""
    cfg = BackendCheckConfig()
    assert "hostname" in cfg.resolved_commands()
