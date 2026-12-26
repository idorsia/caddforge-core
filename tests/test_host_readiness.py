"""Target evidence is fresh and never inferred from successful tool import."""

import sys
from pathlib import Path

import pytest

from caddforge.host import Readiness, Requirement, Requirements, readiness


def test_target_and_capability_isolation() -> None:
    plan = Requirements(
        planning=(
            Requirement(kind="editor", name="network", remedy="Install editor"),
            Requirement(
                kind="presentation",
                name="plot",
                required=False,
                extra="plots",
                remedy="Install plots",
            ),
        ),
        local=(),
        allocated=(
            Requirement(
                kind="hardware", name="gpu", administrator=True, remedy="Choose an accelerator node"
            ),
        ),
    )
    assert readiness(plan, "planning").status == "blocked"
    assert (
        readiness(plan, "planning", capabilities=frozenset({"presentation:network"})).status
        == "blocked"
    )
    report = readiness(plan, "planning", capabilities=frozenset({"editor:network"}))
    assert report.status == "ready" and report.checks[1].status == "missing"
    assert Readiness.model_validate_json(report.model_dump_json()) == report
    assert readiness(plan, "local").status == "ready"
    assert readiness(plan, "allocated").reason == "worker_unavailable"
    assert readiness(plan, "allocated", on_allocated_worker=True).status == "unknown"
    assert (
        readiness(
            plan, "allocated", on_allocated_worker=True, capabilities=frozenset({"hardware:gpu"})
        ).status
        == "ready"
    )
    assert readiness(None, "local").status == "unknown"


def test_java_and_dependency_remedies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    plan = Requirements(
        local=(
            Requirement(
                kind="executable",
                name="java",
                versions=">=21",
                version_pattern=r"openjdk (\d+\.\d+)",
                managed_profile="java21",
                remedy="Install Java 21",
            ),
            Requirement(
                kind="package", name="pydantic", versions="<1", remedy="Use compatible package"
            ),
            Requirement(kind="package", name="missing-test-engine-xyz", remedy="Install engine"),
            Requirement(kind="python", name="python", versions=">=3.10", remedy="Upgrade Python"),
            Requirement(kind="system", name="unsupported", remedy="Choose another OS"),
        )
    )
    result = readiness(plan, "local")
    assert [r.status for r in result.checks] == [
        "missing",
        "incompatible",
        "missing",
        "ready",
        "incompatible",
    ]
    assert result.checks[0].requirement.managed_profile == "java21"
    java = tmp_path / "java"
    for version, expected in [
        ("17.0", "incompatible"),
        ("21.0", "ready"),
        ("unreported", "unknown"),
    ]:
        java.write_text(f'#!/bin/sh\necho "library 25.0 openjdk {version}" >&2\n')
        java.chmod(0o700)
        assert readiness(plan, "local").checks[0].status == expected


def test_timeout_is_local_to_one_check(monkeypatch: pytest.MonkeyPatch) -> None:
    python = Path(sys.executable)
    monkeypatch.setenv("PATH", str(python.parent))
    item = Requirement(
        kind="executable",
        name=python.name,
        arguments=("-c", "import time; time.sleep(20)"),
        timeout_seconds=0.1,
        remedy="Check worker availability",
    )
    result = readiness(Requirements(local=(item,), planning=()), "local")
    assert result.status == "unknown" and result.checks[0].status == "timeout"
    assert readiness(Requirements(local=()), "local").status == "ready"


@pytest.mark.parametrize("version", ["", "Version: invalid"])
def test_malformed_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    info = tmp_path / "badprobe-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Name: badprobe\n{version}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    plan = Requirements(local=(Requirement(kind="package", name="badprobe", remedy="Reinstall"),))
    assert readiness(plan, "local").status == "unknown"


def test_incomplete_version_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "bin")
    Path("bin").mkdir()
    engine = Path("bin/engine")
    check = Requirement(
        kind="executable",
        name="engine",
        versions=">=21",
        version_pattern=r"engine (\d+)",
        remedy="Check engine",
    )
    for prefix, status in [("", "ready"), ("engine 17 " + "x" * 66000, "unknown")]:
        engine.write_text(f"#!/bin/sh\necho '{prefix}engine 21'\n")
        engine.chmod(0o700)
        assert readiness(Requirements(local=(check,)), "local").status == status


def test_timeout_stops_descendants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    monkeypatch.setenv("PATH", str(Path(sys.executable).parent))
    started = tmp_path / "started"
    leaked = tmp_path / "leaked"
    script = f"""
import os,signal,time
if os.fork()==0:
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    open({str(started)!r},"w").close()
    time.sleep(1.2)
    open({str(leaked)!r},"w").close()
else:
    time.sleep(20)
"""
    check = Requirement(
        kind="executable",
        name=Path(sys.executable).name,
        arguments=("-c", script),
        timeout_seconds=0.8,
        remedy="Inspect probe",
    )
    assert readiness(Requirements(local=(check,)), "local").checks[0].status == "timeout"
    assert started.exists()
    time.sleep(0.7)
    assert not leaked.exists()


def test_conditional_worker_requirement() -> None:
    plan = Requirements(
        allocated=(
            Requirement(
                kind="package",
                name="absent-preparer-xyz",
                required=False,
                required_without_input="prepared",
                remedy="Supply prepared input",
            ),
        )
    )
    for bindings, status in (
        (None, "ready"),
        (frozenset(), "blocked"),
        (frozenset({"other"}), "blocked"),
        (frozenset({"prepared"}), "ready"),
    ):
        report = readiness(plan, "allocated", on_allocated_worker=True, bound_inputs=bindings)
        assert report.status == status
        assert report.checks[0].status == "missing"
