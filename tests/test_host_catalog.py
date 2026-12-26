"""Exercise real entry point metadata, including providers unknown to the consumer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from host_v1.client import discover
from typer.testing import CliRunner

from caddforge.cli.main import app
from caddforge.host import catalog

PLUGIN = """
from caddforge.config import BaseConfig
from caddforge.core import Workflow, InputPort
from caddforge.host import Capabilities, HostSpec, InputSemantics
from pydantic import Field

class Config(BaseConfig):
    source: str
    flag: bool = False
    limit: int = Field(default_factory=lambda: 0)
    note: str | None = None

class Example:
    section = 'sample'
    name = 'novel'
    config_cls = Config
    workflow_cls = Workflow
    input_ports = (InputPort('source','file','source',
        semantics=InputSemantics('table',('csv',))),)
    host_spec = HostSpec(editable=('flag','limit','note'),setup=Capabilities(optional=('chart',)),
        execution=Capabilities(required=('review',)),results=Capabilities())

from caddforge.host import Requirement, Requirements
conditional = Requirement(kind="package", name="tool", required=False,
                          required_without_input="source", remedy="Supply source")

class InvalidPlanning(Example):
    name = "planning"
    host_spec = HostSpec(requirements=Requirements(planning=(conditional,)))

class InvalidPort(Example):
    name = "port"
    input_ports = ()
    host_spec = HostSpec(requirements=Requirements(local=(conditional,)))

class Old(Example):
    name = 'old'
    host_spec = None

class Future(Example):
    name = 'future'
    host_spec = HostSpec(contract=2)

class BadConfig(Config):
    bad: str = Field(default_factory=lambda: 1/0)

class Bad(Example):
    name = 'bad'
    config_cls = BadConfig

class Unsafe(Example):
    name = 'unsafe'
    host_spec = HostSpec(editable=('slurm_setup_commands',),setup=Capabilities(),execution=Capabilities())
"""


def install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: list[str]) -> None:
    """Install a synthetic distribution in an isolated import directory."""
    monkeypatch.delenv("CADD_FORGE_DEV_PLUGINS", raising=False)
    (tmp_path / "unknown_provider.py").write_text(PLUGIN)
    info = tmp_path / "unknown_provider-7.2.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: unknown-provider\nVersion: 7.2\n")
    (info / "entry_points.txt").write_text(
        "[caddforge.tools]\n"
        + "".join(f"entry{i} = unknown_provider:{name}\n" for i, name in enumerate(names))
    )
    monkeypatch.syspath_prepend(str(tmp_path))


def test_unseen_provider_and_legacy_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install(tmp_path, monkeypatch, ["Example", "Old", "Future", "NotHere", "Bad", "Unsafe"])
    initial = catalog()
    assert not discover(json.dumps(initial))
    result = catalog(available=frozenset({"review"}))
    (tool,) = discover(json.dumps(result))
    assert tool["id"] == "sample/novel"
    assert tool["provider"] == {
        "entry_point": "entry0",
        "distribution": "unknown-provider",
        "version": "7.2",
    }
    assert tool["ownership"]["source"] == "input"
    assert tool["ownership"]["flag"] == "client"
    assert tool["ownership"]["backend"] == "host"
    assert tool["defaults"]["limit"] == 0
    assert tool["defaults"]["flag"] is False
    assert tool["defaults"]["note"] is None
    assert "source" not in tool["defaults"]
    assert "source" in tool["schema"]["required"]
    assert tool["inputs"][0]["semantics"]["role"] == "table"
    previous = next(t for t in initial["tools"] if t["id"] == tool["id"])
    assert previous["blockers"]["execution"] == ["missing:review"]
    for key in ("contract_fingerprint", "descriptor_fingerprint"):
        assert previous[key] == tool[key]
    assert {d["code"] for d in result["diagnostics"]} >= {"provider_failed", "description_failed"}
    issues = {t["id"]: t["issues"] for t in result["tools"]}
    assert issues["sample/old"] == ["missing_contract"]
    assert issues["sample/future"] == ["unsupported_contract"]
    assert issues["sample/unsafe"] == ["invalid_ownership"]
    response = CliRunner().invoke(app, ["list-tools"])
    assert response.exit_code == 0 and "novel" in response.stdout and "old" in response.stdout


def test_collisions_are_quarantined(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install(tmp_path, monkeypatch, ["Example", "Example", "Old"])
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "invalid!,unknown_provider:Example")
    result = catalog()
    assert len([d for d in result["diagnostics"] if d["code"] == "duplicate_id"]) == 3
    assert all(t["id"] != "sample/novel" for t in result["tools"])
    response = CliRunner().invoke(app, ["list-tools"])
    assert (
        response.exit_code == 0 and "  - novel" not in response.stdout and "old" in response.stdout
    )


def test_unusable_contracts_remain_discoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic import AliasChoices, AliasPath, Field, create_model

    from caddforge.core import InputPort, OutputPort
    from caddforge.host import InputSemantics, OutputSemantics

    install(tmp_path, monkeypatch, ["Example"])
    import unknown_provider as provider

    def blockers() -> dict[str, list[str]]:
        return next(
            t["blockers"]
            for t in catalog(available=frozenset({"review"}))["tools"]
            if t["id"] == "sample/novel"
        )

    for alias in ("flag", AliasPath("flag", 0), AliasChoices("flag", "other")):
        config = create_model(
            "Aliased",
            __base__=provider.Config,
            slurm_setup_commands=(list[str], Field(default_factory=list, validation_alias=alias)),
        )
        monkeypatch.setattr(provider.Example, "config_cls", config)
        assert "unsupported_validation_alias" in blockers()["execution"]
    monkeypatch.setattr(provider.Example, "config_cls", provider.Config)
    monkeypatch.setattr(
        provider.Example,
        "input_ports",
        (
            InputPort(
                "s",
                "file",
                "source",
                semantics=InputSemantics("table", ("csv",), binding="selector"),
            ),
        ),
    )
    assert "missing_selector" in blockers()["setup"]
    monkeypatch.setattr(
        provider.Example,
        "input_ports",
        (
            InputPort(
                "s",
                "file",
                "source",
                runtime_selector="source[].path",
                semantics=InputSemantics("table", ("csv",), binding="selector"),
            ),
        ),
    )
    assert "unsupported_selector" in blockers()["execution"]
    monkeypatch.setattr(
        provider.Example,
        "output_ports",
        (
            OutputPort(
                "xyz",
                "file",
                "xyz",
                semantics=OutputSemantics("movie", "xtc", "trajectory", topology_port="none"),
            ),
        ),
        raising=False,
    )
    assert "missing_topology" in blockers()["results"]


def test_broken_metadata_and_unbound_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic import create_model

    install(tmp_path, monkeypatch, ["Example"])
    import unknown_provider as provider

    info = tmp_path / "malformed-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: malformed\nVersion: 1\n")
    (info / "entry_points.txt").write_text("[caddforge.tools]\nbad\n")
    result = catalog(available=frozenset({"review"}))
    assert discover(json.dumps(result))[0]["id"] == "sample/novel"
    assert any(d["code"] == "invalid_metadata" for d in result["diagnostics"])
    response = CliRunner().invoke(app, ["list-tools"])
    assert response.exit_code == 0 and "novel" in response.stdout
    monkeypatch.setattr(
        provider.Example,
        "config_cls",
        create_model("Unbound", __base__=provider.Config, unknown=(str, ...)),
    )
    blocked = catalog(available=frozenset({"review"}))
    assert not discover(json.dumps(blocked))
    tool = next(t for t in blocked["tools"] if t["id"] == "sample/novel")
    assert "unbound_required:unknown" in tool["blockers"]["setup"]


def test_cannot_claim_unavailable_workbench(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from caddforge.host import Capabilities

    install(tmp_path, monkeypatch, ["Example"])
    import unknown_provider as provider

    monkeypatch.setattr(
        provider.Example,
        "host_spec",
        provider.Example.host_spec.model_copy(
            update={"setup": Capabilities(required=("workbench.v1",))}
        ),
    )
    view = catalog(available=frozenset({"workbench.v1", "review"}))
    tool = next(t for t in view["tools"] if t["id"] == "sample/novel")
    assert tool["workbench_provider"]["status"] == "workspace_required"
    assert "missing:workbench.v1" in tool["blockers"]["setup"]
    assert "setup_blocked" in tool["blockers"]["execution"]


def test_host_outputs_leave_pipeline_aliases_unchanged(tmp_path, monkeypatch):
    from caddforge.core import OutputPort
    from caddforge.host import OutputSemantics

    install(tmp_path, monkeypatch, ["Example"])
    import unknown_provider as provider

    public = OutputPort(
        "model", "file", "fitted", semantics=OutputSemantics("trained model", "binary", "artifact")
    )
    private = OutputPort("log", "file", "log")
    monkeypatch.setattr(provider.Example, "output_ports", (private,), raising=False)
    monkeypatch.setattr(provider.Example, "host_output_ports", (public,), raising=False)
    descriptor = next(t for t in catalog()["tools"] if t["id"] == "sample/novel")
    assert [port["result_path_key"] for port in descriptor["outputs"]] == ["fitted"]
    assert provider.Example.output_ports == (private,)
    for field in ("source", "flag"):
        hidden = OutputPort("log", "file", "log", config_field=field)
        monkeypatch.setattr(provider.Example, "output_ports", (hidden,))
        descriptor = next(t for t in catalog()["tools"] if t["id"] == "sample/novel")
        assert "invalid_ownership" in descriptor["blockers"]["execution"]
        assert [port["result_path_key"] for port in descriptor["outputs"]] == ["fitted"]


def test_conditional_declarations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install(tmp_path, monkeypatch, ["InvalidPlanning", "InvalidPort"])
    tools = {tool["id"]: tool for tool in catalog()["tools"]}
    for name in ("sample/planning", "sample/port"):
        assert "invalid_conditional_requirement" in tools[name]["issues"]
