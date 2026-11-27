"""Installed command extensions must not interfere with core CLI commands."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from caddforge.cli import extensions


def application() -> typer.Typer:
    """Create a small representative CLI with commands and a subgroup."""
    app = typer.Typer()

    @app.command()
    def run() -> None:
        typer.echo("core run")

    @app.command()
    def status() -> None:
        typer.echo("core status")

    pipeline = typer.Typer()

    @pipeline.command()
    def inspect() -> None:
        typer.echo("pipeline")

    app.add_typer(pipeline, name="pipeline")
    return app


def entry(name: str, target: Any, value: str = "example:command") -> SimpleNamespace:
    """Supply an entry point without installing a fixture distribution."""
    return SimpleNamespace(name=name, value=value, load=lambda: target)


def test_docs_only_appears_when_an_entry_point_is_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    app = application()
    entries = []

    def installed(*, group: str) -> list:
        assert group == "caddforge.cli_commands"
        return entries

    monkeypatch.setattr(extensions.metadata, "entry_points", installed)
    extensions.register_cli_commands(app)
    runner = CliRunner()
    assert "docs" not in runner.invoke(app, ["--help"]).output
    assert runner.invoke(app, ["docs"]).exit_code == 2

    def docs(port: int = typer.Option(0, "--port")) -> None:
        """View installed documentation."""
        typer.echo(f"docs on {port}")

    entries.append(entry("docs", docs))
    extensions.register_cli_commands(app)
    assert "docs" in runner.invoke(app, ["--help"]).output
    result = runner.invoke(app, ["docs", "--port", "8123"])
    assert result.exit_code == 0
    assert "docs on 8123" in result.output
    assert "core run" in runner.invoke(app, ["run"]).output


@pytest.mark.parametrize("name", ["run", "pipeline"])
def test_extensions_cannot_replace_commands_or_groups(monkeypatch, caplog, name: str) -> None:
    app = application()
    point = entry(name, lambda: None)
    point.load = lambda: pytest.fail("Conflicting extensions must not be imported")
    monkeypatch.setattr(extensions.metadata, "entry_points", lambda **kwargs: [point])
    extensions.register_cli_commands(app)
    assert "conflicting CLI extension" in caplog.text
    assert CliRunner().invoke(app, ["run"]).output.strip() == "core run"
    assert CliRunner().invoke(app, ["pipeline", "inspect"]).exit_code == 0


def test_duplicate_extension_names_are_all_skipped(monkeypatch, caplog) -> None:
    app = application()
    points = [entry("docs", lambda: None, "one:docs"), entry("docs", lambda: None, "two:docs")]
    monkeypatch.setattr(extensions.metadata, "entry_points", lambda **kwargs: points)
    extensions.register_cli_commands(app)
    assert "conflicting CLI extension" in caplog.text
    assert CliRunner().invoke(app, ["docs"]).exit_code == 2


@pytest.mark.parametrize("fault", ["import", "not_callable", "signature"])
def test_broken_extensions_do_not_break_core_help(monkeypatch, caplog, fault: str) -> None:
    app = application()

    def unsupported(value: str) -> None:
        pass

    # Signature support expands in Typer; malformed inspect metadata is invalid
    # independently of which argument annotations a release can convert.
    unsupported.__signature__ = "invalid"

    point = entry("docs", object() if fault == "not_callable" else unsupported)
    if fault == "import":
        def missing() -> None:
            raise ImportError("missing optional module")
        point.load = missing
    monkeypatch.setattr(extensions.metadata, "entry_points", lambda **kwargs: [point])
    extensions.register_cli_commands(app)
    assert "Could not load CLI extension" in caplog.text
    assert CliRunner().invoke(app, ["--help"]).exit_code == 0
    assert CliRunner().invoke(app, ["status"]).output.strip() == "core status"
    assert CliRunner().invoke(app, ["docs"]).exit_code == 2


def test_discovery_failure_does_not_break_core_commands(monkeypatch, caplog) -> None:
    def broken(**kwargs) -> None:
        raise RuntimeError("metadata failure")

    app = application()
    monkeypatch.setattr(extensions.metadata, "entry_points", broken)
    extensions.register_cli_commands(app)
    assert "Could not discover" in caplog.text
    assert CliRunner().invoke(app, ["run"]).exit_code == 0
