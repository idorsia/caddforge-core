"""Optional CLI commands provided by installed distributions."""

from __future__ import annotations

from collections import Counter
from importlib import metadata
import logging

import typer
from typer.main import get_command

logger = logging.getLogger(__name__)
CLI_COMMAND_GROUP = "caddforge.cli_commands"


def register_cli_commands(app: typer.Typer) -> None:
    """Register callable entry points without replacing existing commands.

    Each entry point's name is its top-level CLI command name. Its target is a
    callable with a Typer-compatible signature, options, and help docstring.
    Broken or conflicting extensions are reported and skipped.

    Args:
        app: CLI application whose built-in commands have already been registered.
    """
    try:
        entries = list(metadata.entry_points(group=CLI_COMMAND_GROUP))
    except Exception:
        logger.warning("Could not discover optional CADDForge CLI commands", exc_info=True)
        return
    names = Counter(entry.name for entry in entries)
    reserved = {
        command.name or command.callback.__name__.replace("_", "-")
        for command in app.registered_commands
        if command.name or command.callback is not None
    }
    reserved.update(group.name for group in app.registered_groups if group.name)
    for entry in sorted(entries, key=lambda item: (item.name, item.value)):
        if entry.name in reserved or names[entry.name] > 1:
            logger.warning("Skipping conflicting CLI extension %r (%s)", entry.name, entry.value)
            continue
        try:
            callback = entry.load()
            if not callable(callback):
                raise TypeError("Entry-point target must be callable")
            # Validate before registering so an unsupported signature cannot
            # prevent Typer from constructing help for the rest of the CLI.
            probe = typer.Typer()
            probe.command(name=entry.name)(callback)
            get_command(probe)
        except Exception:
            logger.warning(
                "Could not load CLI extension %r (%s)", entry.name, entry.value, exc_info=True
            )
            continue
        app.command(name=entry.name)(callback)
        reserved.add(entry.name)
