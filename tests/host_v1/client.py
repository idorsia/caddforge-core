"""Frozen v1 consumer. Only standard library imports are allowed."""

from __future__ import annotations

import json
from typing import Any


def interpret(payload: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep every result and offer only explicitly verified, unblocked records."""
    retained = []
    eligible = []
    for association in json.loads(payload):
        record = association["record"]
        retained.append(record)
        if (
            association.get("blockers") == []
            and record.get("identity") == "verified"
            and record.get("status") == "complete"
            and record.get("source_ids")
            and record.get("derived_id")
        ):
            eligible.append(record)
    return retained, eligible


def discover(payload: str) -> list[dict[str, Any]]:
    """Accept v1 descriptors with explicit support for setup and execution."""
    response = json.loads(payload)
    if response["protocol"][0] != 1:
        raise ValueError("Unsupported protocol major")
    return [
        tool
        for tool in response["tools"]
        if (tool.get("spec") or {}).get("visibility") == "public"
        and tool.get("blockers", {}).get("setup") == []
        and tool["blockers"].get("execution") == []
    ]
