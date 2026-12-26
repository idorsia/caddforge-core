"""Author checks using only the frozen v1 client and protocol responses."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

from ._client_v1 import Client, discover

__all__ = ["Client", "check_descriptor", "check_results", "check_review"]


def check_descriptor(client: Client, tool_id: str) -> dict[str, Any]:
    """Require a public, executable batch contract with inspectable results."""
    if not __debug__:
        raise RuntimeError("Run conformance checks without Python optimization")
    payload = client.call("catalog")
    matches = [t for t in discover(json.dumps(payload)) if t["id"] == tool_id]
    if len(matches) != 1:
        raise ValueError(f"{tool_id}: expected one eligible registration")
    tool = matches[0]
    spec = tool["spec"]
    if tool["issues"] or tool["blockers"]["results"] or spec["operation"] != "batch":
        raise ValueError(f"{tool_id}: incomplete batch contract")
    fields = tool["schema"]["properties"]
    owners = tool["ownership"]
    if fields.keys() != owners.keys() or set(spec["editable"]) != {
        name for name, owner in owners.items() if owner == "client"
    }:
        raise ValueError(f"{tool_id}: inconsistent model ownership")
    for port in tool["inputs"]:
        if owners.get(port["config_field"]) != "input" or not port["semantics"]:
            raise ValueError(f"{tool_id}: invalid input mapping")
    for port in tool["outputs"]:
        if not port["semantics"] or not port["result_path_key"]:
            raise ValueError(f"{tool_id}: invalid result mapping")
    return tool


def check_review(
    client: Client,
    tool: dict[str, Any],
    inputs: dict[str, list[str]],
    settings: dict[str, Any],
    *,
    normalized: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate producer-supplied examples and verify ordered reviewed bindings."""
    draft = {
        "tool": tool["id"],
        "descriptor": tool["descriptor_fingerprint"],
        "inputs": inputs,
        "settings": settings,
    }
    validation = client.call("validate", **draft)
    if not validation["valid"]:
        raise ValueError("Example rejected by producer")
    review = client.call("review", **draft)
    snapshot = review["snapshot"]
    if snapshot["descriptor"] != tool or inputs.keys() != snapshot["inputs"].keys():
        raise ValueError("Descriptor or selected inputs changed")
    for name, selected in inputs.items():
        observed = [
            item["asset"]["handle"] if "asset" in item else item["value"]
            for item in snapshot["inputs"][name]
        ]
        if observed != selected:
            raise ValueError(f"{name}: reviewed bindings changed")
    if validation["settings"] != snapshot["settings"] or validation["inputs"] != snapshot["inputs"]:
        raise ValueError("Validation and review differ")
    if settings.keys() - snapshot["settings"].keys():
        raise ValueError("Missing reviewed settings")
    expected = settings if normalized is None else normalized
    if expected.keys() != settings.keys():
        raise ValueError("Expected normalization must cover exactly the supplied settings")
    observed_settings = {key: snapshot["settings"][key] for key in settings}
    if json.dumps(expected, sort_keys=True, allow_nan=False) != json.dumps(
        observed_settings, sort_keys=True, allow_nan=False
    ):
        raise ValueError("Selected setting values changed")
    return review


def check_results(
    client: Client, job: str, snapshot: dict[str, Any], expected: dict[str, bytes | None]
) -> dict[str, Any]:
    """Compare small, complete fixture results to independently expected artifact bytes."""
    ports = snapshot["descriptor"]["outputs"]
    declared = {p["result_path_key"] for p in ports}
    required = {p["result_path_key"] for p in ports if p["required"]}
    if not required <= expected.keys() <= declared:
        raise ValueError("Expected artifacts disagree with output ports")
    unavailable = {name for name, data in expected.items() if data is None}
    if required & unavailable:
        raise ValueError("Required artifacts must be available")
    if any(len(data) > 1024 * 1024 for data in expected.values() if data is not None):
        raise ValueError("Fixture artifacts must fit in a single 1 MiB download")
    found = set()
    offset = 0
    while True:
        page = client.call("results", job=job, offset=offset, limit=50)
        if page["status"] != "COMPLETED" or page["snapshot"] != snapshot:
            raise ValueError("Result does not match the completed example")
        for row in page["rows"]:
            if row["kind"] == "metric":
                continue
            name = row["name"]
            if (
                row["kind"] != "artifact"
                or name not in expected
                or name in found
                or row["available"] is not (name not in unavailable)
            ):
                raise ValueError("Unexpected or unavailable artifact")
            if name in unavailable:
                found.add(name)
                continue
            asset = row["asset"]
            data = base64.b64decode(
                client.call("download", handle=asset["handle"])["data"], validate=True
            )
            if (
                len(data) != asset["size"]
                or data != expected[name]
                or hashlib.sha256(data).hexdigest() != asset["sha256"]
            ):
                raise ValueError("Artifact bytes differ")
            found.add(name)
        offset += len(page["rows"])
        if offset == page["total"]:
            break
        if not page["rows"] or offset > page["total"]:
            raise ValueError("Invalid result pagination")
    if found != expected.keys():
        raise ValueError("Missing expected artifact")
    return {
        "protocol": snapshot["descriptor"]["protocol"],
        "tool": snapshot["descriptor"]["id"],
        "checked": ["results", "download"] if found - unavailable else ["results"],
        "artifacts": sorted(found - unavailable),
        "unavailable": sorted(unavailable),
        "limitations": ["local batch fixture only", "no engine qualification"],
    }
