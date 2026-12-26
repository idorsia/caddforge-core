"""Normalize reviewed local batch drafts inside a trusted producer environment."""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from caddforge.config import BaseConfig
from caddforge.core.tool import ToolSpec
from caddforge.plugins import scan_tools

from .assets import Assets, ProtocolError
from .bindings import Item, validate_bindings
from .catalog import _describe, fingerprint
from .readiness import readiness
from .services import SetupService, service


@dataclass
class Draft:
    """Private executable state and its durable, path-free review evidence."""

    tool: ToolSpec
    config: BaseConfig
    snapshot: dict[str, Any]
    provider: SetupService | None


def _paths(value: Any) -> set[Path]:
    if isinstance(value, Path):
        return {value}
    if isinstance(value, BaseModel):
        return _paths(dict(value))
    if isinstance(value, dict):
        return _paths(list(value.values()))
    if isinstance(value, (tuple, list, set, frozenset)):
        return {path for item in value for path in _paths(item)}
    return set()


def environment() -> str:
    """Bind reviews to interpreter and installed distributions, including upgrades."""
    packages = sorted((d.name or "", d.version or "") for d in metadata.distributions())
    return fingerprint([sys.executable, sys.version, platform.machine(), packages])


def prepare(
    root: Path, params: dict[str, Any], features: frozenset[str], *, execute: bool
) -> Draft:
    """Bind opaque handles using producer inspection and enforce local compute policy."""
    key = params.get("tool")
    registrations, _ = scan_tools()
    if not isinstance(key, str) or key not in registrations:
        raise ProtocolError("unknown_or_quarantined_tool")
    registration = registrations[key]
    tool = registration.tool
    provider = service(root, tool)
    descriptor = _describe(registration, features, provider)
    if descriptor["descriptor_fingerprint"] != params.get("descriptor"):
        raise ProtocolError("stale_descriptor")
    if descriptor["blockers"]["execution" if execute else "setup"]:
        raise ProtocolError("unsupported_operation")
    spec = tool.plugin.host_spec
    if spec.operation != "batch" or spec.visibility != "public":
        raise ProtocolError("unsupported_operation")
    reports = {}
    for target in ("planning", "local") if execute else ("planning",):
        report = readiness(spec.requirements, target)
        if report.status != "ready":
            raise ProtocolError(f"{target}_not_ready")
        reports[target] = report.model_dump(mode="json")
    values = params.get("settings", {})
    bindings = params.get("inputs", {})
    if not isinstance(values, dict) or values.keys() - set(spec.editable):
        raise ProtocolError("unmanaged_setting")
    ports = {port.name: port for port in getattr(tool.plugin, "input_ports", ())}
    if not isinstance(bindings, dict) or bindings.keys() - ports.keys():
        raise ProtocolError("unknown_input")
    data = dict(values)
    assets = Assets(root)
    allowed = set()
    items: dict[str, list[Item]] = {}
    evidence = {}
    for name, handles in bindings.items():
        port = ports[name]
        binding = port.semantics.binding
        if binding not in ("file", "files") or port.config_field in data:
            raise ProtocolError("provider_binding_required")
        if not isinstance(handles, list) or not handles:
            raise ProtocolError("invalid_binding")
        paths = []
        items[name] = []
        evidence[name] = []
        inspect = getattr(tool.plugin, "inspect_host_input", None)
        if not callable(inspect):
            raise ProtocolError("input_inspection_required")
        for index, handle in enumerate(handles):
            path, manifest = assets.resolve(handle)
            item = Item.model_validate(inspect(name, path, index))
            evidence[name].append({"asset": manifest, "item": item.model_dump(mode="json")})
            allowed.add(path)
            paths.append(path)
            items[name].append(item)
        data[port.config_field] = paths if binding == "files" else paths[0]
    try:
        validate_bindings(tuple(ports.values()), items)
    except ValueError as exc:
        raise ProtocolError("invalid_binding") from exc
    policy = BaseConfig(job_name="host", registry_path=root / "registry.sqlite")
    payload = {**data, **policy.model_dump()}
    details = {}
    if provider:
        config, details = provider.validate(payload)
    else:
        config = tool.config_cls.model_validate(payload)
    if any(getattr(config, k) != v for k, v in policy) or _paths(config) - allowed - {
        policy.registry_path
    }:
        raise ProtocolError("compute_policy_violation")
    normalized = config.model_dump(mode="json", include=set(spec.editable))
    snapshot = {
        "descriptor": descriptor,
        "environment": environment(),
        "inputs": evidence,
        "settings": normalized,
        "compute": "local",
        "workbench": details,
        "readiness": reports,
        "config_fingerprint": fingerprint(config.model_dump(mode="json")),
    }
    return Draft(tool, config, snapshot, provider)
