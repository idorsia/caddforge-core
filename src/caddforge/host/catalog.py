"""Versioned, JSON-only views of installed tool registrations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_core import to_jsonable_python

from caddforge.config import BaseConfig
from caddforge.core.artifacts import InputPort, OutputPort
from caddforge.core.port_semantics import Name
from caddforge.core.runtime_inputs import selector_parts
from caddforge.plugins import Registration, scan_tools

from .readiness import Requirements
from .services import ServiceResolution, service

PROTOCOL = (1, 0)


class Capabilities(BaseModel):
    """Feature identifiers scoped to one integration step."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    required: tuple[Name, ...] = ()
    optional: tuple[Name, ...] = ()


class RetainedSource(BaseModel):
    """Allow an exact installed producer and committed result path key."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    tool: str = Field(strict=True, pattern=r"^[^/\s]+/[^/\s]+$")
    result_path_key: Name


class HostSpec(BaseModel):
    """Explicit producer opt-in. Only listed method fields are client-editable."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    contract: int = Field(default=1, strict=True)
    visibility: Literal["public", "internal"] = "public"
    operation: Literal["batch", "session", "coordinator"] = "batch"
    requirements: Requirements | None = None
    editable: tuple[Name, ...] = ()
    retained_inputs: dict[Name, tuple[RetainedSource, ...]] = Field(default_factory=dict)
    setup: Capabilities | None = None
    execution: Capabilities | None = None
    results: Capabilities | None = None


def fingerprint(value: Any) -> str:
    """Hash canonical JSON, refusing nonfinite numeric defaults."""
    data = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def host_inputs(plugin: Any) -> tuple[InputPort, ...]:
    """Allow explicit inline alternatives without changing pipeline file staging."""
    return tuple(getattr(plugin, "host_input_ports", getattr(plugin, "input_ports", ())))


def host_outputs(plugin: Any) -> tuple[OutputPort, ...]:
    """Allow an explicit public projection without changing pipeline result aliases."""
    return tuple(getattr(plugin, "host_output_ports", getattr(plugin, "output_ports", ())))


def _describe(
    registration: Registration,
    available: frozenset[str],
    resolution: ServiceResolution | None = None,
) -> dict[str, Any]:
    tool = registration.tool
    plugin = tool.plugin
    model = tool.config_cls
    inputs = host_inputs(plugin)
    outputs = host_outputs(plugin)
    spec = getattr(plugin, "host_spec", None)
    issues = []
    if spec is None:
        issues.append("missing_contract")
    elif getattr(spec, "contract", None) != 1:
        issues.append("unsupported_contract")
        spec = None
    elif not isinstance(spec, HostSpec):
        raise ValueError("Invalid contract")
    fields = model.model_fields
    bound = {port.config_field for port in inputs}
    if spec and spec.requirements:
        for target in ("planning", "local", "allocated"):
            for requirement in getattr(spec.requirements, target) or ():
                port_name = requirement.required_without_input
                if port_name and (target == "planning" or port_name not in {p.name for p in inputs}):
                    issues.append("invalid_conditional_requirement")
    if spec and spec.retained_inputs:
        files = {
            p.name
            for p in inputs
            if p.semantics and p.semantics.binding in ("file", "files", "selector")
        }
        ambiguous = any(
            sum(other.config_field == port.config_field for other in inputs) != 1
            for port in inputs
            if port.name in spec.retained_inputs
        )
        if (
            ambiguous
            or spec.retained_inputs.keys() - files
            or not all(spec.retained_inputs.values())
        ):
            issues.append("invalid_retained_inputs")
    destinations = {
        port.config_field
        for port in (*getattr(plugin, "output_ports", ()), *outputs)
        if port.config_field
    }
    managed = set(BaseConfig.model_fields)
    editable = set(spec.editable) if spec else set()
    if (editable | bound | destinations) - fields.keys() or (
        editable & (managed | bound | destinations)
        or bound & (managed | destinations)
        or destinations & managed
    ):
        issues.append("invalid_ownership")
    if any(len({p.name for p in ports}) != len(ports) for ports in (inputs, outputs)):
        issues.append("duplicate_port")
    if any(p.semantics is None for p in inputs):
        issues.append("missing_input_semantics")
    if any(p.semantics is None for p in outputs):
        issues.append("missing_output_semantics")
    # Version one binds canonical model keys only. Alias paths and choices can
    # otherwise route client values into host-controlled fields.
    if any(field.validation_alias not in (None, name) for name, field in fields.items()):
        issues.append("unsupported_validation_alias")
    for port in inputs:
        if port.runtime_selector:
            parts = selector_parts(port.runtime_selector)
            if (
                port.semantics
                and port.semantics.binding == "selector"
                and (
                    len(parts) < 2
                    or any(part.endswith("[]") for part in parts)
                    or port.semantics.items.maximum != 1
                    or sum(other.config_field == port.config_field for other in inputs) != 1
                )
            ):
                issues.append("unsupported_selector")
            if parts[0].removesuffix("[]") != port.config_field:
                issues.append("invalid_selector")
        elif port.semantics and port.semantics.binding == "selector":
            issues.append("missing_selector")
    for output in outputs:
        topology = output.semantics.topology_port if output.semantics else None
        if topology and not any(
            port is not output and port.name == topology for port in (*inputs, *outputs)
        ):
            issues.append("missing_topology")
    ownership = {}
    defaults = {}
    for name, field in fields.items():
        ownership[name] = (
            "host"
            if name in managed or name in destinations
            else "input"
            if name in bound
            else "client"
            if name in editable
            else "producer"
        )
        if field.is_required():
            if spec and ownership[name] == "producer":
                issues.append(f"unbound_required:{name}")
            continue
        if getattr(field, "default_factory_takes_validated_data", False):
            issues.append(f"dependent_default:{name}")
            continue
        defaults[name] = to_jsonable_python(field.get_default(call_default_factory=True))
    contract = {
        "protocol": list(PROTOCOL),
        "spec": spec.model_dump(mode="json") if spec else None,
        "schema": model.model_json_schema(by_alias=False),
        "ownership": ownership,
        "inputs": [asdict(port) for port in inputs],
        "outputs": [asdict(port) for port in outputs],
    }
    available = available - {"workbench.v1", "editor.v1"}
    if resolution:
        contract["workbench_provider"] = {
            "status": resolution.status,
            "distribution": resolution.distribution,
            "version": resolution.version,
        }
    if resolution and resolution.provider is not None:
        available = available | {"workbench.v1"}
        contract["workbench"] = resolution.description
        editor = (resolution.description or {}).get("editor")
        if (
            isinstance(editor, dict)
            and spec
            and spec.setup
            and "editor.v1" in spec.setup.required
            and type(editor.get("version")) is int
            and editor["version"] == 1
            and isinstance(editor.get("fields"), list)
            and editor["fields"]
            and all(isinstance(field, str) and field in spec.editable for field in editor["fields"])
            and isinstance(editor.get("sha256"), str)
            and len(editor["sha256"]) == 64
            and all(
                callable(getattr(resolution.provider, name, None))
                for name in ("editor_document", "editor_start", "editor_save")
            )
        ):
            available = available | {"editor.v1"}
    descriptor = {
        **contract,
        "id": f"{tool.section}/{tool.name}",
        "provider": asdict(registration.provider),
        "defaults": defaults,
        "contract_fingerprint": fingerprint(contract),
        "issues": issues,
    }
    descriptor["descriptor_fingerprint"] = fingerprint(descriptor)
    operations = {}
    for operation in ("setup", "execution", "results"):
        capability = getattr(spec, operation, None)
        blockers = [
            reason
            for reason in issues
            if reason not in {"missing_output_semantics", "missing_topology"}
            or operation == "results"
        ]
        if capability is None:
            blockers.append("undeclared_operation")
        else:
            blockers.extend(
                f"missing:{name}" for name in sorted(set(capability.required) - available)
            )
        if operation == "results" and capability and capability.required:
            blockers.append("result_provider_required")
        if operation == "execution" and operations["setup"]:
            blockers.append("setup_blocked")
        operations[operation] = blockers
    return {**descriptor, "blockers": operations}


def catalog(*, available: frozenset[str] = frozenset(), root: Path | None = None) -> dict[str, Any]:
    """Discover healthy descriptors. A failed description remains visible by ID."""
    registrations, failures = scan_tools()
    diagnostics = [asdict(item) for item in failures]
    tools = []
    for key, registration in sorted(registrations.items()):
        try:
            tools.append(_describe(registration, available, service(root, registration.tool)))
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - isolate third-party providers
            provider = asdict(registration.provider)
            tools.append(
                {
                    "id": key,
                    "provider": provider,
                    "issues": ["description_failed"],
                    "blockers": {
                        op: ["description_failed"] for op in ("setup", "execution", "results")
                    },
                }
            )
            diagnostics.append(
                {
                    "code": "description_failed",
                    "tool_id": key,
                    "provider": provider,
                    "error_type": type(exc).__name__,
                }
            )
    return {"protocol": list(PROTOCOL), "tools": tools, "diagnostics": diagnostics}
