"""Normalize reviewed local batch drafts inside a trusted producer environment."""

from __future__ import annotations

import inspect
import platform
import sys
from copy import deepcopy
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticCustomError

from caddforge.config import BaseConfig
from caddforge.core.filesystem import file_sha256
from caddforge.core.runtime_inputs import selector_parts
from caddforge.core.tool import ToolSpec
from caddforge.plugins import scan_tools

from . import scheduler
from .assets import Assets, ProtocolError, issued_result
from .bindings import Item, validate_bindings
from .catalog import _describe, fingerprint, host_inputs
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


def environment(tool: ToolSpec, distribution: str | None) -> str:
    """Bind reviews to interpreter and installed distributions, including upgrades."""
    packages = sorted((d.name or "", d.version or "") for d in metadata.distributions())
    files = {
        Path(inspect.getfile(cls)).resolve()
        for cls in (type(tool.plugin), tool.workflow_cls, tool.config_cls)
    }
    sources = {str(path): file_sha256(path) for path in files}
    record = metadata.distribution(distribution).read_text("RECORD") if distribution else None
    return fingerprint([sys.executable, sys.version, platform.machine(), packages, sources, record])


def prepare(
    root: Path,
    params: dict[str, Any],
    features: frozenset[str],
    *,
    execute: bool,
    deferred: dict[str, Any] | None = None,
) -> Draft:
    """Bind opaque handles using producer inspection and enforce local compute policy."""
    if "backend" in params or "profile" in params:
        raise ProtocolError("use_compute_profile")
    key = params.get("tool")
    registrations, _ = scan_tools()
    if not isinstance(key, str) or key not in registrations:
        raise ProtocolError("unknown_or_quarantined_tool")
    registration = registrations[key]
    tool = registration.tool
    resolution = service(root, tool)
    descriptor = _describe(registration, features, resolution)
    provider = resolution.provider if resolution else None
    if descriptor["descriptor_fingerprint"] != params.get("descriptor"):
        raise ProtocolError("stale_descriptor")
    if descriptor["blockers"]["execution" if execute else "setup"]:
        raise ProtocolError("unsupported_operation")
    spec = tool.plugin.host_spec
    if spec.operation != "batch" or spec.visibility != "public":
        raise ProtocolError("unsupported_operation")
    reports = {}
    planning = readiness(spec.requirements, "planning")
    if planning.status != "ready":
        raise ProtocolError("planning_not_ready")
    reports["planning"] = planning.model_dump(mode="json")
    values = params.get("settings", {})
    bindings = params.get("inputs", {})
    if not isinstance(values, dict) or values.keys() - set(spec.editable):
        raise ProtocolError("unmanaged_setting")
    ports = {port.name: port for port in host_inputs(tool.plugin)}
    if not isinstance(bindings, dict) or bindings.keys() - ports.keys():
        raise ProtocolError("unknown_input")
    data = dict(values)
    assets = Assets(root)
    allowed = set()
    items: dict[str, list[Item]] = {}
    evidence = {}
    leaves: dict[str, tuple[list[str], Path]] = {}
    for name, output in (deferred or {}).items():
        port = ports.get(name)
        if (
            not port
            or port.kind != output["kind"]
            or port.semantics.binding != "file"
            or port.semantics.paired_group
        ):
            raise ProtocolError("incompatible_link")
        fmt = output["semantics"]["format"]
        if fmt not in port.semantics.formats:
            raise ProtocolError("incompatible_link")
        items[name] = [Item(format=fmt, records=("pending",))]
        evidence[name] = [{"pending": True}]
        value = root / "deferred" / (fingerprint(output) + "." + fmt)
        allowed.add(value)
        data[port.config_field] = value
    groups = {}
    for name, handles in bindings.items():
        port = ports[name]
        binding = port.semantics.binding
        nested = binding == "selector"
        if nested:
            parts = selector_parts(port.runtime_selector)
            if (
                len(parts) < 2
                or any(part.endswith("[]") for part in parts)
                or not isinstance(handles, list)
                or len(handles) != 1
            ):
                raise ProtocolError("invalid_binding")
            binding = "file"
        if binding not in ("file", "files", "value", "values") or port.config_field in data:
            raise ProtocolError("provider_binding_required")
        if not isinstance(handles, list) or not handles:
            raise ProtocolError("invalid_binding")
        bound = []
        items[name] = []
        evidence[name] = []
        inspect = getattr(tool.plugin, "inspect_host_input", None)
        if not callable(inspect):
            raise ProtocolError("input_inspection_required")
        for index, handle in enumerate(handles):
            if binding in ("file", "files"):
                value, manifest = assets.resolve(handle)
                if (
                    name not in spec.retained_inputs
                    and "producer" in manifest
                    and not issued_result(root, handle, manifest)
                ):
                    raise ProtocolError("unverified_result")
                if name in spec.retained_inputs:
                    source_info = manifest.get("producer")
                    if (
                        not isinstance(source_info, dict)
                        or not issued_result(root, handle, manifest)
                        or source_info.get("sha256") != manifest["sha256"]
                        or not any(
                            source_info.get("tool") == rule.tool
                            and source_info.get("result_path_key") == rule.result_path_key
                            for rule in spec.retained_inputs[name]
                        )
                    ):
                        raise ProtocolError("retained_result_required")
                allowed.add(value)
                source = {"asset": manifest}
            else:
                if not isinstance(handle, str):
                    raise ProtocolError("invalid_inline_value")
                value = handle
                source = {"value": value}
            try:
                item = Item.model_validate(inspect(name, value, index, deepcopy(values)))
            except (ValueError, OSError, TypeError, RuntimeError) as exc:
                raise ValidationError.from_exception_data(
                    "Input",
                    [
                        {
                            "loc": ("inputs", name, index),
                            "type": PydanticCustomError(
                                "invalid_record", "Check the selected input"
                            ),
                            "input": None,
                        }
                    ],
                ) from exc
            evidence[name].append({**source, "item": item.model_dump(mode="json")})
            bound.append(value)
            items[name].append(item)
        if port.runtime_selector and "[]" in port.runtime_selector and binding == "files":
            groups.setdefault(port.config_field, {})[name] = bound
        elif nested:
            leaves[port.config_field] = (parts, bound[0])
            node = data
            for part in parts[:-1]:
                node[part] = {}
                node = node[part]
            node[parts[-1]] = bound[0]
        else:
            data[port.config_field] = bound if binding in ("files", "values") else bound[0]
    try:
        validate_bindings(tuple(ports.values()), items)
    except ValueError as exc:
        raise ProtocolError("invalid_binding") from exc
    for field, files in groups.items():
        if field in data or not callable(getattr(tool.plugin, "bind_host_group", None)):
            raise ProtocolError("unsupported_group")
        try:
            data[field] = tool.plugin.bind_host_group(
                field, files, deepcopy(values), deepcopy(evidence), bound=deepcopy(data)
            )
        except ValueError as exc:
            raise ProtocolError("invalid_group") from exc
    policy, compute = scheduler.policy(
        root, params, registration.provider.distribution, spec.requirements, evidence
    )
    payload = {**deepcopy(data), **policy.model_dump()}
    details = {}
    if provider is not None:
        config, details = provider.validate(payload)
    else:
        config = tool.config_cls.model_validate(payload)
    for port in ports.values():
        field = port.config_field
        if field in leaves:
            path, expected = leaves[field]
            observed = config
            for key in path:
                if not isinstance(observed, BaseModel) or key not in type(observed).model_fields:
                    raise ProtocolError("changed_input_binding")
                observed = getattr(observed, key)
            if not isinstance(observed, Path) or observed != expected:
                raise ProtocolError("changed_input_binding")
        elif field in data and getattr(config, field) != data[field]:
            raise ProtocolError("changed_input_binding")
    scientific = {name: value for name, value in config if name not in BaseConfig.model_fields}
    if any(getattr(config, k) != v for k, v in policy) or _paths(scientific) - allowed:
        raise ProtocolError("compute_policy_violation")
    preview = getattr(tool.plugin, "review_host_inputs", None)
    if callable(preview) and not deferred:
        try:
            reports["producer"] = preview(config, deepcopy(evidence))
        except ValueError as exc:
            raise ProtocolError("incompatible_preparation") from exc
    if policy.backend == "slurm":
        reports["login"] = {"status": "ready"}
        reports["allocated"] = {"status": "unknown", "reason": "pending_worker_probe"}
    elif execute:
        local = readiness(spec.requirements, "local", bound_inputs=frozenset(evidence))
        if local.status != "ready":
            raise ProtocolError("local_not_ready")
        reports["local"] = local.model_dump(mode="json")
    normalized = config.model_dump(mode="json", include=set(spec.editable))
    snapshot = {
        "descriptor": descriptor,
        "environment": environment(tool, registration.provider.distribution),
        "inputs": evidence,
        "settings": normalized,
        "compute": compute,
        "workbench": details,
        "readiness": reports,
        "config_fingerprint": fingerprint(config.model_dump(mode="json")),
    }
    return Draft(tool, config, snapshot, provider)
