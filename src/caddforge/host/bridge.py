"""Request handling for protocol 1.0 over length-prefixed UTF-8 JSON."""

from __future__ import annotations

import json
import logging
import os
import struct
from pathlib import Path
from typing import Any, BinaryIO

from pydantic import ValidationError

from caddforge.core.execution_state import ExecutionUncertainError
from caddforge.plugins import scan_tools

from .assets import Assets, ProtocolError
from .catalog import PROTOCOL, HostSpec, catalog
from .drafts import prepare
from .editors import editor
from .jobs import job_action, lookup, review, submit
from .readiness import readiness

MAX_FRAME = 4 * 1024 * 1024
READ_ONLY = frozenset({"catalog", "readiness"})
WORKSPACE = frozenset(
    {
        "pipeline.plan_resume",
        "pipeline.resume",
        "pipeline.results",
        "pipeline.capabilities",
        "editor",
        "upload",
        "download",
        "validate",
        "prepare",
        "review",
        "submit",
        "lookup",
        "status",
        "cancel",
        "logs",
        "results",
    }
)


def _root() -> Path | None:
    value = os.environ.get("CADDFORGE_HOST_ROOT")
    if not value:
        return None
    root = Path(value)
    if not root.is_absolute():
        raise ProtocolError("invalid_workspace")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ProtocolError("private_workspace_required")
    return root.resolve()


def dispatch(method: str, params: dict[str, Any]) -> dict[str, Any]:
    """Process only enumerated operations. Never resolve caller-selected code."""
    root = _root()
    features = (
        READ_ONLY
        | WORKSPACE
        | {
            "producer-review.v1",
            "grouped-files.v1",
            "pipeline.v1",
            "monitor.v1",
            "slurm.v1",
            "packs.v1",
        }
        if root
        else READ_ONLY
    )
    if method == "hello":
        version = params.get("protocol")
        if not (
            isinstance(version, list)
            and len(version) == 2
            and all(type(x) is int and x >= 0 for x in version)
            and version[0] == PROTOCOL[0]
        ):
            raise ProtocolError("unsupported_protocol_use_1")
        required = params.get("required", [])
        if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
            raise ProtocolError("invalid_capabilities")
        if set(required) - features:
            raise ProtocolError("unsupported_required_capabilities")
        return {
            "protocol": [PROTOCOL[0], min(version[1], PROTOCOL[1])],
            "capabilities": sorted(features),
            "max_frame": MAX_FRAME,
        }
    if method == "catalog":
        return catalog(available=features, root=root)
    if method == "readiness":
        key = params.get("tool")
        target = params.get("target")
        if root and target == "login":
            from .scheduler import login

            return login(root)
        if not isinstance(key, str) or target not in ("planning", "local", "allocated"):
            raise ProtocolError("invalid_tool_or_target")
        registrations, _ = scan_tools()
        if key not in registrations:
            raise ProtocolError("unknown_or_quarantined_tool")
        spec = getattr(registrations[key].tool.plugin, "host_spec", None)
        requirements = (
            spec.requirements if isinstance(spec, HostSpec) and spec.contract == 1 else None
        )
        return readiness(requirements, target).model_dump(mode="json")
    if method == "shutdown":
        return {}
    if root and method in WORKSPACE:
        if method == "pipeline.capabilities":
            return {
                "version": 1,
                "builtins": [],
                "scatter": False,
                "reduce": False,
                "bindings": ["file"],
            }
        if method == "editor":
            return editor(root, params, features)
        if method == "upload":
            return Assets(root).upload(params)
        if method == "download":
            return Assets(root).download(params)
        if method in ("validate", "prepare"):
            draft = prepare(root, params, features, execute=False)
            return {
                "valid": True,
                "settings": draft.snapshot["settings"],
                "inputs": draft.snapshot["inputs"],
                "diagnostics": draft.snapshot["readiness"].get("producer"),
            }
        if method == "review":
            return review(root, params, features)
        if method == "lookup":
            return lookup(root, params)
        if method == "submit":
            return submit(root, params, features)
        return job_action(root, method, params)
    raise ProtocolError("unknown_method")


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ProtocolError("duplicate_key")
    return obj


def _invalid_number(value: str) -> None:
    raise ProtocolError("nonfinite_number")


def _encode(response: dict[str, Any]) -> bytes:
    return json.dumps(response, allow_nan=False, separators=(",", ":")).encode()


def serve(reader: BinaryIO, writer: BinaryIO) -> None:
    """Serve one ordered session. Framing loss ends the session without resync."""
    negotiated = False
    while True:
        header = reader.read(4)
        if len(header) != 4:
            return
        (size,) = struct.unpack(">I", header)
        if size > MAX_FRAME:
            return
        data = reader.read(size)
        if len(data) != size:
            return
        request_id = None
        shutdown = False
        try:
            try:
                request = json.loads(
                    data.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_invalid_number
                )
                _encode(request)
            except (ValueError, RecursionError) as exc:
                raise ProtocolError("invalid_json") from exc
            if not isinstance(request, dict):
                raise ProtocolError("invalid_request")
            key = request.get("id")
            if not isinstance(key, str) or not 1 <= len(key) <= 128:
                raise ProtocolError("invalid_id")
            request_id = key
            method = request.get("method")
            params = request.get("params", {})
            if not isinstance(method, str) or not isinstance(params, dict):
                raise ProtocolError("invalid_request")
            if method == "hello":
                negotiated = False
            elif not negotiated and method != "shutdown":
                raise ProtocolError("hello_required")
            result = dispatch(method, params)
            response = _encode({"id": key, "result": result})
            if len(response) > MAX_FRAME:
                raise ProtocolError("response_too_large")
            negotiated = True
            shutdown = method == "shutdown"
        except ValidationError as exc:
            fields = [{"loc": list(e["loc"]), "type": e["type"]} for e in exc.errors()[:50]]
            response = _encode({"id": request_id, "error": "validation_failed", "fields": fields})
        except ExecutionUncertainError:
            response = _encode({"id": request_id, "error": "submission_uncertain"})
        except ProtocolError as exc:
            response = _encode({"id": request_id, "error": str(exc)})
        except (Exception, SystemExit):
            logging.getLogger(__name__).exception("Host operation failed")
            response = _encode({"id": request_id, "error": "operation_failed"})
        if len(response) > MAX_FRAME:
            response = _encode({"id": request_id, "error": "response_too_large"})
        writer.write(struct.pack(">I", len(response)) + response)
        writer.flush()
        if shutdown:
            return
