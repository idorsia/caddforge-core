"""Request handling for protocol 1.0 over length-prefixed UTF-8 JSON."""

from __future__ import annotations

import json
import logging
import struct
from typing import Any, BinaryIO

from caddforge.plugins import scan_tools

from .catalog import PROTOCOL, HostSpec, catalog
from .readiness import readiness

MAX_FRAME = 4 * 1024 * 1024
FEATURES = frozenset({"catalog", "readiness"})


class ProtocolError(Exception):
    """A client-actionable error that is safe to return across the boundary."""


def dispatch(method: str, params: dict[str, Any]) -> dict[str, Any]:
    """Process only enumerated operations. Never resolve caller-selected code."""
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
        if set(required) - FEATURES:
            raise ProtocolError("unsupported_required_capabilities")
        return {
            "protocol": [PROTOCOL[0], min(version[1], PROTOCOL[1])],
            "capabilities": sorted(FEATURES),
            "max_frame": MAX_FRAME,
        }
    if method == "catalog":
        return catalog(available=FEATURES)
    if method == "readiness":
        key = params.get("tool")
        target = params.get("target")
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
        except ProtocolError as exc:
            response = _encode({"id": request_id, "error": str(exc)})
        except (Exception, SystemExit):
            logging.getLogger(__name__).exception("Host operation failed")
            response = _encode({"id": request_id, "error": "operation_failed"})
        writer.write(struct.pack(">I", len(response)) + response)
        writer.flush()
        if shutdown:
            return
