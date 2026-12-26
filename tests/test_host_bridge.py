"""Black-box process checks against an installed Core wheel."""

import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any


def session(tmp_path: Path, frames: list[bytes]) -> list[dict[str, Any]]:
    (tmp_path / "producer.py").write_text("""
import os
os.write(1,b"provider log")
from caddforge.host import HostSpec,Requirement,Requirements

class Tool:
    section = "example"
    name = "probe"
    config_cls = object
    workflow_cls = object
    host_spec = HostSpec(requirements=Requirements(planning=(),local=(
        Requirement(kind="package", name="missing-example-xyz",remedy="Install example"),
    )))
""")
    result = subprocess.run(
        [sys.executable, "-m", "caddforge.host"],
        cwd=tmp_path,
        env={**os.environ, "CADD_FORGE_DEV_PLUGINS": "producer:Tool"},
        input=b"".join(struct.pack(">I", len(frame)) + frame for frame in frames),
        capture_output=True,
        timeout=15,
        check=True,
    )
    payload = result.stdout
    replies = []
    while payload:
        (size,) = struct.unpack(">I", payload[:4])
        replies.append(json.loads(payload[4 : 4 + size]))
        payload = payload[4 + size :]
    return replies


def request(method: str, **params: Any) -> bytes:
    return json.dumps({"id": method, "method": method, "params": params}).encode()


def test_independent_readiness(tmp_path: Path) -> None:
    replies = session(
        tmp_path,
        [
            request("catalog"),
            request("hello", protocol=[2, 0]),
            request("hello", protocol=[1, 0], required=["other"]),
            request("hello", protocol=[1, 9], optional=["other"]),
            b"{",
            request("catalog"),
            *(
                request("readiness", tool="example/probe", target=t, on_allocated_worker=True)
                for t in ("planning", "local", "allocated")
            ),
            request("shell"),
            request("shutdown"),
            request("catalog"),
        ],
    )
    assert [r["error"] for r in replies[:3]] == [
        "hello_required",
        "unsupported_protocol_use_1",
        "unsupported_required_capabilities",
    ]
    assert replies[3]["result"]["protocol"] == [1, 0]
    assert replies[4]["error"] == "invalid_json"
    tool = next(t for t in replies[5]["result"]["tools"] if t["id"] == "example/probe")
    assert tool["issues"] == ["description_failed"]
    assert [r["result"]["status"] for r in replies[6:9]] == ["ready", "blocked", "unknown"]
    assert replies[9]["error"] == "unknown_method"
    assert replies[10:] == [{"id": "shutdown", "result": {}}]
