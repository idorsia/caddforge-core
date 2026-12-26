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


class Client:
    """A fixed standard-library client. Each request can use a fresh environment."""

    def __init__(self, python: str, env: dict[str, str]) -> None:
        self.python = python
        self.env = env

    def request(self, method: str, **params: Any) -> dict[str, Any]:
        import struct
        import subprocess

        requests = [
            {
                "id": "init",
                "method": "hello",
                "params": {"protocol": [1, 0], "required": ["catalog"]},
            },
            {"id": "op", "method": method, "params": params},
        ]
        frames = [json.dumps(r).encode() for r in requests]
        proc = subprocess.run(
            [self.python, "-m", "caddforge.host"],
            input=b"".join(struct.pack(">I", len(f)) + f for f in frames),
            env=self.env,
            capture_output=True,
            check=True,
            timeout=20,
        )
        data = proc.stdout
        for expected in requests:
            (size,) = struct.unpack(">I", data[:4])
            assert size <= 4194304
            response = json.loads(data[4 : 4 + size])
            assert response["id"] == expected["id"]
            data = data[4 + size :]
            if expected["id"] == "init":
                assert response["result"]["protocol"] == [1, 0]
        assert not data
        return response

    def call(self, method: str, **params: Any) -> dict[str, Any]:
        response = self.request(method, **params)
        assert "error" not in response, response
        return response["result"]
