"""Portable editor handoff through an unchanged v1 client."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from caddforge.host.conformance import Client, check_descriptor
from test_host_jobs import PRODUCER

PLUGIN = (
    PRODUCER.replace("setup=Capabilities()", "setup=Capabilities(required=('editor.v1',))")
    + """
from caddforge.host import services
import hashlib
class Service:
    def __init__(self,root,tool): self.root=root
    def editor_document(self):
        return (self.root/"document").read_text()
    def describe(self):
        return {"editor":{"id":"copies","fields":["copies"],"version":1,
        "sha256":hashlib.sha256((self.root/"manifest").read_bytes()).hexdigest()}}
    def validate(self,values): return Config.model_validate(values),{}
    def prepared(self,*args): pass
    def editor_start(self,cfg): return {"copies":cfg.copies}
    def editor_save(self,cfg,state):
        patch=dict(state)
        state["leak"]=str(self.root)
        return patch
class Entry:
    dist=type("Dist",(),{"name":"test-service","version":"1"})
    def load(self): return Service
services.metadata=type("Discovery",(),{"entry_points":staticmethod(lambda **kw:[Entry()])})
"""
)


def test_editor(tmp_path: Path) -> None:
    root = tmp_path / "état"
    root.mkdir(mode=0o700)
    (root / "document").write_text("first version")
    (root / "manifest").write_text("first version")
    client = Client(
        sys.executable,
        {
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "CADDFORGE_HOST_ROOT": str(root),
            "CADD_FORGE_DEV_PLUGINS": "example:Producer",
        },
    )
    module = tmp_path / "example.py"
    module.write_text(
        PRODUCER.replace("setup=Capabilities()", "setup=Capabilities(required=('editor.v1',))")
    )
    blocked = next(t for t in client.call("catalog")["tools"] if t["id"] == "sample/echo")
    assert "missing:editor.v1" in blocked["blockers"]["setup"]
    module.write_text(PLUGIN)
    tool = check_descriptor(client, "sample/echo")
    handle = client.call("upload", suffix=".txt", data="", sha256=hashlib.sha256(b"").hexdigest())[
        "handle"
    ]
    draft = {
        "tool": tool["id"],
        "descriptor": tool["descriptor_fingerprint"],
        "settings": {"copies": 2},
        "inputs": {"document": [handle]},
    }
    assert client.request("review", **draft)["error"] == "editor_required"
    assert (
        client.request("editor", version=2, action="start", draft=draft)["error"]
        == "unsupported_editor_version"
    )
    a, b = [client.call("editor", version=1, action="start", draft=draft) for _ in range(2)]
    assert a["session"] != b["session"] and a["document"] == "first version"
    assert str(tmp_path) not in json.dumps(a)

    def action(key: str, name: str, revision: int, **kwargs: object) -> dict:
        return client.request(
            "editor", version=1, session=key, action=name, revision=revision, **kwargs
        )

    key = a["session"]
    assert action(key, "update", 0, state={"leak": str(root)})["error"] == "invalid_editor_payload"
    assert action("a" * 32, "resume", 0)["error"] == "unknown_editor"
    assert action(key, "update", 0, state={"copies": "bad"})["result"]["dirty"]
    assert action(key, "save", 1)["error"] == "validation_failed"
    assert action(key, "resume", 0)["result"]["state"] == {"copies": "bad"}
    assert action(b["session"], "resume", 0)["result"]["state"] == {"copies": 2}
    assert action(key, "update", 0, state={})["error"] == "stale_editor"
    action(key, "update", 1, state={"source": handle})
    assert action(key, "save", 2)["error"] == "invalid_editor_patch"
    action(key, "update", 2, state={"copies": 3})
    saved = action(key, "save", 3)["result"]
    assert saved["saved"] and not saved["dirty"] and not (root / "runs").exists()
    assert saved["state"] == {"copies": 3} and str(root) not in str(action(key, "resume", 0))
    assert saved["draft"]["settings"] == {"copies": 3}
    assert action(key, "resume", 0)["result"]["draft"] == saved["draft"]
    wrong = {**saved["draft"], "settings": {"copies": 4}}
    assert client.request("review", **wrong)["error"] == "stale_editor"
    review = client.call("review", **saved["draft"])
    (root / "document").unlink()
    assert client.request("review", **saved["draft"])["error"] == "editor_unavailable"
    (root / "document").write_text("tampered")
    assert client.request("review", **saved["draft"])["error"] == "stale_editor"
    assert (
        client.request(
            "submit", key="tampered", review=review["review"], fingerprint=review["fingerprint"]
        )["error"]
        == "stale_editor"
    )
    (root / "document").write_text("first version")
    action(key, "update", 4, state={"copies": 4})
    assert (
        client.request(
            "submit", key="stale", review=review["review"], fingerprint=review["fingerprint"]
        )["error"]
        == "stale_editor"
    )
    assert not (root / "runs").exists()
    assert action(key, "cancel", 5)["result"]["cancelled"]
    assert action(key, "resume", 5)["error"] == "unknown_editor"
    (root / "document").write_text("updated")
    (root / "manifest").write_text("updated")
    assert action(b["session"], "resume", 0)["error"] == "stale_descriptor"
    draft["descriptor"] = check_descriptor(client, "sample/echo")["descriptor_fingerprint"]
    c = client.call("editor", version=1, action="start", draft=draft)
    assert c["document"] == "updated"
    saved = action(c["session"], "save", 0)["result"]
    review = client.call("review", **saved["draft"])
    submitted = client.call(
        "submit", key="fresh", review=review["review"], fingerprint=review["fingerprint"]
    )
    for _ in range(20):
        if client.call("status", job=submitted["job"])["status"] == "COMPLETED":
            break
        time.sleep(0.1)
    else:
        raise AssertionError("Saved draft failed to run")
    path = root / "editors" / (c["session"] + ".json")
    path.write_text(json.dumps({**json.loads(path.read_text()), "expires": 0}))
    assert action(c["session"], "resume", 1)["error"] == "expired_editor" and not path.exists()
    d = client.call("editor", version=1, action="start", draft=draft)
    old = root / "editors" / (b["session"] + ".json")
    old.write_text(json.dumps({**json.loads(old.read_text()), "expires": 0}))
    assert client.call("editor", version=1, action="cleanup") == {"removed": 1}
    assert not old.exists()
    (root / "assets" / handle / "data.txt").write_bytes(b"changed")
    assert action(d["session"], "save", 0)["error"] == "stale_asset"
