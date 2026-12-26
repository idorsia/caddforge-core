"""Run a previously unknown producer through installed Core with no GUI."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from host_v1.client import Client, discover

PRODUCER = """
import time
from uuid import uuid4
from pathlib import Path
from caddforge.config import BaseConfig
from caddforge.core import Job,Result,JobStatus,InputPort,OutputPort
from caddforge.host import HostSpec,Requirements,Capabilities,InputSemantics,OutputSemantics,Item

class Config(BaseConfig):
    source: Path
    copies: int = 1

class Workflow:
    def __init__(self,config):
        self.config=config

    def prepare_job(self):
        return Job(id=uuid4().hex,tool_name="echo")

    def run(self,job,context=None):
        time.sleep(0.5)
        print("working")
        path=Path(job.run_directory)/"output.txt"
        path.write_bytes(self.config.source.read_bytes()*self.config.copies)
        return Result(job.id,job.tool_name,JobStatus.COMPLETED,{"count":self.config.copies},{"text":path})

class Producer:
    name="echo"
    section="sample"
    config_cls=Config
    workflow_cls=Workflow
    input_ports=(InputPort("document","file","source",semantics=InputSemantics("text",("txt",))),)
    output_ports=(OutputPort("reply","file","text",semantics=OutputSemantics("text","txt","artifact")),)
    host_spec=HostSpec(editable=("copies",),requirements=Requirements(planning=(),local=()),
        setup=Capabilities(),execution=Capabilities(),results=Capabilities())

    def inspect_host_input(self,name,path,index):
        return Item(format="txt",records=(str(index),))
"""


def test_review_submit_and_reconcile(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    client = Client(
        sys.executable,
        {
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "CADDFORGE_HOST_ROOT": str(root),
            "CADD_FORGE_DEV_PLUGINS": "",
        },
    )
    assert not discover(json.dumps(client.call("catalog")))
    (tmp_path / "example_producer.py").write_text(PRODUCER)
    info = tmp_path / "example_producer-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: example-producer\nVersion: 1\n")
    (info / "entry_points.txt").write_text(
        "[caddforge.tools]\nexample = example_producer:Producer\n"
    )
    (tool,) = discover(json.dumps(client.call("catalog")))
    data = b"hello"
    upload = {
        "data": base64.b64encode(data).decode(),
        "suffix": ".txt",
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    asset = client.call("upload", **upload)
    draft = {
        "tool": tool["id"],
        "descriptor": tool["descriptor_fingerprint"],
        "inputs": {tool["inputs"][0]["name"]: [asset["handle"]]},
    }
    assert (
        client.request("validate", **draft, settings={"backend": "slurm"})["error"]
        == "unmanaged_setting"
    )
    assert client.call("prepare", **draft)["valid"]
    review = client.call("review", **draft)
    request = {"review": review["review"], "fingerprint": review["fingerprint"], "key": "unique"}
    assert client.request("submit", **dict(request, fingerprint="stale"))["error"] == "stale_review"
    job = client.call("submit", **request)["job"]
    assert client.call("submit", **request)["job"] == job
    assert (
        client.request("submit", **dict(request, fingerprint="changed"))["error"] == "key_conflict"
    )
    for _ in range(20):
        status = client.call("status", job=job)["status"]
        if status not in ("PENDING", "RUNNING"):
            break
        time.sleep(0.1)
    assert status == "COMPLETED"
    assert len(list(root.glob("runs/*/*/metadata.json"))) == 1
    assert "working" in client.call("logs", job=job)["text"]
    result = client.call("results", job=job, offset=1, limit=1)
    assert result["total"] == 2 and result["snapshot"] == review["snapshot"]
    handle = result["rows"][0]["asset"]["handle"]
    assert base64.b64decode(client.call("download", handle=handle)["data"]) == data

    # Only the environment changes. The consumer object and historical job stay live.
    (tmp_path / "example_producer.py").write_text(
        PRODUCER.replace("copies: int = 1", "copies: int = 2\n    annotate: bool = False").replace(
            'editable=("copies",)', 'editable=("copies","annotate")'
        )
    )
    (info / "METADATA").write_text("Name: example-producer\nVersion: 2\n")
    (updated,) = discover(json.dumps(client.call("catalog")))
    assert updated["defaults"]["copies"] == 2 and updated["defaults"]["annotate"] is False
    assert client.request("submit", **dict(request, key="new"))["error"] == "stale_descriptor"
    assert client.call("submit", **request)["job"] == job
    assert client.call("results", job=job)["snapshot"] == review["snapshot"]
    draft["descriptor"] = updated["descriptor_fingerprint"]
    assert client.call("review", **draft)["snapshot"]["settings"]["copies"] == 2
    (root / "assets" / asset["handle"] / "data.txt").write_bytes(b"changed")
    assert client.request("review", **draft)["error"] == "stale_asset"
