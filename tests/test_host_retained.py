"""Exercise trust boundaries through actual bridge restarts."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pytest
from test_host_jobs import PRODUCER

from caddforge.host.conformance import Client, check_descriptor, check_review


def test_retained_source(tmp_path: Path) -> None:
    root = tmp_path / "state"
    client = Client(
        sys.executable,
        {
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "CADDFORGE_HOST_ROOT": str(root),
            "CADD_FORGE_DEV_PLUGINS": "demo:Producer,demo:Consumer",
        },
    )
    module = tmp_path / "demo.py"
    module.write_text(
        PRODUCER.replace(
            '{"text":path})', '{"text":path},extra={"retained_sha256":{"text":file_sha256(path)}})'
        )
        .replace(
            'OutputSemantics("text","txt","artifact")',
            'OutputSemantics("text","txt","artifact",reusable=True)',
        )
        .replace(
            'print("working")',
            """
        import hashlib
        assert job.metadata["host_input_sha256"] == {
            "document": [hashlib.sha256(self.config.source.read_bytes()).hexdigest()]}
        """,
        )
        + """
from caddforge.host import RetainedSource
from caddforge.core.filesystem import file_sha256

class Consumer(Producer):
    name="reuse"
    host_spec=Producer.host_spec.model_copy(update={"retained_inputs":{"document":(
        RetainedSource(tool="sample/echo",result_path_key="text"),)}})
    def inspect_host_input(self,*args):
        Path(__file__).with_suffix(".inspected").touch()
        return super().inspect_host_input(*args)
"""
    )
    producer = check_descriptor(client, "sample/echo")
    consumer = check_descriptor(client, "sample/reuse")
    rule = {"tool": "sample/echo", "result_path_key": "text"}
    assert consumer["spec"]["retained_inputs"] == {"document": [rule]}
    data = b"trusted"
    digest = hashlib.sha256(data).hexdigest()
    uploaded = client.call(
        "upload",
        suffix=".txt",
        data=base64.b64encode(data).decode(),
        sha256=digest,
        producer={**rule, "job": "fake", "sha256": digest},
    )
    assert "producer" not in uploaded
    draft = dict(tool=consumer["id"], descriptor=consumer["descriptor_fingerprint"])

    def reject(handle: str) -> None:
        marker = module.with_suffix(".inspected")
        marker.unlink(missing_ok=True)
        assert (
            client.request("validate", **draft, inputs={"document": [handle]})["error"]
            == "retained_result_required"
        )
        assert not marker.exists()

    reject(uploaded["handle"])
    review = check_review(client, producer, {"document": [uploaded["handle"]]}, {})

    def run(key: str) -> str:
        job = client.call(
            "submit", key=key, review=review["review"], fingerprint=review["fingerprint"]
        )["job"]
        for _ in range(30):
            if client.call("status", job=job)["status"] == "COMPLETED":
                return job
            time.sleep(0.1)
        raise AssertionError("Producer did not complete")

    job = run("first")
    rows = client.call("results", job=job)["rows"]
    asset = next(row["asset"] for row in rows if row["kind"] == "artifact")
    assert asset["producer"]["attempt"]
    assert asset["producer"] == {
        **rule,
        "job": job,
        "sha256": digest,
        "attempt": asset["producer"]["attempt"],
    }
    handle = asset["handle"]

    reviewed = check_review(client, consumer, {"document": [handle]}, {})
    assert reviewed["snapshot"]["inputs"]["document"][0]["asset"] == asset
    manifest = root / "assets" / handle / "manifest.json"
    for wrong in (
        {"tool": "sample/other"},
        {"result_path_key": "another"},
        {"sha256": "bad"},
        {"job": ""},
        {"job": "other-job"},
        {"attempt": "wrong"},
    ):
        manifest.write_text(json.dumps({**asset, "producer": {**asset["producer"], **wrong}}))
        reject(handle)
    manifest.write_text(json.dumps(asset))
    (manifest.parent / "data.txt").write_bytes(b"tamper")
    assert (
        client.request(
            "submit", key="stale", review=reviewed["review"], fingerprint=reviewed["fingerprint"]
        )["error"]
        == "stale_asset"
    )
    other = run("second")
    (output,) = (root / "runs").glob("*/" + other + "/output.txt")
    output.write_bytes(b"replaced before first download")
    assert client.request("results", job=other)["error"] == "stale_result"


def test_only_committed_success_can_issue_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from caddforge.core import Job, JobStatus, Result
    from caddforge.host.jobs import _results

    for index, (failed, reusable, hashed) in enumerate(
        [(True, True, True), (False, False, True), (False, True, False)]
    ):
        key = "a" * 32
        root = tmp_path / str(index)
        (root / "reviews").mkdir(parents=True)
        descriptor = {
            "id": "sample/echo",
            "blockers": {"results": []},
            "spec": {"results": {"required": []}},
            "outputs": [{"result_path_key": "text", "semantics": {"reusable": reusable}}],
        }
        (root / "reviews" / (key + ".json")).write_text(
            json.dumps({"snapshot": {"descriptor": descriptor}})
        )
        source = root / "run" / "example.txt"
        source.parent.mkdir()
        source.write_bytes(b"data")
        status = JobStatus.FAILED if failed else JobStatus.COMPLETED
        job = Job(
            id="example",
            tool_name="echo",
            status=status,
            run_directory=source.parent,
            metadata={"host_review": key, "section": "sample"},
        )
        result = Result(
            job.id,
            job.tool_name,
            status,
            paths={"text": source},
            extra={"retained_sha256": {"text": hashlib.sha256(b"data").hexdigest()}}
            if hashed
            else {},
        )
        monkeypatch.setattr("caddforge.host.jobs.load_result_for_job", lambda job: result)
        asset = _results(root, job, {})["rows"][0]["asset"]
        assert "producer" not in asset


def test_restricted_alias(tmp_path: Path) -> None:
    from caddforge.host import RetainedSource

    for tool in ("one", "one/two/three", "one/ two"):
        with pytest.raises(ValueError):
            RetainedSource(tool=tool, result_path_key="key")
    (tmp_path / "alias.py").write_text(
        PRODUCER
        + """
from caddforge.host import RetainedSource
Producer.input_ports+=(InputPort("alias","file","source",required=False,semantics=InputSemantics("text",("txt",))),)
Producer.host_spec=Producer.host_spec.model_copy(update={"retained_inputs":{"document":(
        RetainedSource(tool="sample/echo",result_path_key="text"),)}})
"""
    )
    client = Client(
        sys.executable,
        {
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "CADDFORGE_HOST_ROOT": str(tmp_path / "state"),
            "CADD_FORGE_DEV_PLUGINS": "alias:Producer",
        },
    )
    tool = next(t for t in client.call("catalog")["tools"] if t["id"] == "sample/echo")
    assert "invalid_retained_inputs" in tool["blockers"]["setup"]


def test_late_output_is_not_adopted(tmp_path,monkeypatch):
    from caddforge.host.jobs import _results
    from caddforge.host.assets import ProtocolError
    from caddforge.core import Job,JobStatus,Result
    import pytest
    review="a"*32
    (tmp_path/"reviews").mkdir()
    descriptor={"blockers":{"results":[]},"spec":{"results":{"required":[]}},"outputs":[{"result_path_key":"late"}]}
    (tmp_path/"reviews"/(review+".json")).write_text(json.dumps({"snapshot":{"descriptor":descriptor}}))
    job=Job("late","echo",status=JobStatus.COMPLETED,run_directory=tmp_path,metadata={"host_review":review})
    file=tmp_path/"late.txt"
    result=Result(job.id,job.tool_name,job.status,paths={"late":file},extra={"host_sha256":{}})
    monkeypatch.setattr("caddforge.host.jobs.load_result_for_job",lambda job:result)
    file.write_text("late")
    with pytest.raises(ProtocolError,match="stale_result"):
        _results(tmp_path,job,{})
