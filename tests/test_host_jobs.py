"""Run a previously unknown producer through installed Core with no GUI."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pytest
from host_v1.client import discover
from host_v1.distribution import install

from caddforge.host.conformance import Client, check_descriptor, check_results, check_review

PRODUCER = """
import time
from uuid import uuid4
from typing import Literal
from pathlib import Path
from caddforge.config import BaseConfig
from caddforge.core import Job,Result,JobStatus,InputPort,OutputPort
from caddforge.host import HostSpec,Requirements,Capabilities,InputSemantics,OutputSemantics,Item

class Config(BaseConfig):
    source: Path
    copies: int = 1
    style: Literal["plain","short"] = "plain"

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
    host_spec=HostSpec(editable=("copies","style"),requirements=Requirements(planning=(),local=()),
        setup=Capabilities(),execution=Capabilities(),results=Capabilities())

    def inspect_host_input(self,name,path,index,settings):
        return Item(format="txt",records=(str(index),))
"""


def test_frozen_consumer() -> None:
    import inspect

    installed = Path(inspect.getfile(Client)).read_bytes()
    assert (
        hashlib.sha256(installed).hexdigest()
        == "64e1f202f6a36be8c2b92fd2b3a65afd543cc47c5cae7a5d84cd84bebebb9c80"
    )


def test_review_submit_and_reconcile(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    client = Client(
        os.environ.get("CADDFORGE_TEST_PRIOR_PYTHON", sys.executable),
        {
            **os.environ,
            "PYTHONPATH": str(tmp_path / "installed"),
            "CADDFORGE_HOST_ROOT": str(root),
            "CADD_FORGE_DEV_PLUGINS": "",
        },
    )
    assert not discover(json.dumps(client.call("catalog")))
    install(tmp_path, 1, PRODUCER)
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
    assert check_descriptor(client, tool["id"]) == tool
    review = check_review(client, tool, draft["inputs"], {})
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

    report = check_results(client, job, review["snapshot"], {"text": data})
    assert report["protocol"] == [1, 0] and report["artifacts"] == ["text"]
    with pytest.raises(ValueError, match="bytes"):
        check_results(client, job, review["snapshot"], {"text": b"wrong"})

    # Only the environment changes. The consumer object and historical job stay live.
    evolved = (
        PRODUCER.replace(
            "copies: int = 1",
            "copies: int = 2\n    annotate: bool = False\n    note: str | None = None",
        )
        .replace('"plain","short"', '"plain","short","long"')
        .replace('editable=("copies","style")', 'editable=("copies","style","annotate")')
        .replace(
            "    host_spec=",
            """
    input_ports += (InputPort("note","file","note",required=False,
        semantics=InputSemantics("annotation",("txt",),binding="value")),)
    output_ports += (OutputPort("extra","file","extra",required=False,
        semantics=OutputSemantics("auxiliary","txt","artifact")),)
    host_spec=""",
        )
        .replace(
            '{"text":path}', '{"text":path,"extra":path} if self.config.annotate else {"text":path}'
        )
    )
    client.python = sys.executable
    install(tmp_path, 2, evolved)
    (updated,) = discover(json.dumps(client.call("catalog")))
    assert updated["defaults"]["copies"] == 2 and updated["defaults"]["annotate"] is False
    assert client.call("lookup", **request) == {"phase": "submitted", "job": job}
    assert client.request("submit", **dict(request, key="new"))["error"] == "stale_descriptor"
    assert client.call("submit", **request)["job"] == job
    assert client.call("results", job=job)["snapshot"] == review["snapshot"]
    draft["descriptor"] = updated["descriptor_fingerprint"]
    assert client.call("review", **draft)["snapshot"]["settings"]["copies"] == 2
    selected = {**draft["inputs"], "note": ["annotation"]}
    revised = check_review(client, updated, selected, {"style": "long", "annotate": True})
    assert revised["snapshot"]["settings"]["style"] == "long"
    second = client.call(
        "submit", review=revised["review"], fingerprint=revised["fingerprint"], key="updated"
    )["job"]
    for _ in range(20):
        if client.call("status", job=second)["status"] == "COMPLETED":
            break
        time.sleep(0.1)
    check_results(client, second, revised["snapshot"], {"text": data * 2, "extra": data * 2})

    with pytest.raises(ValueError, match="unavailable"):
        check_results(client, second, revised["snapshot"], {"text": data * 2, "extra": None})
    with pytest.raises(ValueError, match="Required"):
        check_results(client, second, revised["snapshot"], {"text": None})
    with pytest.raises(ValueError, match="values changed"):
        check_review(client, updated, selected, {"annotate": 1})
    check_review(client, updated, selected, {"annotate": 1}, normalized={"annotate": True})

    # Removal cannot silently drop a user edit, even after refreshing the descriptor.
    install(tmp_path, 3, PRODUCER)
    assert client.request("review", **draft)["error"] == "stale_descriptor"
    latest = check_descriptor(client, tool["id"])
    draft["descriptor"] = latest["descriptor_fingerprint"]
    assert (
        client.request("review", **draft, settings={"annotate": True})["error"]
        == "unmanaged_setting"
    )
    assert client.call("review", **draft)["snapshot"]["settings"]["copies"] == 1
    check_results(client, job, review["snapshot"], {"text": data})
    (root / "assets" / asset["handle"] / "data.txt").write_bytes(b"changed")
    assert client.request("review", **draft)["error"] == "stale_asset"


def test_required_workbench(tmp_path: Path) -> None:
    from importlib import metadata

    client = Client(
        sys.executable,
        {
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "CADDFORGE_HOST_ROOT": str(tmp_path / "state"),
            "CADD_FORGE_DEV_PLUGINS": "demo:Producer",
            "CADD_FORGE_DEV_GUI_EXTENSIONS": "nonexistent_provider:Broken,demo:Extension",
        },
    )
    (tmp_path / "demo.py").write_text(
        PRODUCER.replace("setup=Capabilities()", "setup=Capabilities(required=('workbench.v1',))")
        + """
from caddforge.gui import GuiToolSpec,GuiFieldGroup

class Extension:
    plugin_id="demo"
    display_name="Demo"
    api_version="v1"
    ui_compat_version="1"
    nav_items=[]
    remote_modules=[]
    tools=(GuiToolSpec("sample/echo","Echo","Example",groups=(GuiFieldGroup("Method",("copies",)),),
                       review_adapter=lambda cfg:{"copies":cfg.copies}),)
"""
    )
    catalog = client.call("catalog")
    tool = next(t for t in catalog["tools"] if t["id"] == "sample/echo")
    if not metadata.entry_points(group="caddforge.host_services", name="workbench.v1"):
        assert tool["workbench_provider"]["status"] == "absent"
        assert "missing:workbench.v1" in tool["blockers"]["setup"]
        assert "setup_blocked" in tool["blockers"]["execution"]
        return
    assert tool["workbench_provider"] == {
        "status": "ready",
        "distribution": "caddforge-gui",
        "version": metadata.version("caddforge-gui"),
    }
    assert tool["workbench"]["groups"][0]["fields"] == ["copies"]
    original = tmp_path / "original.txt"
    original.write_bytes(b"hello")
    data = original.read_bytes()
    asset = client.call(
        "upload",
        data=base64.b64encode(data).decode(),
        suffix=".txt",
        sha256=hashlib.sha256(data).hexdigest(),
    )
    result = client.call(
        "review",
        tool=tool["id"],
        descriptor=tool["descriptor_fingerprint"],
        inputs={"document": [asset["handle"]]},
        settings={"copies": 2},
    )
    original.unlink()
    assert result["snapshot"]["workbench"]["review"] == {"copies": 2}
    invalid = client.request(
        "review",
        tool=tool["id"],
        descriptor=tool["descriptor_fingerprint"],
        inputs={"document": [asset["handle"]]},
        settings={"copies": "invalid"},
    )
    assert invalid["error"] == "validation_failed"
    assert invalid["fields"][0]["loc"] == ["copies"]
    job = client.call(
        "submit", review=result["review"], fingerprint=result["fingerprint"], key="workbench"
    )["job"]
    for _ in range(20):
        status = client.call("status", job=job)["status"]
        if status not in ("PENDING", "RUNNING"):
            break
        time.sleep(0.1)
    assert status == "COMPLETED"
    output = client.call("results", job=job)["rows"][-1]["asset"]
    assert base64.b64decode(client.call("download", handle=output["handle"])["data"]) == data * 2


def test_cancel_and_lost_acknowledgement(tmp_path: Path) -> None:
    root = tmp_path / "state"
    client = Client(
        sys.executable,
        {
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "CADDFORGE_HOST_ROOT": str(root),
            "CADD_FORGE_DEV_PLUGINS": "pause:Producer",
        },
    )
    (tmp_path / "pause.py").write_text(PRODUCER.replace("time.sleep(0.5)", "time.sleep(20)"))
    (tool,) = discover(json.dumps(client.call("catalog")))
    asset = client.call("upload", data="", sha256=hashlib.sha256(b"").hexdigest(), suffix=".txt")
    draft = {
        "tool": tool["id"],
        "descriptor": tool["descriptor_fingerprint"],
        "inputs": {"document": [asset["handle"]]},
    }
    review = client.call("review", **draft)
    request = {"review": review["review"], "fingerprint": review["fingerprint"], "key": "retry"}
    assert "lookup" in client.call("hello", protocol=[1, 0])["capabilities"]
    assert client.request("lookup", key="retry")["error"] == "invalid_submission"
    assert client.request("lookup", **dict(request, review="bad"))["error"] == "invalid_handle"
    assert (
        client.request("lookup", **dict(request, fingerprint="bad"))["error"]
        == "invalid_submission"
    )
    assert client.call("lookup", **request) == {"phase": "unobserved"}
    assert not (root / "intents").exists() and not (root / "runs").exists()
    job = client.call("submit", **request)["job"]
    try:
        (intent,) = (root / "intents").glob("*/intent.json")
        from caddforge.core.execution_state import submission_lock

        original = intent.read_bytes()
        assert client.call("lookup", **request) == {"job": job, "phase": "submitted"}
        assert (
            client.request("lookup", **dict(request, fingerprint="wrong"))["error"]
            == "key_conflict"
        )
        with submission_lock(intent.parent):
            assert client.request("lookup", **request)["error"] == "submission_uncertain"
        assert intent.read_bytes() == original
        record = json.loads(intent.read_text())
        record["phase"] = "prepared"
        intent.write_text(json.dumps(record))
        assert client.call("lookup", **request) == {"job": job, "phase": "prepared"}
        assert client.call("submit", **request) == {"job": job, "phase": "prepared"}
        assert client.request("results", job=job)["error"] == "no_committed_result"
        del record["job_id"]
        intent.write_text(json.dumps(record))
        assert client.request("submit", **request)["error"] == "submission_uncertain"
        assert client.request("lookup", **request)["error"] == "submission_uncertain"
        intent.write_bytes(original)
        assert len(list(root.glob("runs/*/*/metadata.json"))) == 1
    finally:
        assert client.call("cancel", job=job)["status"] == "CANCELLED"
    assert client.call("status", job=job)["status"] == "CANCELLED"
    assert client.call("lookup", **request)["job"] == job
    info = tmp_path / "changed-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: changed\nVersion: 1\n")
    assert client.request("submit", **dict(request, key="another"))["error"] == "stale_review"


def test_launch_failure_and_code_replacement(tmp_path: Path) -> None:
    root = tmp_path / "state"
    client = Client(
        sys.executable,
        {
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "CADDFORGE_HOST_ROOT": str(root),
            "CADD_FORGE_DEV_PLUGINS": "failure:Producer",
        },
    )
    module = tmp_path / "failure.py"
    module.write_text(
        PRODUCER
        + """
import subprocess
def failed(*args,**kwargs):
    raise OSError("test failure before launch")
subprocess.Popen=failed
"""
    )
    (tool,) = discover(json.dumps(client.call("catalog")))
    asset = client.call("upload", data="", sha256=hashlib.sha256(b"").hexdigest(), suffix=".txt")
    draft = {
        "tool": tool["id"],
        "descriptor": tool["descriptor_fingerprint"],
        "inputs": {"document": [asset["handle"]]},
    }
    review = client.call("review", **draft)
    request = {"review": review["review"], "fingerprint": review["fingerprint"], "key": "failure"}
    answer = client.call("submit", **request)
    assert answer["phase"] == "preparation_failed"
    assert client.call("status", job=answer["job"])["status"] == "FAILED"
    assert client.call("submit", **request) == answer
    module.write_text(PRODUCER)
    assert client.request("submit", **dict(request, key="new"))["error"] == "stale_review"


def test_order_and_persistence_boundary(tmp_path: Path) -> None:
    root = tmp_path / "state"
    module = tmp_path / "ordered.py"
    client = Client(
        sys.executable,
        {
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "CADDFORGE_HOST_ROOT": str(root),
            "CADD_FORGE_DEV_PLUGINS": "ordered:Producer",
        },
    )
    module.write_text(
        PRODUCER
        + """
from caddforge.host import Cardinality
from pydantic import model_validator
class Ordered(Config):
    source: list[Path]
    @model_validator(mode="after")
    def reverse(self):
        self.source.reverse()
        return self
Producer.config_cls=Ordered
Producer.input_ports=(InputPort("document","file","source",semantics=InputSemantics("text",("txt",),
    binding="files",ordered=True,items=Cardinality(1,None))),)
"""
    )
    after_source = module.read_text()
    (tool,) = discover(json.dumps(client.call("catalog")))
    handles = [
        client.call("upload", data="", sha256=hashlib.sha256(b"").hexdigest(), suffix=".txt")[
            "handle"
        ]
        for _ in range(2)
    ]
    draft = {
        "tool": tool["id"],
        "descriptor": tool["descriptor_fingerprint"],
        "inputs": {"document": handles},
    }
    assert client.request("review", **draft)["error"] == "changed_input_binding"
    before_source = (
        after_source.replace("import model_validator", "import field_validator")
        .replace('@model_validator(mode="after")', '@field_validator("source",mode="before")')
        .replace("def reverse(self):", "def reverse(cls,self):")
        .replace("self.source.reverse()", "self.reverse()")
    )
    module.write_text(before_source)
    assert client.request("review", **draft)["error"] == "changed_input_binding"
    module.write_text(
        PRODUCER
        + """
from caddforge.core.job import Job
original=Job.save_metadata
def interrupt(self,path):
    if self.metadata.get("host_review"):
        raise KeyboardInterrupt
    return original(self,path)
Job.save_metadata=interrupt
"""
    )
    (tool,) = discover(json.dumps(client.call("catalog")))
    review = client.call(
        "review",
        tool=tool["id"],
        descriptor=tool["descriptor_fingerprint"],
        inputs={"document": handles[:1]},
    )
    request = {
        "key": "interrupted",
        "review": review["review"],
        "fingerprint": review["fingerprint"],
    }
    import subprocess

    import pytest

    with pytest.raises(subprocess.CalledProcessError):
        client.call("submit", **request)
    assert client.request("submit", **request)["error"] == "submission_uncertain"


def test_contended_attempt_preserves_committed_result(tmp_path: Path) -> None:
    import pytest

    from caddforge.core import Job, JobStatus, LocalBackend, Result
    from caddforge.core.execution import load_result_for_job
    from caddforge.core.execution_state import (
        ExecutionUncertainError,
        begin_attempt,
        submission_lock,
    )
    from caddforge.core.lifecycle import persist_result

    registry = tmp_path / "registry.sqlite"
    job = Job("original", "echo", run_directory=tmp_path / "run")
    job.run_directory.mkdir()
    begin_attempt(job)
    persist_result(
        job,
        Result(job.id, job.tool_name, JobStatus.COMPLETED, {"count": 3}),
        registry_path=registry,
    )
    with (
        submission_lock(job.run_directory, lock_name=".maintenance.lock"),
        pytest.raises(ExecutionUncertainError),
    ):
        LocalBackend(async_mode=True, registry_path=registry).submit(job, print)
    result = load_result_for_job(job)
    assert result.status == JobStatus.COMPLETED and result.metrics == {"count": 3}


def test_inline_record_validation(tmp_path: Path) -> None:
    client = Client(
        sys.executable,
        {
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "CADDFORGE_HOST_ROOT": str(tmp_path / "state"),
            "CADD_FORGE_DEV_PLUGINS": "items:Producer",
        },
    )
    (tmp_path / "items.py").write_text(
        PRODUCER
        + """
from caddforge.host import Cardinality
class Inline(Config):
    source: list[str]
Producer.config_cls=Inline
Producer.host_input_ports=(InputPort("texts","text","source",
    semantics=InputSemantics("text",("txt",),binding="values",ordered=True,items=Cardinality(1,None))),)
def inspect(self,name,value,index,settings):
    if not value:
        raise ValueError("Unsafe internal detail")
    return Item(format="txt",records=(str(index),))
Producer.inspect_host_input=inspect
"""
    )
    (tool,) = discover(json.dumps(client.call("catalog")))
    draft = {
        "tool": tool["id"],
        "descriptor": tool["descriptor_fingerprint"],
        "inputs": {"texts": ["a", "", "c"]},
    }
    response = client.request("validate", **draft)
    assert response["fields"] == [{"loc": ["inputs", "texts", 1], "type": "invalid_record"}]
    assert "internal" not in json.dumps(response)
    draft["inputs"]["texts"][1] = "b"
    assert [v["value"] for v in client.call("prepare", **draft)["inputs"]["texts"]] == [
        "a",
        "b",
        "c",
    ]


def test_silent_default_is_not_a_valid_review(monkeypatch: pytest.MonkeyPatch) -> None:
    client = Client(sys.executable, {})
    tool = {"id": "fixture", "descriptor_fingerprint": "version"}
    snapshot = {"descriptor": tool, "inputs": {}, "settings": {"style": "plain"}}

    def call(method: str, **params: object) -> dict[str, object]:
        if method == "validate":
            return {**snapshot, "valid": True}
        return {"snapshot": snapshot}

    monkeypatch.setattr(client, "call", call)
    with pytest.raises(ValueError, match="values changed"):
        check_review(client, tool, {}, {"style": "long"})


def test_explicit_optional_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    client = Client(sys.executable, {})
    snapshot = {
        "descriptor": {
            "protocol": [1, 0],
            "id": "fixture",
            "outputs": [{"required": False, "result_path_key": "folder"}],
        }
    }

    def call(method: str, **params: object) -> dict[str, object]:
        return {
            "snapshot": snapshot,
            "status": "COMPLETED",
            "total": 1,
            "rows": [{"kind": "artifact", "name": "folder", "available": False}],
        }

    monkeypatch.setattr(client, "call", call)
    assert check_results(client, "job", snapshot, {"folder": None})["unavailable"] == ["folder"]
    with pytest.raises(ValueError, match="unavailable"):
        check_results(client, "job", snapshot, {})


@pytest.mark.parametrize(
    "failure", ["load_failed", "description_failed", "ambiguous", "invalid_provider"]
)
def test_optional_workbench_failure(tmp_path: Path, failure: str) -> None:
    """A producer can still review basic inputs after optional service failure."""
    from importlib import metadata

    client = Client(
        sys.executable,
        {
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "CADDFORGE_HOST_ROOT": str(tmp_path / "state"),
            "CADD_FORGE_DEV_PLUGINS": "demo:Producer",
        },
    )
    (tmp_path / "demo.py").write_text(
        PRODUCER.replace("setup=Capabilities()", "setup=Capabilities(optional=('workbench.v1',))")
        + """
def invalid(*args): return object()
class Broken:
    def __init__(self,*args): pass
    def describe(self): raise SystemExit("/private/secret")
    def validate(self,*args): raise AssertionError
    def prepared(self,*args): raise AssertionError
"""
    )
    entry = {"load_failed": "demo:Missing", "invalid_provider": "demo:invalid"}.get(
        failure, "demo:Broken"
    )
    info = tmp_path / "service-7.2.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: service\nVersion: 7.2\n")
    (info / "entry_points.txt").write_text(
        "[caddforge.host_services]\n"
        + (f"workbench.v1 = {entry}\n" * (2 if failure == "ambiguous" else 1))
    )
    tool = check_descriptor(client, "sample/echo")
    assert "workbench" not in tool
    assert not tool["blockers"]["execution"]
    if (
        metadata.entry_points(group="caddforge.host_services", name="workbench.v1")
        or failure == "ambiguous"
    ):
        assert tool["workbench_provider"]["status"] == "ambiguous"
    else:
        assert tool["workbench_provider"] == {
            "status": failure,
            "distribution": "service",
            "version": "7.2",
        }
    data = b"example"
    handle = client.call(
        "upload",
        suffix=".txt",
        data=base64.b64encode(data).decode(),
        sha256=hashlib.sha256(data).hexdigest(),
    )["handle"]
    check_review(client, tool, {"document": [handle]}, {"copies": 2})


def test_falsey_required_provider(tmp_path: Path) -> None:
    """An empty provider instance must still validate and prepare reviewed data."""
    client = Client(
        sys.executable,
        {
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "CADD_FORGE_DEV_PLUGINS": "demo:Producer",
            "CADDFORGE_HOST_ROOT": str(tmp_path / "state"),
        },
    )
    (tmp_path / "demo.py").write_text(
        PRODUCER.replace("setup=Capabilities()", "setup=Capabilities(required=('workbench.v1',))")
        + """
from caddforge.host import services
class Service:
    def __init__(self,root,tool): self.root=root
    def __len__(self): return 0
    def describe(self):
        if (self.root/"big").exists(): return {"large":"a"*(1024**2)}
        return {"example":True}
    def validate(self,values):
        return Config.model_validate(values),{"validated":True}
    def prepared(self,config,job,review):
        assert review["validated"]
        (self.root/"prepared").touch()
class Entry:
    dist=type("Dist",(),{"name":"test-service","version":"1"})
    def load(self): return Service
services.metadata=type("Discovery",(),{"entry_points":staticmethod(lambda **kw:[Entry()])})
"""
    )
    tool = check_descriptor(client, "sample/echo")
    handle = client.call("upload", suffix=".txt", data="", sha256=hashlib.sha256(b"").hexdigest())[
        "handle"
    ]
    review = check_review(client, tool, {"document": [handle]}, {"copies": 2})
    assert review["snapshot"]["workbench"] == {"validated": True}
    job = client.call(
        "submit", key="required", review=review["review"], fingerprint=review["fingerprint"]
    )["job"]
    assert (tmp_path / "state" / "prepared").exists()
    for _ in range(30):
        if client.call("status", job=job)["status"] == "COMPLETED":
            break
        time.sleep(0.1)
    else:
        pytest.fail("Provider job did not finish")
    (tmp_path / "state" / "big").touch()
    blocked = next(t for t in client.call("catalog")["tools"] if t["id"] == "sample/echo")
    assert blocked["workbench_provider"]["status"] == "description_failed"
    assert "missing:workbench.v1" in blocked["blockers"]["setup"]


@pytest.mark.parametrize("rewrite, omit", [(False, False), (True, False), (False, True)])
def test_scalar_selector(tmp_path: Path, rewrite: bool, omit: bool) -> None:
    """A reviewed file cannot be silently replaced during nested validation."""
    module = (
        PRODUCER.replace(
            "class Config(BaseConfig):\n    source: Path",
            """from pydantic import BaseModel, model_validator
class Source(BaseModel):
    path: Path
    @model_validator(mode="after")
    def normalize(self):
        if REWRITE:
            self.path = Path("other.txt")
        return self
class Config(BaseConfig):
    source: Source""".replace("REWRITE", repr(rewrite)),
        )
        .replace("self.config.source.read_bytes()", "self.config.source.path.read_bytes()")
        .replace(
            'semantics=InputSemantics("text",("txt",))',
            'runtime_selector="source.path",semantics=InputSemantics("text",("txt",),binding="selector")',
        )
    )
    if omit:
        module = (
            module.replace("source: Source", "source: Source | None = None")
            .replace(
                'runtime_selector="source.path"', 'required=False, runtime_selector="source.path"'
            )
            .replace(
                "self.config.source.path.read_bytes()",
                '(b"absent" if self.config.source is None else self.config.source.path.read_bytes())',
            )
        )
    (tmp_path / "demo.py").write_text(module)
    client = Client(
        sys.executable,
        dict(
            os.environ,
            PYTHONPATH=str(tmp_path),
            CADDFORGE_HOST_ROOT=str(tmp_path / "state"),
            CADD_FORGE_DEV_PLUGINS="demo:Producer",
        ),
    )
    tool = check_descriptor(client, "sample/echo")
    data = b"hello"
    handle = client.call(
        "upload",
        suffix=".txt",
        data=base64.b64encode(data).decode(),
        sha256=hashlib.sha256(data).hexdigest(),
    )["handle"]
    params = dict(tool=tool["id"], descriptor=tool["descriptor_fingerprint"])
    assert client.request("review", **params, inputs={"document": [handle, handle]})["error"]
    assert client.request("review", **params, settings={"source": {"path": "untrusted"}})["error"]
    inputs = {} if omit else {"document": [handle]}
    if rewrite:
        assert client.request("review", **params, inputs=inputs)["error"] == "changed_input_binding"
        return
    review = check_review(client, tool, inputs, {})
    job = client.call(
        "submit", key="nested", review=review["review"], fingerprint=review["fingerprint"]
    )["job"]
    for _ in range(20):
        if client.call("status", job=job)["status"] == "COMPLETED":
            break
        time.sleep(0.25)
    check_results(client, job, review["snapshot"], {"text": b"absent" if omit else data})


def test_local_dependency_unless_reviewed_input(tmp_path: Path) -> None:
    client = Client(
        sys.executable,
        {
            **os.environ,
            "PYTHONPATH": str(tmp_path / "installed"),
            "CADDFORGE_HOST_ROOT": str(tmp_path / "workspace"),
            "CADD_FORGE_DEV_PLUGINS": "",
        },
    )
    source = "from caddforge.host import Requirement\n" + PRODUCER.replace(
        "source: Path", "source: Path | None = None"
    ).replace('source",semantics=', 'source",required=False,semantics=').replace(
        "local=()",
        'local=(Requirement(kind="package",name="absent-preparer-xyz",required=False,required_without_input="document",remedy="Provide a document"),)',
    )
    install(tmp_path, 1, source)
    tool = check_descriptor(client, "sample/echo")
    draft = {"tool": tool["id"], "descriptor": tool["descriptor_fingerprint"]}
    assert client.call("validate", **draft)["valid"]
    assert client.request("review", **draft)["error"] == "local_not_ready"
    assert client.request("review", **draft, inputs={"document": []})["error"] == "invalid_binding"
    asset = client.call(
        "upload", data="YQ==", suffix=".txt", sha256=hashlib.sha256(b"a").hexdigest()
    )
    snapshot = check_review(client, tool, {"document": [asset["handle"]]}, {})["snapshot"]
    assert snapshot["readiness"]["local"]["checks"][0]["status"] == "missing"
