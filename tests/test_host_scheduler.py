"""A simulated login node runs the actual generated script and installed worker."""

import base64
import hashlib
import json
import os
import platform
import sys
import tarfile
import subprocess
from pathlib import Path
from importlib.metadata import version
import pytest
from test_host_jobs import PRODUCER
from host_v1.distribution import install
from host_v1.client import Client, discover

SCHEDULER = r"""#!/bin/bash
set -eu
cd "$SIM"
[[ ! -e outage ]] || exit 1
case "${0##*/}" in
sbatch)
  n=$((10000+$(ls *.args 2>/dev/null|wc -l)))
  echo "$@" > "$n.args"
  echo PENDING > "$n.state"
  for arg; do
    case "$arg" in
      --job-name=*) echo "$n|${arg#*=}" > "$n.name";;
    esac
  done
  echo "$arg" > "$n.script"
  if [[ -e auto ]]; then
    "$SIM/launch" "$n" </dev/null >"$n.run" 2>&1 &
  fi
  [[ -e lost ]] || echo "$n";;
launch)
  n=$1
  export SLURM_JOB_ID="$n"
  script=$(cat "$n.script")
  echo RUNNING > "$n.state"
  if bash "$script" >"$(dirname "$script")/stdout.log" 2>"$(dirname "$script")/stderr.log"; then
    echo COMPLETED > "$n.state"
  else
    echo FAILED > "$n.state"
    cat "$(dirname "$script")/stderr.log" >&2
    exit 1
  fi;;
sacct|squeue)
  case "$*" in
    *JobName*|*%j*) cat *.name;;
    *) for arg; do if [[ -f "$arg.state" ]]; then cat "$arg.state"; fi; done;;
  esac;;
scancel) echo CANCELLED > "$1.state";;
esac
"""


@pytest.fixture
def site(tmp_path: Path):
    root = tmp_path / "workspace"
    root.mkdir(mode=0o700)
    install(
        tmp_path,
        1,
        PRODUCER.replace(
            "time.sleep(0.5)", "time.sleep(2 if self.config.copies==3 else .5)"
        ).replace("local=()", "local=(),allocated=()"),
    )
    for cmd in ("sbatch", "squeue", "sacct", "scancel", "launch"):
        path = tmp_path / cmd
        path.write_text(SCHEDULER)
        path.chmod(0o700)
    env = tmp_path / "env"
    (env / "bin").mkdir(parents=True)
    (env / "bin/python").write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    (env / "bin/python").chmod(0o700)
    (env / "conda-meta").mkdir()
    for name, v in (
        ("python", platform.python_version()),
        ("caddforge-core", version("caddforge-core")),
        ("example-producer", "1"),
    ):
        (env / "conda-meta" / f"{name}.json").write_text(
            json.dumps(dict(name=name, version=v, subdir="linux-64"))
        )
    pack = tmp_path / "test.tar.gz"
    with tarfile.open(pack, "w:gz") as tar:
        tar.add(env, arcname=".")
    profile = dict(
        archive=str(pack),
        sha256=hashlib.sha256(pack.read_bytes()).hexdigest(),
        minutes=20,
        cpus=2,
        partition="test",
        account="lab",
        memory_mb=256,
        cache_dir=str(tmp_path / "cache"),
    )
    (root / "profiles.json").write_text(json.dumps({"test": profile}))
    client = Client(
        sys.executable,
        {
            **os.environ,
            "SIM": str(tmp_path),
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "PYTHONPATH": str(tmp_path / "installed"),
            "CADDFORGE_HOST_ROOT": str(root),
            "CADD_FORGE_DEV_PLUGINS": "",
        },
    )
    tool = next(t for t in discover(json.dumps(client.call("catalog"))) if t["id"] == "sample/echo")
    asset = client.call(
        "upload",
        data=base64.b64encode(b"hello").decode(),
        suffix=".txt",
        sha256=hashlib.sha256(b"hello").hexdigest(),
    )
    draft = dict(
        tool=tool["id"],
        descriptor=tool["descriptor_fingerprint"],
        inputs={"document": [asset["handle"]]},
        compute=dict(backend="slurm", profile="test"),
    )
    return client, draft


def test_scheduler(tmp_path, site):
    c, draft = site
    assert c.call("readiness", target="login")["status"] == "ready"
    assert "error" in c.request(
        "review", **dict(draft, compute={**draft["compute"], "command": "bad"})
    )
    review = c.call("review", **draft)
    req = dict(review=review["review"], fingerprint=review["fingerprint"], key="once")
    (tmp_path / "lost").touch()
    assert c.request("submit", **req)["error"] == "submission_uncertain"
    (tmp_path / "outage").touch()
    assert c.call("lookup", **req)["uncertain"]
    (tmp_path / "outage").unlink()
    ack = c.call("lookup", **req)
    assert ack["scheduler_id"] == "10000"
    job = ack["job"]
    assert c.call("submit", **req)["job"] == job
    assert len(list(tmp_path.glob("*.args"))) == 1
    assert "--partition=test" in (tmp_path / "10000.args").read_text()
    (tmp_path / "lost").unlink()
    for i, outcome in enumerate(("installed", "reused")):
        if i:
            job = c.call("submit", **dict(req, key="second"))["job"]
        subprocess.run(["launch", str(10000 + i)], env=c.env, check=True, timeout=40)
        status = c.call("status", job=job)
        assert status["worker"]["cache"] == outcome
        assert status["status"] == "COMPLETED" and status["pin"] == "retirable"
        logs = c.call("logs", job=job)
        assert "working" in logs["text"]
        script = Path((tmp_path / f"{10000 + i}.script").read_text().strip())
        script.with_name("stdout.log").write_text("new")
        assert c.call("logs", job=job, cursor=logs["cursor"])["rotated"]
        handle = c.call("results", job=job)["rows"][-1]["asset"]["handle"]
        assert base64.b64decode(c.call("download", handle=handle)["data"]) == b"hello"
    queued = c.call("submit", **dict(req, key="third"))["job"]
    assert c.call("cancel", job=queued)["status"] == "CANCELLED"
    c.call("submit", **dict(req, key="fourth"))
    pin = next((tmp_path / "workspace/packs").glob("*/*.gz"))
    pin.write_bytes(b"changed")
    assert subprocess.run(["launch", "10003"], env=c.env).returncode != 0
    assert "error" in c.request("review", **draft)


@pytest.mark.parametrize("scheduler", [False, True])
def test_graph(site, tmp_path, scheduler):
    import time

    c, draft = site
    compute = draft.pop("compute") if scheduler else "local"
    draft.pop("compute", None)
    (tmp_path / "auto").touch()
    stage = dict(**draft, id="a", outputs=["reply"])
    branches = [
        dict(stage, id=name, inputs={}, links={"document": "a.reply"}, settings={"copies": n})
        for n, name in enumerate(("b", "c"), 2)
    ]
    graph = dict(version=1, stages=[stage, *branches], compute=compute)
    assert "error" in c.request("review", graph=dict(graph, stages=[dict(stage, id="../bad")]))
    review = c.call("review", graph=graph)
    req = dict(review=review["review"], fingerprint=review["fingerprint"], key="graph")
    job = c.call("submit", **req)["job"]
    assert c.call("lookup", **req)["job"] == job
    for i in range(35):
        status = c.call("status", job=job)
        if status["status"] not in ("RUNNING", "PENDING"):
            break
        time.sleep(0.4)
    assert status["status"] == "COMPLETED", status
    assert status["child_count"] == 3
    for n, row in enumerate(c.call("pipeline.results", job=job)["rows"], 1):
        assert (
            base64.b64decode(c.call("download", handle=row["outputs"]["reply"]["handle"])["data"])
            == b"hello" * n
        )


def test_pipeline_resume(site, tmp_path):
    import time

    c, draft = site
    draft.pop("compute")
    stage = dict(**draft, id="a", outputs=["reply"])
    graph = dict(
        version=1,
        stages=[
            stage,
            dict(stage, id="b", settings={"copies": 3}, inputs={}, links={"document": "a.reply"}),
        ],
    )
    review = c.call("review", graph=graph)
    job = c.call("submit", key="stop", review=review["review"], fingerprint=review["fingerprint"])[
        "job"
    ]
    for _ in range(20):
        stages = c.call("results", job=job)["rows"]
        if stages[0]["phase"] == "completed":
            break
        time.sleep(0.15)
    assert stages[0]["phase"] == "completed"
    c.call("cancel", job=job)
    for _ in range(10):
        plan = c.call("pipeline.plan_resume", job=job)
        if plan["eligible"]:
            break
        time.sleep(0.3)
    assert plan["eligible"], plan
    req = dict(job=job, key="retry", fingerprint=plan["fingerprint"])
    assert c.call("pipeline.resume", **req)["job"] == job
    assert c.call("pipeline.resume", **req)["job"] == job
    for _ in range(25):
        if c.call("status", job=job)["status"] == "COMPLETED":
            break
        time.sleep(0.3)
    result = c.call("results", job=job)["rows"]
    assert result[0]["job"] == stages[0]["job"]
    assert result[1]["phase"] == "completed"
