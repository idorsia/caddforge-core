"""Optional evidence cannot block scientific execution."""
import sys

from caddforge.core.engine_qualification import cached_probe, source_fingerprint


def test_probe_cache_uses_source_contents_and_only_success(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    source = tmp_path / "engine.py"
    source.write_text("first")
    fingerprint = source_fingerprint([source], {"engine": "dev"})
    command = [sys.executable, "-c", 'print(\'CADDFORGE_PROBE={"status":"passed"}\')']
    assert cached_probe(fingerprint, command)["status"] == "passed"
    assert cached_probe(fingerprint, ["missing-command"])["cached"]
    source.write_text("other")
    other = source_fingerprint([source], {"engine": "dev"})
    assert fingerprint != other
    assert cached_probe(other, ["missing-command"])["status"] == "inconclusive"
    assert cached_probe(other, command)["status"] == "passed"


def test_probe_failure_timeout_and_corrupt_cache_are_optional(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    slow = [sys.executable, "-c", "import time; time.sleep(60)"]
    assert cached_probe("slow", slow, timeout=.05)["status"] == "inconclusive"
    incompatible = [sys.executable, "-c", 'print(\'CADDFORGE_PROBE={"status":"incompatible"}\')']
    assert cached_probe("bad", incompatible)["status"] == "incompatible"
    destination = tmp_path / "caddforge/engine-qualification/bad.json"
    destination.write_text("broken")
    assert cached_probe("bad", incompatible)["status"] == "incompatible"


def test_probe_lock_contention_falls_back_without_wait(tmp_path, monkeypatch):
    import fcntl
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    root = tmp_path / "caddforge/engine-qualification"
    root.mkdir(parents=True)
    with (root / "busy.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert cached_probe("busy", ["must-not-execute"])["status"] == "inconclusive"
