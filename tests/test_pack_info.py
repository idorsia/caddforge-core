"""Archive evidence, including interrupted and concurrent publications."""

from __future__ import annotations

import fcntl
import hashlib
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Event

import pytest
from typer.testing import CliRunner

from caddforge.cli.main import app
from caddforge.core import env_pack
from caddforge.core.pack_info import inspect_env_pack


def _pack(path: Path, version: str = "3.12", *, other: str = "linux-64") -> str:
    with tarfile.open(path, "w:gz") as stream:
        for name, value in {
            "conda-meta/mutex.json": '{"name":"_libgcc_mutex","version":"0.1"}',
            "lib/python3.12/site-packages/python-9.dist-info/METADATA": "Name: python\nVersion: 9\n",
            "conda-meta/python.json": json.dumps(
                {
                    "name": "python",
                    "version": version,
                    "subdir": "linux-64",
                    "url": "https://user:secret@example.org",
                    "prefix": "/home/private",
                }
            ),
            "conda-meta/engine.json": json.dumps(
                {"name": "engine", "version": "1.0", "subdir": other}
            ),
            "lib/python3.12/site-packages/demo-2.dist-info/METADATA": "Name: Demo\nVersion: 2\nAuthor: secret\n",
        }.items():
            info = tarfile.TarInfo(name)
            info.size = len(value.encode())
            stream.addfile(info, BytesIO(value.encode()))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_selected_archive(tmp_path: Path) -> None:
    path = tmp_path / "secret.tar.gz"
    digest = _pack(path)
    args = ["inspect-env", str(path), "--package", "demo", "--package", "engine"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0
    assert json.loads(result.stdout) == {
        "schema": 1,
        "sha256": digest,
        "sidecar_verified": False,
        "platform": "linux",
        "architecture": "x86_64",
        "packages": {"python": "3.12", "engine": "1.0", "demo": "2", "caddforge-core": None},
    }
    env_pack.sidecar_path_for(path).write_text(digest)
    _pack(path, "3.10")
    assert CliRunner().invoke(app, args).exit_code == 1
    with pytest.raises(ValueError, match="checksum"):
        inspect_env_pack(path)
    env_pack.sidecar_path_for(path).unlink()
    _pack(path, other="osx-arm64")
    with pytest.raises(ValueError, match="platform"):
        inspect_env_pack(path)
    _pack(path, "/home/private")
    with pytest.raises(ValueError, match="version"):
        inspect_env_pack(path)


def test_reader_waits_for_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "environment.tar.gz"
    sidecar = env_pack.sidecar_path_for(path)
    sidecar.write_text(_pack(path))
    started = Event()
    original = fcntl.flock

    def observe(fd: int, operation: int) -> None:
        if operation == fcntl.LOCK_SH:
            started.set()
        original(fd, operation)

    monkeypatch.setattr(fcntl, "flock", observe)
    with ThreadPoolExecutor() as pool:
        with env_pack.packaging_lock_path_for(path).open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            digest = _pack(path, "3.10")
            reader = pool.submit(inspect_env_pack, path)
            assert started.wait(5) and not reader.done()
            sidecar.write_text(digest)
        result = reader.result(timeout=5)
    assert result["sha256"] == digest and result["sidecar_verified"]
    assert result["packages"] == {"python": "3.10", "caddforge-core": None}


def test_interpreter_mismatch_and_gzip_integrity(tmp_path: Path) -> None:
    path = tmp_path / "environment.tar.gz"
    _pack(path, "3.10")
    with pytest.raises(ValueError, match="Python"):
        inspect_env_pack(path, ["demo"])
    data = path.read_bytes()
    for broken in (data[:-8], data[:-8] + bytes(8)):
        path.write_bytes(broken)
        env_pack.sidecar_path_for(path).write_text(hashlib.sha256(broken).hexdigest())
        assert CliRunner().invoke(app, ["inspect-env", str(path)]).exit_code == 1
