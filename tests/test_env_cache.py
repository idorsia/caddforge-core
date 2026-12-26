"""Node-local acquisition of verified conda-pack environments."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tarfile
import threading
from pathlib import Path

import pytest

from caddforge.core.backends.slurm import SlurmBackend
from caddforge.core.env_cache import (
    COMPLETE_MARKER,
    EnvironmentPackError,
    default_environment_cache_root,
    environment_cache_key,
    packed_environment,
)


def _make_pack(
    tmp_path: Path, name: str = "engine.tar.gz", *, sidecar: bool = True, marker: str = "engine environment\n"
) -> Path:
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    python = prefix / "bin" / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    (prefix / "marker.txt").write_text(marker)
    archive = tmp_path / name
    with tarfile.open(archive, "w:gz") as handle:
        for path in sorted(prefix.rglob("*")):
            handle.add(path, arcname=str(path.relative_to(prefix)), recursive=False)
    if sidecar:
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        Path(f"{archive}.sha256").write_text(f"{digest}  {archive.name}\n")
    return archive


def test_installs_verifies_and_reuses(tmp_path):
    pack = _make_pack(tmp_path)
    cache = tmp_path / "cache"
    with packed_environment(pack, cache) as environment:
        assert environment.python.exists()
        assert (environment.root / "marker.txt").read_text() == "engine environment\n"
        assert (environment.root / COMPLETE_MARKER).read_text().strip() == environment.sha256
        output = subprocess.run(
            [str(environment.python), "-c", "print('ok')"], capture_output=True, text=True, check=True
        )
        assert output.stdout.strip() == "ok"
        first_root = environment.root
    (first_root / "reused.txt").write_text("kept")
    with packed_environment(pack, cache) as again:
        assert again.root == first_root
        assert (again.root / "reused.txt").exists()
    assert not any((cache / "staging").iterdir())


def test_missing_sidecar_names_pack_env(tmp_path):
    pack = _make_pack(tmp_path, sidecar=False)
    with pytest.raises(EnvironmentPackError, match="caddforge pack-env"), packed_environment(
        pack, tmp_path / "cache"
    ):
        pass


def test_checksum_mismatch_installs_nothing(tmp_path):
    pack = _make_pack(tmp_path)
    Path(f"{pack}.sha256").write_text(f"{'0' * 64}  {pack.name}\n")
    cache = tmp_path / "cache"
    with pytest.raises(EnvironmentPackError, match="does not match its sidecar"), packed_environment(
        pack, cache
    ):
        pass
    assert not any((cache / "environments").iterdir())
    assert not any((cache / "staging").iterdir())


def test_incomplete_entry_is_reinstalled(tmp_path):
    pack = _make_pack(tmp_path)
    cache = tmp_path / "cache"
    with packed_environment(pack, cache) as environment:
        root = environment.root
    (root / COMPLETE_MARKER).write_text("stale\n")
    (root / "leftover.txt").write_text("partial")
    with packed_environment(pack, cache) as environment:
        assert not (environment.root / "leftover.txt").exists()
        assert (environment.root / COMPLETE_MARKER).read_text().strip() == environment.sha256


def test_concurrent_acquisition_installs_once(tmp_path, monkeypatch):
    from caddforge.core import env_cache

    pack = _make_pack(tmp_path)
    cache = tmp_path / "cache"
    installs = []
    original = env_cache._install

    def counting(*args, **kwargs):
        installs.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(env_cache, "_install", counting)
    roots, errors = [], []

    def acquire():
        try:
            with packed_environment(pack, cache) as environment:
                roots.append(environment.root)
        except Exception as error:  # noqa: BLE001 - surfaced through the assertion
            errors.append(error)

    threads = [threading.Thread(target=acquire) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert len(set(roots)) == 1
    assert len(installs) == 1


def test_cache_key_and_root_match_worker_cache(tmp_path, monkeypatch):
    assert SlurmBackend._build_env_cache_key("a b.tar.gz", "f" * 64) == environment_cache_key(
        "a b.tar.gz", "f" * 64
    )
    monkeypatch.setenv("USER", "tester")
    scratch = tmp_path / "scratch" / "slurm_tester_42"
    assert default_environment_cache_root(scratch) == (
        tmp_path / "scratch" / "caddforge_environments" / "tester"
    )


def test_default_root_falls_back_when_shared_parent_is_foreign(tmp_path, monkeypatch):
    monkeypatch.setenv("USER", "tester")
    base = tmp_path / "scratch"
    scratch = base / "slurm_tester_42"
    shared = base / "caddforge_environments"
    shared.mkdir(parents=True)
    shared.parent.chmod(0o700)
    shared.chmod(0o555)  # created by another user without write access
    try:
        if os.access(shared, os.W_OK):
            pytest.skip("permissions are not enforced for this user")
        fallback = base / "tester" / "caddforge_environments"
        assert default_environment_cache_root(scratch) == fallback
        fallback.chmod(0o555)
        assert default_environment_cache_root(scratch) == scratch / "caddforge_environments"
    finally:
        shared.chmod(0o755)
        if (base / "tester" / "caddforge_environments").exists():
            (base / "tester" / "caddforge_environments").chmod(0o755)


def test_reviewed_digest_rejects_replaced_pack(tmp_path):
    pack = _make_pack(tmp_path)
    reviewed = Path(f"{pack}.sha256").read_text().split()[0]
    with packed_environment(pack, tmp_path / "cache", expected_sha256=reviewed) as environment:
        assert environment.sha256 == reviewed
    replacement = tmp_path / "other"
    replacement.mkdir()
    other = _make_pack(replacement, name=pack.name, marker="replaced environment\n")
    other.replace(pack)
    Path(f"{other}.sha256").replace(Path(f"{pack}.sha256"))
    assert Path(f"{pack}.sha256").read_text().split()[0] != reviewed
    with pytest.raises(EnvironmentPackError, match="changed after review"), packed_environment(
        pack, tmp_path / "cache", expected_sha256=reviewed
    ):
        pass


def test_private_cache_rejects_redirected_paths_and_repairs_permissions(tmp_path):
    pack = _make_pack(tmp_path)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(foreign, target_is_directory=True)
    with pytest.raises(EnvironmentPackError, match="Unsafe"):
        with packed_environment(pack, alias / "cache"):
            pytest.fail()
    assert not (foreign / "cache").exists()
    unsafe = tmp_path / "unsafe"
    unsafe.mkdir()
    unsafe.chmod(0o777)
    with pytest.raises(EnvironmentPackError, match="Unsafe"):
        with packed_environment(pack, unsafe):
            pytest.fail()
    with packed_environment(pack, tmp_path / "cache") as env:
        env.python.chmod(0o644)
    with packed_environment(pack, tmp_path / "cache") as repaired:
        assert os.access(repaired.python, os.X_OK)
