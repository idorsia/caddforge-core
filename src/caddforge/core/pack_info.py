"""Read compatibility evidence from a trusted packed environment without extracting it."""

from __future__ import annotations

import gzip
import json
import re
import tarfile
from collections.abc import Iterable
from email.parser import BytesHeaderParser
from pathlib import Path

from .env_pack import read_sha256_sidecar, shared_packaging_lock_if_present, sidecar_path_for
from .filesystem import file_sha256

_MAX_RECORD = 16 * 1024 * 1024


def _name(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", value):
        raise ValueError("Expected a package name")
    return re.sub(r"[-_.]+", "-", value.lower())


def _inventory(archive: Path, names: set[str]) -> tuple[dict[str, str | None], str | None]:
    versions: dict[str, str | None] = dict.fromkeys(sorted(names))
    targets = set()
    interpreters = set()
    with (
        gzip.open(archive, "rb") as compressed,
        tarfile.open(fileobj=compressed, mode="r|") as stream,
    ):
        for member in stream:
            if not member.isfile():
                continue
            path = member.name.removeprefix("./")
            conda = re.fullmatch(r"conda-meta/[^/]+\.json", path)
            distribution = re.fullmatch(
                r"(?:lib/python(\d+\.\d+)|Lib)/site-packages/[^/]+\.dist-info/METADATA", path
            )
            if not conda and not distribution:
                continue
            if member.size > _MAX_RECORD:
                raise ValueError("Oversized package metadata")
            handle = stream.extractfile(member)
            if handle is None:
                raise ValueError("Unreadable package metadata")
            with handle:
                data = handle.read()
            if conda:
                record = json.loads(data)
                if not isinstance(record, dict):
                    raise ValueError("Invalid Conda record")
                name, version = record.get("name"), record.get("version")
                target = record.get("subdir")
                if target and target != "noarch":
                    if not isinstance(target, str) or not re.fullmatch(
                        r"(linux|osx|win|freebsd)-(32|64|aarch64|arm64|ppc64le|s390x|armv7l|riscv64)",
                        target,
                    ):
                        raise ValueError("Unknown platform record")
                    targets.add(target)
            else:
                headers = BytesHeaderParser().parsebytes(data)
                name, version = headers.get("Name"), headers.get("Version")
            if not isinstance(name, str):
                continue
            key = re.sub(r"[-_.]+", "-", name.lower())
            if key not in names or (key == "python" and not conda):
                continue
            if distribution and distribution[1]:
                interpreters.add(distribution[1])
            if not isinstance(version, str) or not re.fullmatch(
                r"\d[A-Za-z0-9.!_-]{0,95}(?:\+[A-Za-z0-9._-]+)?", version
            ):
                raise ValueError("Invalid package version")
            if versions[key] not in (None, version):
                raise ValueError("Conflicting package versions")
            versions[key] = version
        # Tar ends before the gzip trailer. Force CRC and length verification.
        while compressed.read(1024 * 1024):
            pass
    python = versions["python"]
    if len(interpreters) > 1 or (
        python and interpreters and ".".join(python.split(".")[:2]) not in interpreters
    ):
        raise ValueError("Conflicting Python package directories")
    if len(targets) > 1:
        raise ValueError("Conflicting platform records")
    return versions, next(iter(targets), None)


def inspect_env_pack(archive: Path, packages: Iterable[str] = ()) -> dict[str, object]:
    """Hash the archive and inspect selected package versions under its publication lock."""
    archive = archive.expanduser().resolve(strict=True)
    names = {"python", "caddforge-core", *(_name(name) for name in packages)}
    with shared_packaging_lock_if_present(archive):
        before = archive.stat()
        digest = file_sha256(archive)
        checked = sidecar_path_for(archive).exists()
        if checked and read_sha256_sidecar(archive) != digest:
            raise ValueError("Archive checksum mismatch")
        versions, target = _inventory(archive, names)
        after = archive.stat()
        if any(
            getattr(before, f) != getattr(after, f)
            for f in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        ):
            raise ValueError("Archive changed during inspection")
    platform, _, arch = (target or "").partition("-")
    return {
        "schema": 1,
        "sha256": digest,
        "sidecar_verified": checked,
        "platform": platform or None,
        "architecture": {"64": "x86_64", "32": "x86"}.get(arch, arch or None),
        "packages": versions,
    }
