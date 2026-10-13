"""Fail a release on stale versions, mismatched archives, or invalid dependencies."""

from __future__ import annotations

from email.message import EmailMessage
import importlib.util
from io import BytesIO
from pathlib import Path
import tarfile
from zipfile import ZipFile

import pytest


SPEC = importlib.util.spec_from_file_location(
    "release_metadata", Path(__file__).resolve().parents[1] / "scripts/check_release.py",
)
assert SPEC is not None and SPEC.loader is not None
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


def distributions(root: Path, *, wheel_version: str = "0.2.1", sdist_version: str = "0.2.1",
                  dependency: str | None = None) -> None:
    """Create controlled wheel/sdist records without invoking a backend."""
    (root / "pyproject.toml").write_text('[project]\nname = "example"\nversion = "0.2.1"\n')
    (root / "dist").mkdir()
    for kind, version in (("wheel", wheel_version), ("sdist", sdist_version)):
        metadata = EmailMessage()
        metadata["Metadata-Version"] = "2.4"
        metadata["Name"] = "example"
        metadata["Version"] = version
        metadata["License"] = "MIT"
        if dependency is not None:
            metadata["Requires-Dist"] = dependency
        data = metadata.as_bytes()
        if kind == "wheel":
            with ZipFile(root / "dist/example-0.2.1-py3-none-any.whl", "w") as archive:
                archive.writestr("example-0.2.1.dist-info/METADATA", data)
        else:
            with tarfile.open(root / "dist/example-0.2.1.tar.gz", "w:gz") as archive:
                member = tarfile.TarInfo("example-0.2.1/PKG-INFO")
                member.size = len(data)
                archive.addfile(member, BytesIO(data))


def test_matching_tag_and_archives(tmp_path: Path) -> None:
    distributions(tmp_path)
    assert str(release.check_release(tmp_path, "v0.2.1")) == "0.2.1"


@pytest.mark.parametrize("tag", ["v0.2.2", "0.2.1", "v0.2.1.dev1", "v0.2.1+local"])
def test_invalid_tag_is_rejected(tmp_path: Path, tag: str) -> None:
    distributions(tmp_path)
    with pytest.raises(ValueError):
        release.check_release(tmp_path, tag)


def test_stale_sdist_is_rejected(tmp_path: Path) -> None:
    distributions(tmp_path, sdist_version="0.2.0")
    with pytest.raises(ValueError, match="versions differ"):
        release.check_release(tmp_path)


@pytest.mark.parametrize("dependency", [
    "example @ git+https://example.org/source.git", "caddforge-idorsia>=1",
])
def test_invalid_dependency_is_rejected_on_branches_too(tmp_path: Path, dependency: str) -> None:
    distributions(tmp_path, dependency=dependency)
    with pytest.raises(ValueError, match="dependency"):
        release.check_release(tmp_path)


def test_project_version_is_checked_without_a_tag(tmp_path: Path) -> None:
    distributions(tmp_path, wheel_version="0.2.0", sdist_version="0.2.0")
    with pytest.raises(ValueError, match="project version"):
        release.check_release(tmp_path)
