"""Validate distribution metadata and the version of a pushed release tag."""

from __future__ import annotations

import argparse
from email.parser import BytesParser
import json
import os
from pathlib import Path
import tarfile
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def check_release(root: Path, tag: str | None = None) -> Version:
    """Require one wheel and sdist with matching, public dependency metadata."""
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    wheels = list((root / "dist").glob("*.whl"))
    sdists = list((root / "dist").glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ValueError("Expected exactly one wheel and one source distribution")
    with ZipFile(wheels[0]) as archive:
        records = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(records) != 1:
            raise ValueError("Expected one wheel metadata record")
        wheel = BytesParser().parsebytes(archive.read(records[0]))
    with tarfile.open(sdists[0]) as archive:
        records = [member for member in archive.getmembers()
                   if member.isfile() and member.name.count("/") == 1
                   and member.name.endswith("/PKG-INFO")]
        if len(records) != 1:
            raise ValueError("Expected one source distribution metadata record")
        stream = archive.extractfile(records[0])
        assert stream is not None
        with stream:
            sdist = BytesParser().parsebytes(stream.read())
    version = Version(wheel["Version"])
    for metadata in (wheel, sdist):
        if canonicalize_name(metadata["Name"]) != canonicalize_name(project["name"]):
            raise ValueError("Built distribution name differs from the project")
        if Version(metadata["Version"]) != version:
            raise ValueError("Wheel and source distribution versions differ")
        if "proprietary" in str(metadata.get("License", "")).lower():
            raise ValueError("Distribution declares a proprietary licence")
        if any(item.startswith("Private ::") for item in metadata.get_all("Classifier", [])):
            raise ValueError("Distribution declares a private classifier")
        for item in metadata.get_all("Requires-Dist", []):
            requirement = Requirement(item)
            if requirement.url:
                raise ValueError(f"PyPI rejects direct URL dependency: {item}")
            if canonicalize_name(requirement.name) == "caddforge-idorsia":
                raise ValueError("Private plugin dependency")
    if "version" in project and Version(project["version"]) != version:
        raise ValueError("Built version differs from the project version")
    if tag is not None:
        if not tag.startswith("v"):
            raise ValueError("Release tags must start with v")
        released = Version(tag[1:])
        if released.local is not None or released.is_devrelease:
            raise ValueError("Release tags must use a public, non-development version")
        if released != version:
            raise ValueError(f"Tag {tag} does not match built version {version}")
    print(f"Validated {project['name']} {version}" + (f" for {tag}" if tag else ""))
    return version


def check_bundle_version(version: Version) -> None:
    """Avoid reusing the legacy core distribution's published version sequence."""
    try:
        with urlopen("https://pypi.org/pypi/caddforge/json", timeout=30) as response:
            releases = json.load(response)["releases"]
    except HTTPError as error:
        if error.code != 404:
            raise
        releases = {}
    if any(version <= Version(previous) for previous in releases):
        raise ValueError("Bundle version must exceed published caddforge versions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, nargs="?", default=Path("."))
    args = parser.parse_args()
    tag = os.environ["RELEASE_TAG"] if os.environ.get("IS_RELEASE") == "true" else None
    version = check_release(args.package.resolve(), tag)
    project = tomllib.loads((args.package / "pyproject.toml").read_text())["project"]
    if tag is not None and project["name"] == "caddforge":
        check_bundle_version(version)
