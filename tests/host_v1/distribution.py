"""Build and install a self-contained fixture wheel offline with no build dependencies."""

from __future__ import annotations

import base64
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path


def install(directory: Path, version: int, source: str) -> None:
    """Change only the plugin installed on the bridge's import path."""
    target = directory / "installed"
    wheel = directory / f"example_producer-{version}-py3-none-any.whl"
    metadata = f"example_producer-{version}.dist-info"
    files = {
        "example_producer.py": source,
        f"{metadata}/METADATA": f"Metadata-Version: 2.1\nName: example-producer\nVersion: {version}\n",
        f"{metadata}/WHEEL": "Wheel-Version: 1.0\nGenerator: fixture\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{metadata}/entry_points.txt": "[caddforge.tools]\nexample = example_producer:Producer\n",
    }
    records = []
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, text in files.items():
            data = text.encode()
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            records.append(f"{name},sha256={digest},{len(data)}")
            archive.writestr(name, data)
        records.append(f"{metadata}/RECORD,,")
        archive.writestr(f"{metadata}/RECORD", "\n".join(records) + "\n")
    destination = directory / f"fixture-{version}"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "--isolated",
            "install",
            "--no-index",
            "--no-deps",
            "--target",
            str(destination),
            str(wheel),
        ],
        check=True,
        timeout=60,
    )
    link = directory / "next"
    link.symlink_to(destination, target_is_directory=True)
    link.replace(target)
