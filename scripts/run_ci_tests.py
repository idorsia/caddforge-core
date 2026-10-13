"""Test the installed wheel using an isolated copy of the selected test fixtures."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def main() -> None:
    """Keep checkout sources off the import path while preserving relative fixtures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-source", type=Path, help="Core source for the bundle ownership test")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    profile = json.loads((root / "scripts/ci_tests.json").read_text())
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    with TemporaryDirectory(prefix="caddforge-wheel-tests-") as directory:
        workspace = Path(directory)
        source = workspace / root.name
        shutil.copytree(root, source, ignore=shutil.ignore_patterns(
            ".git", ".venv", "src", "site", "dist", "build", "__pycache__",
            ".pytest_cache", ".hypothesis", "node_modules",
        ))
        if project["name"] == "caddforge":
            if args.core_source is None:
                raise ValueError("Bundle CI requires --core-source; migration must not be skipped")
            core = workspace / "caddforge-core"
            shutil.copytree(args.core_source, core, ignore=shutil.ignore_patterns(
                ".git", ".venv", "dist", "build", "__pycache__", ".pytest_cache",
            ))
            version = next(item.split("==")[1] for item in project["dependencies"]
                           if item.startswith("caddforge-core=="))
            build_env = dict(env, SETUPTOOLS_SCM_PRETEND_VERSION=version)
            output = workspace / "core-wheel"
            subprocess.run([sys.executable, "-m", "build", "--wheel", "--no-isolation",
                            "--outdir", str(output), str(core)], env=build_env, check=True)
            wheel, = output.glob("*.whl")
            subprocess.run([sys.executable, "-m", "pip", "--isolated", "install",
                            "--index-url", "https://pypi.org/simple", str(wheel)],
                           env=env, check=True)
        # Verify the wheel's module can only come from the installed environment.
        modules = profile.get("modules", [])
        code = (
            "import importlib.util, pathlib, sys; "
            f"modules = {modules!r}; "
            "exec('for name in modules:\\n spec = importlib.util.find_spec(name)\\n "
            "assert spec is not None and spec.origin is not None, name\\n "
            "assert pathlib.Path(spec.origin).resolve().is_relative_to(pathlib.Path(sys.prefix).resolve()), "
            "(name, spec.origin)')"
        )
        subprocess.run([sys.executable, "-c", code], cwd=source, env=env, check=True)
        if project["name"] == "caddforge-docs":
            subprocess.run([sys.executable, "-c",
                            "from caddforge_docs.server import site_directory; "
                            "site = site_directory(); "
                            "assert (site / 'search/search_index.json').is_file()"],
                           cwd=source, env=env, check=True)
            subprocess.run(["caddforge", "docs", "--help"], cwd=source, env=env, check=True)
        # Only staged tests enter sys.path. Stable module names also let spawned
        # worker processes import fixtures, and tests can import shared test helpers.
        config = source / "ci-pytest.ini"
        config.write_text("[pytest]\n", encoding="utf-8")
        subprocess.run([sys.executable, "-m", "pytest", "--import-mode=prepend", "-q",
                        "-c", str(config), *profile["tests"], *profile.get("options", [])],
                       cwd=source, env=env, check=True)


if __name__ == "__main__":
    main()
