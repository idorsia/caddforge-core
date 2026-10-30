"""Content-only staging of XML dependency graphs with caller-owned include policy."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path

from .filesystem import copy_verified


def stage_xml_dependencies(
    names: list[str], destination: Path, *, allow_external_include: Callable[[str], bool]
) -> list[str]:
    """Stage declared local Includes, rewriting paths but no parameter values."""
    copied: dict[Path, Path] = {}
    visiting: set[Path] = set()

    def stage(source: Path) -> Path:
        source = source.resolve()
        if source in visiting:
            raise ValueError("Cyclic XML Includes")
        if source in copied:
            return copied[source]
        visiting.add(source)
        target = destination / hashlib.sha256(str(source).encode()).hexdigest()[:16] / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        tree = ET.parse(source)
        changed = False
        for include in tree.findall(".//Include"):
            name = include.get("file")
            if not name:
                raise ValueError("XML Include is missing its file")
            candidate = Path(name)
            candidate = candidate if candidate.is_absolute() else source.parent / candidate
            if candidate.is_file():
                include.set("file", str(stage(candidate)))
                changed = True
            elif not allow_external_include(name):
                raise FileNotFoundError(f"Missing XML Include: {candidate}")
        if changed:
            tree.write(target, encoding="utf-8", xml_declaration=True)
        else:
            copy_verified(source, target)
        copied[source] = target
        visiting.remove(source)
        return target

    return [str(stage(Path(name))) if Path(name).is_file() else name for name in names]
