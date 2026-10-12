"""Data abstractions for CADDForge."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class MoleculeSet:
    """Immutable collection of molecules.

    Args:
        molecules: Sequence of molecule-like objects.
        source: Optional provenance string (e.g., file path or database tag).
    """

    molecules: Sequence[object]
    source: str | None = None


@dataclass(frozen=True)
class Dataset:
    """Immutable dataset consisting of entries and optional labels.

    Args:
        entries: Sequence of entries (typically molecule-like objects).
        labels: Optional sequence of labels aligned with entries.
        source: Optional provenance string (e.g., file path or database tag).
    """

    entries: Sequence[object]
    labels: Sequence[object] | None = None
    source: str | None = None

    @classmethod
    def from_file(cls, path: str | Path) -> "Dataset":
        """Create a dataset from a file path.

        Args:
            path: Path to the dataset file.

        Returns:
            Dataset: Parsed dataset instance.

        Raises:
            NotImplementedError: Always, until a concrete loader is implemented.
        """
        raise NotImplementedError("Dataset.from_file is not implemented yet.")

    @classmethod
    def from_molecules(cls, molecules: Iterable[object], *, source: str | None = None) -> "Dataset":
        """Build a dataset from an iterable of molecule-like objects.

        Args:
            molecules: Iterable of molecule-like objects.
            source: Optional provenance string.

        Returns:
            Dataset: New dataset with entries populated and labels empty.
        """
        entries = list(molecules)
        return cls(entries=entries, labels=None, source=source)
