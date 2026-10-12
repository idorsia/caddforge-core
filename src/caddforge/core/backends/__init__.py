"""Backend implementations bundled with caddforge-core."""

from .local import LocalBackend, LocalJobHandle
from .slurm import SlurmBackend, SlurmJobHandle

__all__ = ["LocalBackend", "LocalJobHandle", "SlurmBackend", "SlurmJobHandle"]
