"""Acquire verified conda-pack environments in a node-local cache.

Plugins that execute an engine in its own interpreter (for example a cofolding
model that needs a different Python/PyTorch than the CADDForge worker) use this
helper instead of reimplementing pack staging. The on-disk layout, completion
marker and lock files match the shell protocol used by ``SlurmBackend`` for the
worker environment, so both mechanisms can share one cache root safely:

``<cache_root>/environments/<key>/``   unpacked environment
``<cache_root>/locks/<key>.lock``      ``flock`` lock: shared while in use,
                                        exclusive while installing
``<cache_root>/staging/``              private unpacking directories

An entry is complete only when ``.caddforge_complete`` contains the archive
SHA-256. Archives are copied byte-for-byte to local staging and verified against
the published sidecar before unpacking; source metadata is never preserved, so
CIFS/SMB-hosted packs are supported.
"""

from __future__ import annotations

import fcntl
import getpass
import logging
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .env_pack import read_sha256_sidecar, shared_packaging_lock_if_present, sidecar_path_for
from .filesystem import file_sha256

logger = logging.getLogger(__name__)

COMPLETE_MARKER = ".caddforge_complete"
LAST_USED_MARKER = ".last_used"
DEFAULT_LOCK_TIMEOUT_SECONDS = 30 * 60


class EnvironmentPackError(RuntimeError):
    """A packed environment is missing, unverifiable or cannot be installed."""


@dataclass(frozen=True)
class PackedEnvironment:
    """A verified, unpacked environment held under a shared usage lock.

    Attributes:
        pack_path: Archive the environment was installed from.
        sha256: Verified archive digest.
        cache_key: Cache entry name (archive name plus digest).
        root: Unpacked environment prefix.
    """

    pack_path: Path
    sha256: str
    cache_key: str
    root: Path

    @property
    def python(self) -> Path:
        """Interpreter of the unpacked environment."""
        return self.root / "bin" / "python"

    @property
    def bin_dir(self) -> Path:
        """Executable directory of the unpacked environment."""
        return self.root / "bin"

    def provenance(self) -> dict[str, str]:
        """Return a JSON-serializable provenance record."""
        return {
            "pack_path": str(self.pack_path),
            "sha256": self.sha256,
            "cache_key": self.cache_key,
            "root": str(self.root),
        }


def environment_cache_key(filename: str, digest: str) -> str:
    """Build a filesystem-safe cache key from an archive name and digest.

    Args:
        filename: Archive file name.
        digest: Archive SHA-256.

    Returns:
        str: Cache entry name shared with the Slurm worker-environment cache.
    """
    safe_name = "".join(char if char.isalnum() or char in ".-_" else "_" for char in filename)
    safe_name = safe_name.strip("._-") or "environment"
    return f"{safe_name}--{digest}"


def default_environment_cache_root(scratch_dir: Path | None = None) -> Path:
    """Return the conventional cache root for packed environments.

    On allocated workers the backend's scratch directory is job private; its
    parent is the node scratch base, matching the Slurm worker cache location.
    The shared ``<base>/caddforge_environments/<user>`` root is preferred. When
    another user created the shared parent without write access, the user-owned
    ``<base>/<user>/caddforge_environments`` root is used, and as a last resort a
    job-private ``<scratch_dir>/caddforge_environments`` directory. The Slurm job
    script applies the same order. Without scratch,
    ``$XDG_CACHE_HOME/caddforge/environments`` is used.

    Args:
        scratch_dir: Job scratch directory supplied by the runtime context.

    Returns:
        Path: Cache root directory.
    """
    user = os.environ.get("USER") or _safe_user()
    if user in (".", "..") or Path(user).name != user:
        raise EnvironmentPackError("Invalid user cache name")
    if scratch_dir is not None:
        base = Path(scratch_dir).parent
        for candidate in (base / "caddforge_environments" / user, base / user / "caddforge_environments"):
            if _writable_directory(candidate):
                return candidate
        logger.warning(
            "Node environment cache roots under %s are not writable; using job-private scratch",
            base,
        )
        return Path(scratch_dir) / "caddforge_environments"
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    return cache_home / "caddforge" / "environments"


def pack_digest(pack_path: Path) -> str:
    """Return the published archive digest from its mandatory sidecar.

    Args:
        pack_path: conda-pack archive path.

    Returns:
        str: SHA-256 recorded in ``<pack_path>.sha256``.

    Raises:
        EnvironmentPackError: If the archive or a valid sidecar is missing.
    """
    pack_path = Path(pack_path)
    if not pack_path.is_file():
        raise EnvironmentPackError(f"Environment pack does not exist: {pack_path}")
    sidecar = sidecar_path_for(pack_path)
    if not sidecar.is_file():
        raise EnvironmentPackError(
            f"Environment pack {pack_path} has no SHA-256 sidecar {sidecar}. "
            "Create packs with `caddforge pack-env`, which publishes the sidecar."
        )
    try:
        with shared_packaging_lock_if_present(pack_path):
            return read_sha256_sidecar(pack_path)
    except (OSError, ValueError) as error:
        raise EnvironmentPackError(
            f"Invalid SHA-256 sidecar for {pack_path}: {error}. "
            "Recreate the pack with `caddforge pack-env`."
        ) from error


@contextmanager
def packed_environment(
    pack_path: Path,
    cache_root: Path,
    *,
    expected_sha256: str | None = None,
    lock_timeout_seconds: float = DEFAULT_LOCK_TIMEOUT_SECONDS,
) -> Iterator[PackedEnvironment]:
    """Acquire a verified unpacked environment for the duration of the context.

    The entry stays protected by a shared lock while the context is active, so
    concurrent jobs on the same node reuse one installation and cache cleanup
    cannot remove it while in use.

    Args:
        pack_path: conda-pack archive with a ``.sha256`` sidecar.
        cache_root: Node-local cache root.
        expected_sha256: Digest reviewed at submission. When given, a pack whose
            sidecar or copied bytes differ is rejected, even if the archive and
            sidecar were replaced consistently after review.
        lock_timeout_seconds: Maximum wait for the shared or exclusive lock.

    Yields:
        PackedEnvironment: Verified environment description.

    Raises:
        EnvironmentPackError: If verification, locking or installation fails.
    """
    pack_path = Path(pack_path).expanduser().resolve()
    digest = pack_digest(pack_path)
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise EnvironmentPackError(
            f"Environment pack {pack_path} changed after review: sidecar records {digest}, "
            f"reviewed {expected_sha256.lower()}"
        )
    key = environment_cache_key(pack_path.name, digest)
    cache_root = Path(cache_root).expanduser()
    environments, locks, staging = (cache_root / name for name in ("environments", "locks", "staging"))
    for directory in (cache_root, environments, locks, staging):
        if not _writable_directory(directory):
            raise EnvironmentPackError(f"Unsafe or unwritable cache directory: {directory}")
    root = environments / key
    if root.is_symlink() or (locks / f"{key}.lock").is_symlink():
        raise EnvironmentPackError("Cache entries and locks cannot be symlinks")
    with (locks / f"{key}.lock").open("a+", encoding="utf-8") as lock:
        while True:
            _flock(lock, fcntl.LOCK_SH, lock_timeout_seconds, key)
            if _is_complete(root, digest):
                break
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            _flock(lock, fcntl.LOCK_EX, lock_timeout_seconds, key)
            try:
                if not _is_complete(root, digest):
                    _install(pack_path, digest, root, staging, key)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        try:
            (root / LAST_USED_MARKER).touch()
            yield PackedEnvironment(pack_path=pack_path, sha256=digest, cache_key=key, root=root)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _safe_user() -> str:
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return "unknown"


def _writable_directory(path: Path) -> bool:
    """Create ``path`` if needed and report whether it is a writable directory."""
    try:
        path = path.absolute()
        for part in (*reversed(path.parents), path):
            if part.is_symlink():
                return False
            if not part.exists():
                part.mkdir(mode=0o700, exist_ok=True)
            info = part.lstat()
            if info.st_uid not in {0, os.geteuid()} or not part.is_dir() or part.is_symlink():
                return False
            if info.st_mode & 0o022 and (part == path or not info.st_mode & 0o1000):
                return False
        if info.st_uid != os.geteuid():
            return False
    except OSError:
        return False
    return path.is_dir() and os.access(path, os.W_OK | os.X_OK)


def _flock(handle, mode: int, timeout: float, key: str) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            fcntl.flock(handle.fileno(), mode | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                kind = "exclusive" if mode == fcntl.LOCK_EX else "shared"
                raise EnvironmentPackError(
                    f"Timed out waiting for {kind} lock on cached environment {key}"
                ) from None
            time.sleep(0.5)


def _is_complete(root: Path, digest: str) -> bool:
    marker = root / COMPLETE_MARKER
    try:
        python = root / "bin" / "python"
        return (python.is_file() and os.access(python, os.X_OK)
                and not marker.is_symlink() and marker.read_text().strip() == digest)
    except OSError:
        return False


def _install(pack_path: Path, digest: str, root: Path, staging: Path, key: str) -> None:
    """Copy, verify, unpack and publish one cache entry under the exclusive lock."""
    stage = staging / f"{key}.{os.getpid()}.{uuid4().hex}"
    archive = stage.with_suffix(".tar.gz")
    shutil.rmtree(root, ignore_errors=True)
    try:
        stage.mkdir(parents=True)
        logger.info("Installing packed environment %s into %s", pack_path.name, root)
        # Byte copy without source metadata; CIFS sources may reject metadata changes.
        shutil.copyfile(pack_path, archive)
        actual = file_sha256(archive)
        if actual != digest:
            raise EnvironmentPackError(
                f"Environment pack {pack_path} does not match its sidecar "
                f"(expected {digest}, copied {actual}); recreate it with `caddforge pack-env`"
            )
        _run(["tar", "-xzf", str(archive), "-C", str(stage)], "unpack")
        python = stage / "bin" / "python"
        if not python.is_file() or not os.access(python, os.X_OK):
            raise EnvironmentPackError(f"Environment pack {pack_path} contains no executable bin/python")
        stage.rename(root)
        unpack = root / "bin" / "conda-unpack"
        if unpack.exists():
            _run([str(root / "bin" / "python"), str(unpack)], "conda-unpack")
        (root / COMPLETE_MARKER).write_text(f"{digest}\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(root, ignore_errors=True)
        raise
    finally:
        archive.unlink(missing_ok=True)


def _run(command: list[str], label: str) -> None:
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise EnvironmentPackError(
            f"Environment {label} failed with exit code {completed.returncode}: "
            f"{completed.stderr.strip()[-2000:]}"
        )
