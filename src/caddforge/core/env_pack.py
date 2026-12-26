"""Creation and checksum handling for packed Slurm environments."""

from __future__ import annotations

import fcntl
import hashlib
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator, TextIO

from .filesystem import copy_verified

EmitFn = Callable[[str], None]
FinishProgressFn = Callable[[], None]

_HASH_CHUNK_SIZE = 8 * 1024 * 1024
_HASH_PROGRESS_INTERVAL_SECONDS = 5.0
_PACK_HEARTBEAT_INTERVAL_SECONDS = 30.0
_CONDA_PACK_PROGRESS_RE = re.compile(r"^\[[# ]+\]\s*\|\s*\d+% Completed\s*\|")


@dataclass(frozen=True)
class EnvPackResult:
    """Published environment-pack artifacts."""

    archive_path: Path
    sidecar_path: Path
    sha256: str
    size_bytes: int
    elapsed_seconds: float


def sidecar_path_for(archive_path: Path) -> Path:
    """Return the conventional SHA-256 sidecar path for an archive."""
    return Path(f"{archive_path}.sha256")


def packaging_lock_path_for(archive_path: Path) -> Path:
    """Return the advisory packaging lock path for an archive."""
    return archive_path.parent / f".{archive_path.name}.caddforge-pack.lock"


def read_sha256_sidecar(archive_path: Path) -> str:
    """Read and validate a standard sha256sum-compatible sidecar."""
    sidecar_path = sidecar_path_for(archive_path)
    raw = sidecar_path.read_text(encoding="utf-8").strip()
    parts = raw.split(maxsplit=1)
    if not parts:
        raise ValueError(f"SHA-256 sidecar is empty: {sidecar_path}")
    digest = parts[0].lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"Invalid SHA-256 digest in {sidecar_path}")
    if len(parts) > 1:
        filename = parts[1].strip().lstrip("*")
        if filename != archive_path.name:
            raise ValueError(
                f"SHA-256 sidecar {sidecar_path} names {filename!r}, "
                f"expected {archive_path.name!r}"
            )
    return digest


@contextmanager
def shared_packaging_lock_if_present(archive_path: Path) -> Iterator[None]:
    """Hold the packaging lock for reading when a CADDForge lock already exists."""
    lock_path = packaging_lock_path_for(archive_path)
    if not lock_path.exists():
        yield
        return
    with lock_path.open("r", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def create_env_pack(
    output_path: Path,
    *,
    env_name: str | None = None,
    env_prefix: Path | None = None,
    force: bool = False,
    ignore_missing_files: bool = False,
    threads: int = 1,
    conda_pack_executable: str = "conda-pack",
    emit: EmitFn = print,
    emit_progress: EmitFn | None = None,
    finish_progress: FinishProgressFn | None = None,
) -> EnvPackResult:
    """Create and publish a conda-pack archive and SHA-256 sidecar.

    ``threads`` is forwarded to conda-pack's ``--n-threads`` for parallel
    compression; the default keeps conda-pack's single-threaded behaviour.
    """
    started = time.monotonic()
    if threads < 1:
        raise ValueError("--threads must be at least 1")
    output_path = output_path.expanduser().resolve()
    if not output_path.name.endswith(".tar.gz"):
        raise ValueError("--output must end in .tar.gz")
    if env_name and env_prefix:
        raise ValueError("--name and --prefix are mutually exclusive")
    executable = shutil.which(conda_pack_executable)
    if executable is None:
        raise RuntimeError(
            f"Could not find {conda_pack_executable!r} in PATH. Install conda-pack first."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path = sidecar_path_for(output_path)
    lock_path = packaging_lock_path_for(output_path)
    source = (
        f"environment named {env_name!r}"
        if env_name
        else f"environment prefix {str(env_prefix)!r}"
        if env_prefix
        else "the active Conda environment"
    )
    emit(f"[{_timestamp()}] Packing {source}.")
    emit(f"[{_timestamp()}] Output archive: {output_path}")
    emit(f"[{_timestamp()}] SHA-256 sidecar: {sidecar_path}")
    emit(f"[{_timestamp()}] Existing outputs will {'be replaced' if force else 'not be replaced'}.")

    if not force and (output_path.exists() or sidecar_path.exists()):
        raise FileExistsError(
            f"Output already exists: {output_path} or {sidecar_path}. "
            "Use --force to replace it."
        )
    return _build_and_publish(
        executable=executable,
        output_path=output_path,
        sidecar_path=sidecar_path,
        lock_path=lock_path,
        force=force,
        env_name=env_name,
        env_prefix=env_prefix,
        ignore_missing_files=ignore_missing_files,
        threads=threads,
        emit=emit,
        emit_progress=emit_progress,
        finish_progress=finish_progress,
        started=started,
    )


def _build_and_publish(
    *,
    executable: str,
    output_path: Path,
    sidecar_path: Path,
    lock_path: Path,
    force: bool,
    env_name: str | None,
    env_prefix: Path | None,
    ignore_missing_files: bool,
    threads: int,
    emit: EmitFn,
    emit_progress: EmitFn | None,
    finish_progress: FinishProgressFn | None,
    started: float,
) -> EnvPackResult:
    """Build temporary artifacts and publish them after both are complete."""
    temp_archive = _temporary_path(output_path, suffix=".tar.gz")
    temp_sidecar = _temporary_path(sidecar_path, suffix=".sha256")
    local_dir = Path(tempfile.mkdtemp(prefix="caddforge-pack-"))
    local_archive = local_dir / output_path.name
    command = [executable]
    if env_name:
        command.extend(["--name", env_name])
    elif env_prefix:
        command.extend(["--prefix", str(env_prefix.expanduser().resolve())])
    if ignore_missing_files:
        command.append("--ignore-missing-files")
    if threads != 1:
        command.extend(["--n-threads", str(threads)])
    command.extend(["--output", str(local_archive)])

    try:
        emit(f"[{_timestamp()}] Starting conda-pack.")
        # conda-pack chmods temporary files and moves its result with metadata
        # preservation; CIFS/SMB destinations reject both. Build in a private
        # local directory under TMPDIR and publish the bytes with a verified copy.
        _run_streaming(
            command,
            emit=emit,
            emit_progress=emit_progress,
            finish_progress=finish_progress,
            progress_path=local_archive,
        )
        if not local_archive.is_file():
            raise RuntimeError("conda-pack completed without creating the requested archive")
        emit(f"[{_timestamp()}] conda-pack completed; computing SHA-256.")
        digest = _hash_file_with_progress(local_archive, emit=emit)
        emit(f"[{_timestamp()}] Copying archive to {output_path.parent}.")
        copy_verified(local_archive, temp_archive)
        shutil.rmtree(local_dir, ignore_errors=True)
        temp_sidecar.write_text(f"{digest}  {output_path.name}\n", encoding="utf-8")
        emit(f"[{_timestamp()}] Waiting for packaging lock: {lock_path}")
        with lock_path.open("a+", encoding="utf-8") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                emit(f"[{_timestamp()}] Packaging lock acquired; publishing archive and sidecar.")
                if not force and (output_path.exists() or sidecar_path.exists()):
                    raise FileExistsError(
                        f"Output was created by another process: {output_path} or "
                        f"{sidecar_path}. Use --force to replace it."
                    )
                os.replace(temp_archive, output_path)
                try:
                    os.replace(temp_sidecar, sidecar_path)
                except OSError as exc:
                    try:
                        sidecar_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise RuntimeError(
                        "Archive was published but its sidecar could not be replaced. The old "
                        "sidecar was removed when possible so submissions fall back to hashing; "
                        "rerun pack-env with --force."
                    ) from exc
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    finally:
        temp_archive.unlink(missing_ok=True)
        temp_sidecar.unlink(missing_ok=True)
        shutil.rmtree(local_dir, ignore_errors=True)

    elapsed = time.monotonic() - started
    size_bytes = output_path.stat().st_size
    emit(f"[{_timestamp()}] Environment pack ready.")
    emit(f"Archive: {output_path}")
    emit(f"Sidecar: {sidecar_path}")
    emit(f"SHA-256: {digest}")
    emit(f"Archive size: {_format_bytes(size_bytes)}")
    emit(f"Total elapsed time: {_format_duration(elapsed)}")
    emit("Configuration:")
    emit(f"  slurm_env_pack_path: {output_path}")
    return EnvPackResult(output_path, sidecar_path, digest, size_bytes, elapsed)


def _run_streaming(
    command: list[str],
    *,
    emit: EmitFn,
    emit_progress: EmitFn | None = None,
    finish_progress: FinishProgressFn | None = None,
    progress_path: Path | None = None,
) -> None:
    """Run conda-pack, coalescing carriage-return progress updates."""
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    output_queue: queue.Queue[str | None] = queue.Queue()

    def _reader(stream: TextIO) -> None:
        for line in stream:
            output_queue.put(line.rstrip("\n"))
        output_queue.put(None)

    thread = threading.Thread(target=_reader, args=(process.stdout,), daemon=True)
    thread.start()
    phase_started = time.monotonic()
    stream_complete = False
    progress_active = False
    try:
        while not stream_complete:
            try:
                item = output_queue.get(timeout=_PACK_HEARTBEAT_INTERVAL_SECONDS)
            except queue.Empty:
                if progress_active and finish_progress is not None:
                    finish_progress()
                    progress_active = False
                progress = ""
                if progress_path is not None and progress_path.exists():
                    progress = f", archive size {_format_bytes(progress_path.stat().st_size)}"
                emit(
                    f"[{_timestamp()}] conda-pack is still running "
                    f"({_format_duration(time.monotonic() - phase_started)} elapsed{progress})."
                )
                continue
            if item is None:
                stream_complete = True
            elif _CONDA_PACK_PROGRESS_RE.match(item):
                (emit_progress or emit)(item)
                progress_active = True
            else:
                if progress_active and finish_progress is not None:
                    finish_progress()
                    progress_active = False
                emit(item)
    except BaseException:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    if progress_active and finish_progress is not None:
        finish_progress()
    return_code = process.wait()
    thread.join(timeout=1)
    if return_code != 0:
        raise RuntimeError(f"conda-pack failed with exit code {return_code}")


def _hash_file_with_progress(path: Path, *, emit: EmitFn) -> str:
    """Hash a file while periodically reporting progress."""
    total = path.stat().st_size
    processed = 0
    started = time.monotonic()
    last_report = started
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
            processed += len(chunk)
            now = time.monotonic()
            if now - last_report >= _HASH_PROGRESS_INTERVAL_SECONDS:
                _emit_hash_progress(emit, processed, total, now - started)
                last_report = now
    _emit_hash_progress(emit, processed, total, time.monotonic() - started)
    return digest.hexdigest()


def _emit_hash_progress(emit: EmitFn, processed: int, total: int, elapsed: float) -> None:
    percent = 100.0 if total == 0 else processed * 100.0 / total
    throughput = processed / elapsed if elapsed > 0 else 0.0
    emit(
        f"[{_timestamp()}] Hashing: {_format_bytes(processed)} / {_format_bytes(total)} "
        f"({percent:.1f}%), {_format_bytes(throughput)}/s, {_format_duration(elapsed)} elapsed."
    )


def _temporary_path(target: Path, *, suffix: str) -> Path:
    handle = tempfile.NamedTemporaryFile(
        prefix=f".{target.name}.",
        suffix=suffix,
        dir=target.parent,
        delete=False,
    )
    path = Path(handle.name)
    handle.close()
    path.unlink()
    return path


def _timestamp() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _format_duration(seconds: float) -> str:
    minutes, remaining = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {remaining}s"
    if minutes:
        return f"{minutes}m {remaining}s"
    return f"{remaining}s"


def _format_bytes(value: float) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TiB"
