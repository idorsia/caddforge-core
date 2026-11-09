"""Bounded optional engine probes with content-addressed, best-effort caching."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable

from .filesystem import atomic_write_json
from .processes import run_streaming


def source_fingerprint(files: Iterable[Path], versions: dict[str, str]) -> str:
    """Invalidate cached evidence after interpreter, source or dependency changes."""
    digest = hashlib.sha256(json.dumps(
        [sys.executable, sys.version, platform.machine(), versions], sort_keys=True
    ).encode())
    for path in sorted(set(files)):
        digest.update(str(path.resolve()).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def cached_probe(fingerprint: str, command: list[str], *, timeout: float = 30) -> dict[str, Any]:
    """Reuse successful evidence; cache errors and probe outages never stop science."""
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    destination = cache / "caddforge/engine-qualification" / (fingerprint + ".json")
    try:
        if destination.stat().st_size < 65536:
            record = json.loads(destination.read_text())
            if record == {"fingerprint": fingerprint, "status": "passed"}:
                return {"status": "passed", "cached": True}
    except (OSError, ValueError, TypeError):
        pass
    # Nonblocking advisory lock: concurrent callers use runtime guards instead.
    handle = None
    try:
        import fcntl
        destination.parent.mkdir(parents=True, exist_ok=True)
        handle = destination.with_suffix(".lock").open("a")
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        if handle is not None:
            handle.close()
        return {"status": "inconclusive", "reason": "Compatibility probe already running"}
    except OSError:
        if handle is not None:
            handle.close()
        handle = None
    try:
        with TemporaryDirectory(prefix="caddforge-engine-probe-") as directory:
            root = Path(directory)
            result = run_streaming(command, cwd=root,
                stdout_path=root / "stdout", stderr_path=root / "stderr",
                timeout=timeout, kill_process_group_on_timeout=True,
                env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                     "MKL_NUM_THREADS": "1", "MPLCONFIGDIR": str(root / "matplotlib")})
            lines = [line for line in result.stdout.splitlines() if line.startswith("CADDFORGE_PROBE=")]
            if not lines:
                return {"status": "inconclusive", "reason": "Probe did not publish compatibility evidence"}
            record = json.loads(lines[-1].split("=", 1)[1])
            if not isinstance(record, dict) or record.get("status") not in {"passed", "incompatible", "inconclusive"}:
                raise ValueError("Invalid probe outcome")
            if result.returncode != 0:
                return {"status": "inconclusive", "reason": "Probe process failed"}
            if record["status"] == "passed":
                try:
                    atomic_write_json(destination, {"fingerprint": fingerprint, "status": "passed"})
                except OSError:
                    pass
            return record
    except (OSError, ValueError, TypeError, subprocess.TimeoutExpired) as exc:
        return {"status": "inconclusive", "reason": str(exc)}
    finally:
        if handle is not None:
            handle.close()
