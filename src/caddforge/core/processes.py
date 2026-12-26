"""File-backed live subprocess output with bounded diagnostics and unchanged exit codes."""

from __future__ import annotations

import logging
import math
import os
import signal
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProcessResult:
    """Exit information and invocation-specific tails, with offsets for streaming parsers."""

    args: list[str]
    returncode: int
    stdout: str
    stderr: str
    stdout_offset: int
    stderr_offset: int


def log_tail(path: Path, limit: int = 65536, *, start: int = 0) -> str:
    """Read a bounded diagnostic tail without including earlier invocations."""
    try:
        with Path(path).open("rb") as handle:
            handle.seek(max(start, os.fstat(handle.fileno()).st_size - limit))
            return handle.read(limit).decode("utf-8", errors="replace")
    except OSError:
        return ""


def run_streaming(
    command: list[str],
    *,
    cwd: Path,
    stdout_path: Path,
    stderr_path: Path,
    timeout: float | None = None,
    kill_process_group_on_timeout: bool = False,
    env: dict[str, str] | None = None,
    on_poll: Callable[[], object] | None = None,
    poll_interval_seconds: float = 1.0,
) -> ProcessResult:
    """Stream to disk while retaining only this invocation's tails in memory."""
    if poll_interval_seconds <= 0 or not math.isfinite(poll_interval_seconds):
        raise ValueError("Polling interval must be finite and positive")

    def observe() -> None:
        nonlocal on_poll
        if on_poll is not None:
            try:
                on_poll()
            except Exception:
                logger.exception("Progress observer disabled; scientific process continues")
                on_poll = None

    stdout_path, stderr_path = Path(stdout_path), Path(stderr_path)
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        stdout_path.open("a", encoding="utf-8", buffering=1) as out,
        stderr_path.open("a", encoding="utf-8", buffering=1) as err,
    ):
        start_out, start_err = out.tell(), err.tell()
        try:
            if not kill_process_group_on_timeout and on_poll is None:
                options = {"timeout": timeout} if timeout is not None else {}
                if env is not None:
                    options["env"] = env
                result = subprocess.run(
                    command,
                    cwd=Path(cwd).resolve(),
                    stdout=out,
                    stderr=err,
                    text=True,
                    check=False,
                    **options,
                )
                returncode = result.returncode
            else:
                process = subprocess.Popen(
                    command,
                    cwd=Path(cwd).resolve(),
                    stdout=out,
                    stderr=err,
                    env=env,
                    start_new_session=kill_process_group_on_timeout,
                )
                try:
                    deadline = time.monotonic() + timeout if timeout is not None else None
                    while True:
                        observe()
                        remaining = deadline - time.monotonic() if deadline is not None else None
                        if remaining is not None and remaining <= 0:
                            raise subprocess.TimeoutExpired(command, timeout)
                        try:
                            returncode = process.wait(
                                timeout=min(poll_interval_seconds, remaining)
                                if remaining is not None
                                else poll_interval_seconds
                            )
                            break
                        except subprocess.TimeoutExpired:
                            if deadline is not None and time.monotonic() >= deadline:
                                raise subprocess.TimeoutExpired(command, timeout) from None
                    observe()
                except BaseException:
                    if process.poll() is None:
                        try:
                            if kill_process_group_on_timeout:
                                os.killpg(process.pid, signal.SIGTERM)
                            else:
                                process.terminate()
                            process.wait(timeout=5)
                            if kill_process_group_on_timeout:
                                # A cooperative leader can exit before its children.
                                try:
                                    os.killpg(process.pid, signal.SIGKILL)
                                except ProcessLookupError:
                                    pass
                        except (ProcessLookupError, subprocess.TimeoutExpired):
                            try:
                                if kill_process_group_on_timeout:
                                    os.killpg(process.pid, signal.SIGKILL)
                                else:
                                    process.kill()
                            except ProcessLookupError:
                                pass
                            process.wait()
                    raise
        except subprocess.TimeoutExpired as error:
            out.flush()
            err.flush()
            error.output = log_tail(stdout_path, start=start_out)
            error.stderr = log_tail(stderr_path, start=start_err)
            raise
        out.flush()
        err.flush()
    return ProcessResult(
        command,
        returncode,
        log_tail(stdout_path, start=start_out),
        log_tail(stderr_path, start=start_err),
        start_out,
        start_err,
    )
