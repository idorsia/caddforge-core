"""Offline tests must never contact a site's scheduler accidentally."""
from pathlib import Path
import subprocess
import pytest


@pytest.fixture(autouse=True)
def offline_scheduler(monkeypatch):
    original = subprocess.run
    def guarded(command, *args, **kwargs):
        if isinstance(command, (list, tuple)) and command:
            if Path(str(command[0])).name in {'sbatch', 'sacct', 'squeue', 'scontrol', 'scancel'}:
                raise AssertionError('A scheduler double is required for this test')
        return original(command, *args, **kwargs)
    monkeypatch.setattr(subprocess, 'run', guarded)
