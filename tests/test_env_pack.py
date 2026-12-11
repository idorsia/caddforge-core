from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from rich.text import Text
from typer.testing import CliRunner

from caddforge.cli import main
from caddforge.core import env_pack


def _fake_conda_pack(tmp_path: Path, *, fail: bool = False, sleep: float = 0) -> Path:
    script = tmp_path / ("conda-pack-fail" if fail else "conda-pack")
    script.write_text(
        "\n".join(
            [
                "#!/bin/bash",
                "set -euo pipefail",
                'echo "fake conda-pack starting"',
                'if [[ -n "${CADD_FORGE_TEST_ARGS:-}" ]]; then',
                '  printf \'%s\\n\' "$@" > "$CADD_FORGE_TEST_ARGS"',
                "fi",
                'echo "fake conda-pack stderr" >&2',
                'while [[ $# -gt 0 ]]; do',
                '  if [[ "$1" == "--output" ]]; then shift; output="$1"; fi',
                "  shift",
                "done",
                'printf "packing\\n" > "$output"',
                f"sleep {sleep}",
                *(["echo 'fake failure'", "exit 7"] if fail else []),
                'printf "packed environment content\\n" > "$output"',
                'echo "fake conda-pack finished"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def test_create_env_pack_active_environment_writes_sidecar(tmp_path: Path) -> None:
    executable = _fake_conda_pack(tmp_path)
    output = tmp_path / "caddforge dev.tar.gz"
    messages: list[str] = []

    result = env_pack.create_env_pack(
        output,
        conda_pack_executable=str(executable),
        emit=messages.append,
    )

    expected = hashlib.sha256(output.read_bytes()).hexdigest()
    assert result.sha256 == expected
    assert result.sidecar_path.read_text() == f"{expected}  {output.name}\n"
    assert env_pack.read_sha256_sidecar(output) == expected
    assert any("fake conda-pack starting" in message for message in messages)
    assert any("fake conda-pack stderr" in message for message in messages)
    assert any("Hashing:" in message for message in messages)
    assert any("slurm_env_pack_path:" in message for message in messages)

    result.sidecar_path.write_text(f"{expected}\n", encoding="utf-8")
    assert env_pack.read_sha256_sidecar(output) == expected


def test_conda_pack_builds_locally_and_publishes_content_only(
    tmp_path: Path, monkeypatch
) -> None:
    """CIFS destinations reject chmod/utime/copystat; conda-pack must not write there."""
    import os
    import shutil

    script = tmp_path / "conda-pack-local"
    record = tmp_path / "output-arg.txt"
    script.write_text(
        "#!/bin/bash\nset -euo pipefail\n"
        'while [[ $# -gt 0 ]]; do if [[ "$1" == "--output" ]]; then shift; output="$1"; fi; shift; done\n'
        f'printf "%s" "$output" > "{record}"\n'
        'printf "content\\n" > "$output"\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    destination = tmp_path / "share"
    destination.mkdir()
    staging = tmp_path / "local-tmp"
    staging.mkdir()
    monkeypatch.setenv("TMPDIR", str(staging))
    monkeypatch.setattr("tempfile.tempdir", None)

    def reject(original):
        def guarded(path, *args, **kwargs):
            if str(destination) in str(path):
                raise PermissionError("Operation not permitted")
            return original(path, *args, **kwargs)

        return guarded

    monkeypatch.setattr(os, "utime", reject(os.utime))
    monkeypatch.setattr(os, "chmod", reject(os.chmod))
    monkeypatch.setattr(shutil, "copystat", reject(shutil.copystat))
    result = env_pack.create_env_pack(
        destination / "env.tar.gz", conda_pack_executable=str(script), emit=lambda _: None
    )
    assert Path(record.read_text()).parent.parent == staging
    assert (destination / "env.tar.gz").read_bytes() == b"content\n"
    assert env_pack.read_sha256_sidecar(destination / "env.tar.gz") == result.sha256
    published = sorted(path.name for path in destination.iterdir() if not path.name.endswith(".caddforge-pack.lock"))
    assert published == ["env.tar.gz", "env.tar.gz.sha256"]
    assert not any(staging.iterdir())


@pytest.mark.parametrize(
    ("kwargs", "expected_args"),
    [
        ({"env_name": "named-env"}, ["--name", "named-env"]),
        ({"env_prefix": Path("environment-prefix")}, ["--prefix"]),
    ],
)
def test_create_env_pack_selectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, object],
    expected_args: list[str],
) -> None:
    executable = _fake_conda_pack(tmp_path)
    args_path = tmp_path / "args.txt"
    monkeypatch.setenv("CADD_FORGE_TEST_ARGS", str(args_path))
    output = tmp_path / "selected.tar.gz"

    env_pack.create_env_pack(
        output,
        conda_pack_executable=str(executable),
        emit=lambda _message: None,
        **kwargs,
    )

    arguments = args_path.read_text().splitlines()
    for expected in expected_args:
        assert expected in arguments
    if "env_prefix" in kwargs:
        assert str((Path.cwd() / "environment-prefix").resolve()) in arguments


@pytest.mark.parametrize("ignore_missing_files", [False, True])
def test_create_env_pack_forwards_ignore_missing_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ignore_missing_files: bool,
) -> None:
    executable = _fake_conda_pack(tmp_path)
    args_path = tmp_path / "args.txt"
    monkeypatch.setenv("CADD_FORGE_TEST_ARGS", str(args_path))

    env_pack.create_env_pack(
        tmp_path / "missing-files.tar.gz",
        ignore_missing_files=ignore_missing_files,
        conda_pack_executable=str(executable),
        emit=lambda _message: None,
    )

    arguments = args_path.read_text().splitlines()
    assert ("--ignore-missing-files" in arguments) is ignore_missing_files


@pytest.mark.parametrize("threads", [1, 8])
def test_create_env_pack_forwards_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threads: int
) -> None:
    executable = _fake_conda_pack(tmp_path)
    args_path = tmp_path / "args.txt"
    monkeypatch.setenv("CADD_FORGE_TEST_ARGS", str(args_path))

    env_pack.create_env_pack(
        tmp_path / "threads.tar.gz",
        threads=threads,
        conda_pack_executable=str(executable),
        emit=lambda _message: None,
    )

    arguments = args_path.read_text().splitlines()
    if threads == 1:
        assert "--n-threads" not in arguments
    else:
        assert arguments[arguments.index("--n-threads") + 1] == "8"
    with pytest.raises(ValueError, match="threads"):
        env_pack.create_env_pack(tmp_path / "bad.tar.gz", threads=0, emit=lambda _m: None)


def test_create_env_pack_requires_force_and_replaces_pair(tmp_path: Path) -> None:
    executable = _fake_conda_pack(tmp_path)
    output = tmp_path / "replace.tar.gz"
    sidecar = env_pack.sidecar_path_for(output)
    output.write_bytes(b"old archive")
    sidecar.write_text("old sidecar\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        env_pack.create_env_pack(
            output,
            conda_pack_executable=str(executable),
            emit=lambda _message: None,
        )

    result = env_pack.create_env_pack(
        output,
        force=True,
        conda_pack_executable=str(executable),
        emit=lambda _message: None,
    )
    assert output.read_bytes() != b"old archive"
    assert env_pack.read_sha256_sidecar(output) == result.sha256
    assert env_pack.packaging_lock_path_for(output).exists()


def test_create_env_pack_failure_preserves_existing_outputs(tmp_path: Path) -> None:
    executable = _fake_conda_pack(tmp_path, fail=True)
    output = tmp_path / "preserved.tar.gz"
    sidecar = env_pack.sidecar_path_for(output)
    output.write_bytes(b"old archive")
    sidecar.write_text("old sidecar\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="exit code 7"):
        env_pack.create_env_pack(
            output,
            force=True,
            conda_pack_executable=str(executable),
            emit=lambda _message: None,
        )

    assert output.read_bytes() == b"old archive"
    assert sidecar.read_text() == "old sidecar\n"
    assert not list(tmp_path.glob(".preserved.tar.gz.*.tar.gz"))


def test_create_env_pack_hash_failure_preserves_existing_outputs(
    tmp_path: Path, monkeypatch
) -> None:
    executable = _fake_conda_pack(tmp_path)
    output = tmp_path / "hash-preserved.tar.gz"
    sidecar = env_pack.sidecar_path_for(output)
    output.write_bytes(b"old archive")
    sidecar.write_text("old sidecar\n", encoding="utf-8")
    def fail_hash(*_args, **_kwargs):
        raise OSError("hash failed")

    monkeypatch.setattr(env_pack, "_hash_file_with_progress", fail_hash)

    with pytest.raises(OSError, match="hash failed"):
        env_pack.create_env_pack(
            output,
            force=True,
            conda_pack_executable=str(executable),
            emit=lambda _message: None,
        )

    assert output.read_bytes() == b"old archive"
    assert sidecar.read_text() == "old sidecar\n"


def test_sidecar_publication_failure_removes_stale_sidecar(
    tmp_path: Path, monkeypatch
) -> None:
    executable = _fake_conda_pack(tmp_path)
    output = tmp_path / "publication.tar.gz"
    sidecar = env_pack.sidecar_path_for(output)
    output.write_bytes(b"old archive")
    sidecar.write_text("old sidecar\n", encoding="utf-8")
    real_replace = env_pack.os.replace

    def fail_sidecar_replace(source, destination):
        if Path(destination) == sidecar:
            raise OSError("sidecar replace failed")
        real_replace(source, destination)

    monkeypatch.setattr(env_pack.os, "replace", fail_sidecar_replace)
    with pytest.raises(RuntimeError, match="sidecar could not be replaced"):
        env_pack.create_env_pack(
            output,
            force=True,
            conda_pack_executable=str(executable),
            emit=lambda _message: None,
        )

    assert output.read_bytes() != b"old archive"
    assert not sidecar.exists()


def test_create_env_pack_reports_quiet_heartbeat(tmp_path: Path, monkeypatch) -> None:
    executable = _fake_conda_pack(tmp_path, sleep=0.05)
    monkeypatch.setattr(env_pack, "_PACK_HEARTBEAT_INTERVAL_SECONDS", 0.01)
    messages: list[str] = []

    env_pack.create_env_pack(
        tmp_path / "heartbeat.tar.gz",
        conda_pack_executable=str(executable),
        emit=messages.append,
    )

    assert any("conda-pack is still running" in message for message in messages)
    assert any("archive size" in message for message in messages)


def test_run_streaming_coalesces_conda_pack_progress(tmp_path: Path) -> None:
    script = tmp_path / "progress-command"
    script.write_text(
        "#!/bin/bash\n"
        "printf '[####                                    ] | 10%% Completed | 1.0s\\r'\n"
        "printf '[########                                ] | 20%% Completed | 2.0s\\r'\n"
        "printf 'normal output\\n'\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    messages: list[str] = []
    progress: list[str] = []
    finishes: list[bool] = []

    env_pack._run_streaming(
        [str(script)],
        emit=messages.append,
        emit_progress=progress.append,
        finish_progress=lambda: finishes.append(True),
    )

    assert len(progress) == 2
    assert messages == ["normal output"]
    assert finishes == [True]


def test_create_env_pack_validation_and_missing_executable(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must end in .tar.gz"):
        env_pack.create_env_pack(tmp_path / "bad.zip", emit=lambda _message: None)
    with pytest.raises(ValueError, match="mutually exclusive"):
        env_pack.create_env_pack(
            tmp_path / "bad.tar.gz",
            env_name="one",
            env_prefix=tmp_path / "two",
            emit=lambda _message: None,
        )
    with pytest.raises(RuntimeError, match="Could not find"):
        env_pack.create_env_pack(
            tmp_path / "missing.tar.gz",
            conda_pack_executable="definitely-not-a-real-conda-pack",
            emit=lambda _message: None,
        )


def test_pack_env_cli_delegates_and_reports_errors(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_create(output, **kwargs):
        captured["output"] = output
        captured.update(kwargs)

    monkeypatch.setattr(main, "create_env_pack", fake_create)
    main.pack_env(
        tmp_path / "cli.tar.gz",
        name="dev",
        prefix=None,
        force=True,
        ignore_missing_files=True,
        threads=4,
    )
    assert captured["env_name"] == "dev"
    assert captured["force"] is True
    assert captured["ignore_missing_files"] is True
    assert captured["threads"] == 4
    assert callable(captured["emit_progress"])
    assert callable(captured["finish_progress"])

    def fail_create(*_args, **_kwargs):
        raise ValueError("bad")

    monkeypatch.setattr(main, "create_env_pack", fail_create)
    with pytest.raises(Exception) as exc_info:
        main.pack_env(
            tmp_path / "cli.tar.gz",
            name=None,
            prefix=None,
            force=False,
            ignore_missing_files=False,
            threads=1,
        )
    assert getattr(exc_info.value, "exit_code", None) == 1


@pytest.mark.parametrize("color", [False, True])
def test_pack_env_cli_help_includes_ignore_missing_files(
    color: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("typer.rich_utils.FORCE_TERMINAL", color)
    result = CliRunner().invoke(main.app, ["pack-env", "--help"], color=color)

    assert result.exit_code == 0
    assert "--ignore-missing-files" in Text.from_ansi(result.output).plain
