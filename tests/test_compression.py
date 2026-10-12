"""Unit tests for caddforge.core.compression."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from caddforge.core.compression import (
    finalize_output,
    is_gzip_file,
    is_gzip_path,
    logical_name,
    logical_suffix,
    materialize_uncompressed,
    smart_open,
    strip_gz,
    with_gz,
)


@pytest.mark.parametrize(
    "name,expected",
    [
        ("a.sdf.gz", True),
        ("a.tsv.gz", True),
        ("a.csv.gz", True),
        ("a.GZ", True),
        ("a.sdf", False),
        ("a.sdfgz", False),  # Glide single-token convention is not a gz boundary
    ],
)
def test_is_gzip_path(name: str, expected: bool) -> None:
    assert is_gzip_path(name) is expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("x/a.sdf.gz", ".sdf"),
        ("x/a.tsv.gz", ".tsv"),
        ("x/a.csv.gz", ".csv"),
        ("x/a.csv", ".csv"),
        ("x/a.sdfgz", ".sdfgz"),
    ],
)
def test_logical_suffix(name: str, expected: str) -> None:
    assert logical_suffix(name) == expected


def test_strip_and_with_gz_roundtrip() -> None:
    assert strip_gz("a.sdf.gz") == Path("a.sdf")
    assert strip_gz("a.sdf") == Path("a.sdf")
    assert with_gz("a.sdf") == Path("a.sdf.gz")
    assert with_gz("a.sdf.gz") == Path("a.sdf.gz")
    assert logical_name("d/a.tsv.gz") == "a.tsv"


def test_smart_open_plain_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "plain.tsv"
    with smart_open(p, "w") as fh:
        fh.write("h\n1\n")
    assert not is_gzip_file(p)
    with smart_open(p, "r") as fh:
        assert fh.read() == "h\n1\n"


def test_smart_open_gzip_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "data.tsv.gz"
    with smart_open(p, "w") as fh:
        fh.write("h\n1\n")
    # File on disk is real gzip.
    assert is_gzip_file(p)
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        assert fh.read() == "h\n1\n"
    # And smart_open reads it back transparently.
    with smart_open(p, "r") as fh:
        assert fh.read() == "h\n1\n"


def test_materialize_uncompressed_passthrough_for_plain(tmp_path: Path) -> None:
    p = tmp_path / "plain.sdf"
    p.write_text("mol\n$$$$\n", encoding="utf-8")
    with materialize_uncompressed(p) as plain:
        assert plain == p  # unchanged
        assert plain.exists()


def test_materialize_uncompressed_decompresses_and_cleans_up(tmp_path: Path) -> None:
    src = tmp_path / "ligands.sdf.gz"
    with gzip.open(src, "wt", encoding="utf-8") as fh:
        fh.write("mol\n$$$$\n")
    seen: Path | None = None
    with materialize_uncompressed(src) as plain:
        seen = plain
        assert plain != src
        assert plain.suffix == ".sdf"  # logical suffix preserved
        assert plain.read_text(encoding="utf-8") == "mol\n$$$$\n"
        assert not is_gzip_file(plain)
    # Temp file removed after the context exits.
    assert seen is not None and not seen.exists()


def test_finalize_output_plain_requested_is_noop(tmp_path: Path) -> None:
    produced = tmp_path / "out.csv"
    produced.write_text("a,b\n1,2\n", encoding="utf-8")
    final = finalize_output(produced, produced)
    assert final == produced
    assert produced.read_text(encoding="utf-8") == "a,b\n1,2\n"


def test_finalize_output_gzips_plain_and_removes_intermediate(tmp_path: Path) -> None:
    produced = tmp_path / "out.csv"
    produced.write_text("a,b\n1,2\n", encoding="utf-8")
    requested = tmp_path / "out.csv.gz"
    final = finalize_output(produced, requested)
    assert final == requested
    assert is_gzip_file(requested)
    with gzip.open(requested, "rt", encoding="utf-8") as fh:
        assert fh.read() == "a,b\n1,2\n"
    assert not produced.exists()  # plain intermediate cleaned up


def test_finalize_output_does_not_double_compress(tmp_path: Path) -> None:
    # Tool already wrote gzip content, even though name lacks .gz.
    produced = tmp_path / "already.bin"
    with gzip.open(produced, "wt", encoding="utf-8") as fh:
        fh.write("payload\n")
    requested = tmp_path / "final.csv.gz"
    final = finalize_output(produced, requested)
    assert final == requested
    # Content is still singly-compressed and readable.
    with gzip.open(requested, "rt", encoding="utf-8") as fh:
        assert fh.read() == "payload\n"


def test_finalize_output_can_compress_plain_file_in_place(tmp_path: Path) -> None:
    target = tmp_path / "final.csv.gz"
    target.write_text("a,b\n1,2\n", encoding="utf-8")

    finalize_output(target, target)

    with gzip.open(target, "rt", encoding="utf-8") as fh:
        assert fh.read() == "a,b\n1,2\n"


def test_finalize_output_preserves_existing_destination_on_failure(
    monkeypatch, tmp_path: Path
) -> None:
    produced = tmp_path / "plain.csv"
    produced.write_text("new\n", encoding="utf-8")
    requested = tmp_path / "final.csv.gz"
    with gzip.open(requested, "wt", encoding="utf-8") as fh:
        fh.write("old\n")

    class BrokenGzipFile:
        def __init__(self, *args, **kwargs):
            raise OSError("compression failed")

    monkeypatch.setattr("caddforge.core.compression.gzip.GzipFile", BrokenGzipFile)

    with pytest.raises(OSError, match="compression failed"):
        finalize_output(produced, requested)

    assert produced.read_text(encoding="utf-8") == "new\n"
    monkeypatch.undo()
    with gzip.open(requested, "rt", encoding="utf-8") as fh:
        assert fh.read() == "old\n"
