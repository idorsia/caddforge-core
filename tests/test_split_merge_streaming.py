"""Tests for streaming split and merge functions in the pipeline executor.

These tests verify that the streaming implementations produce correct output
for various chunk configurations and input sizes.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from caddforge.pipeline.executor import (
    _merge_csv,
    _merge_delimited,
    _split_collection_entries,
    _split_csv,
    _split_lines,
    _split_sdf,
    split_path,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)
    return path


def _write_sdf(path: Path, records: list[str]) -> Path:
    content = "".join(f"{name}\n  test\n\n$$$$\n" for name in records)
    path.write_text(content, encoding="utf-8")
    return path


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _read_tsv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle, delimiter="\t")]


def _count_sdf_records(path: Path) -> int:
    return path.read_text(encoding="utf-8").count("$$$$")


# ---------------------------------------------------------------------------
# _split_sdf tests
# ---------------------------------------------------------------------------


class TestSplitSdf:
    def test_split_by_chunk_size(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path / "input.sdf", ["mol-a", "mol-b", "mol-c", "mol-d", "mol-e"])
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = _split_sdf(sdf, target_dir, chunks=None, chunk_size=2)

        assert len(shards) == 3
        assert _count_sdf_records(shards[0]) == 2
        assert _count_sdf_records(shards[1]) == 2
        assert _count_sdf_records(shards[2]) == 1

    def test_split_by_chunks(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path / "input.sdf", ["mol-a", "mol-b", "mol-c", "mol-d"])
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = _split_sdf(sdf, target_dir, chunks=2, chunk_size=None)

        assert len(shards) == 2
        assert _count_sdf_records(shards[0]) == 2
        assert _count_sdf_records(shards[1]) == 2

    def test_single_record(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path / "input.sdf", ["only-one"])
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = _split_sdf(sdf, target_dir, chunks=None, chunk_size=5)

        assert len(shards) == 1
        assert _count_sdf_records(shards[0]) == 1

    def test_preserves_record_content(self, tmp_path: Path) -> None:
        sdf = tmp_path / "input.sdf"
        sdf.write_text(
            "mol-1\n  data line\nM  END\n> <score>\n-5.0\n\n$$$$\n"
            "mol-2\n  data line\nM  END\n> <score>\n-3.0\n\n$$$$\n",
            encoding="utf-8",
        )
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = _split_sdf(sdf, target_dir, chunks=None, chunk_size=1)

        assert len(shards) == 2
        content_0 = shards[0].read_text(encoding="utf-8")
        assert "mol-1" in content_0
        assert "-5.0" in content_0
        content_1 = shards[1].read_text(encoding="utf-8")
        assert "mol-2" in content_1
        assert "-3.0" in content_1

    def test_chunk_size_larger_than_file(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path / "input.sdf", ["a", "b"])
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = _split_sdf(sdf, target_dir, chunks=None, chunk_size=100)

        assert len(shards) == 1
        assert _count_sdf_records(shards[0]) == 2


# ---------------------------------------------------------------------------
# _split_csv tests
# ---------------------------------------------------------------------------


class TestSplitCsv:
    def test_split_by_chunk_size(self, tmp_path: Path) -> None:
        rows = [{"id": str(i), "val": f"v{i}"} for i in range(7)]
        csv_file = _write_csv(tmp_path / "input.csv", rows, ["id", "val"])
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = _split_csv(csv_file, target_dir, chunks=None, chunk_size=3)

        assert len(shards) == 3
        assert len(_read_csv_rows(shards[0])) == 3
        assert len(_read_csv_rows(shards[1])) == 3
        assert len(_read_csv_rows(shards[2])) == 1

    def test_split_by_chunks(self, tmp_path: Path) -> None:
        rows = [{"id": str(i), "val": f"v{i}"} for i in range(6)]
        csv_file = _write_csv(tmp_path / "input.csv", rows, ["id", "val"])
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = _split_csv(csv_file, target_dir, chunks=3, chunk_size=None)

        assert len(shards) == 3
        for shard in shards:
            assert len(_read_csv_rows(shard)) == 2

    def test_preserves_all_rows(self, tmp_path: Path) -> None:
        rows = [{"name": f"item-{i}", "score": str(i * 1.5)} for i in range(10)]
        csv_file = _write_csv(tmp_path / "input.csv", rows, ["name", "score"])
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = _split_csv(csv_file, target_dir, chunks=None, chunk_size=4)

        all_rows = []
        for shard in shards:
            all_rows.extend(_read_csv_rows(shard))
        assert len(all_rows) == 10
        assert [row["name"] for row in all_rows] == [f"item-{i}" for i in range(10)]

    def test_single_row(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path / "input.csv", [{"x": "1"}], ["x"])
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = _split_csv(csv_file, target_dir, chunks=None, chunk_size=10)

        assert len(shards) == 1
        assert _read_csv_rows(shards[0]) == [{"x": "1"}]


# ---------------------------------------------------------------------------
# _split_lines tests
# ---------------------------------------------------------------------------


class TestSplitLines:
    def test_split_by_chunk_size(self, tmp_path: Path) -> None:
        lines_file = tmp_path / "input.txt"
        lines_file.write_text("".join(f"line-{i}\n" for i in range(5)), encoding="utf-8")
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = _split_lines(lines_file, target_dir, chunks=None, chunk_size=2)

        assert len(shards) == 3
        assert shards[0].read_text(encoding="utf-8").splitlines() == ["line-0", "line-1"]
        assert shards[1].read_text(encoding="utf-8").splitlines() == ["line-2", "line-3"]
        assert shards[2].read_text(encoding="utf-8").splitlines() == ["line-4"]

    def test_split_by_chunks(self, tmp_path: Path) -> None:
        lines_file = tmp_path / "input.smiles"
        lines_file.write_text("CCO\nCCN\nCCC\nCO\n", encoding="utf-8")
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = _split_lines(lines_file, target_dir, chunks=2, chunk_size=None)

        assert len(shards) == 2
        assert shards[0].read_text(encoding="utf-8").splitlines() == ["CCO", "CCN"]
        assert shards[1].read_text(encoding="utf-8").splitlines() == ["CCC", "CO"]

    def test_preserves_suffix(self, tmp_path: Path) -> None:
        lines_file = tmp_path / "input.smi"
        lines_file.write_text("a\nb\n", encoding="utf-8")
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = _split_lines(lines_file, target_dir, chunks=None, chunk_size=1)

        for shard in shards:
            assert shard.suffix == ".smi"


# ---------------------------------------------------------------------------
# _split_collection_entries tests (TSV strategy)
# ---------------------------------------------------------------------------


class TestSplitCollectionEntries:
    def test_splits_single_file_by_chunk_size(self, tmp_path: Path) -> None:
        tsv = _write_tsv(tmp_path / "data.tsv", ["ID", "Smiles"], [["A", "CCO"], ["B", "CCN"], ["C", "CCC"]])
        target_dir = tmp_path / "shards"

        shards = _split_collection_entries(
            [str(tsv)],
            target_dir,
            item_path_field="path",
            chunks=None,
            chunk_size=2,
            strategy="tsv",
            resolve_path=lambda v: Path(v).resolve(),
        )

        assert len(shards) == 2
        # First shard has 2 rows
        rows_0 = _read_tsv_rows(shards[0][0])
        assert len(rows_0) == 2
        assert rows_0[0]["ID"] == "A"
        assert rows_0[1]["ID"] == "B"
        # Second shard has 1 row
        rows_1 = _read_tsv_rows(shards[1][0])
        assert len(rows_1) == 1
        assert rows_1[0]["ID"] == "C"

    def test_splits_multiple_files_by_chunks(self, tmp_path: Path) -> None:
        tsv_a = _write_tsv(tmp_path / "a.tsv", ["ID", "Val"], [["A1", "x"], ["A2", "y"], ["A3", "z"]])
        tsv_b = _write_tsv(tmp_path / "b.tsv", ["ID", "Val"], [["B1", "w"], ["B2", "v"]])
        target_dir = tmp_path / "shards"

        shards = _split_collection_entries(
            [str(tsv_a), str(tsv_b)],
            target_dir,
            item_path_field="path",
            chunks=2,
            chunk_size=None,
            strategy="tsv",
            resolve_path=lambda v: Path(v).resolve(),
        )

        # 5 rows / 2 chunks → chunk_size 3, so shard 0 has 3 rows, shard 1 has 2 rows
        assert len(shards) == 2
        # Flatten all rows from all entries in shard 0
        shard_0_rows = []
        for entry in shards[0]:
            shard_0_rows.extend(_read_tsv_rows(entry))
        assert len(shard_0_rows) == 3

        shard_1_rows = []
        for entry in shards[1]:
            shard_1_rows.extend(_read_tsv_rows(entry))
        assert len(shard_1_rows) == 2

    def test_dict_entries_preserve_extra_fields(self, tmp_path: Path) -> None:
        tsv_a = _write_tsv(tmp_path / "a.tsv", ["ID", "Smi"], [["A1", "CCO"], ["A2", "CCN"]])
        ref = tmp_path / "ref.sdf"
        ref.write_text("ref\n$$$$\n", encoding="utf-8")
        target_dir = tmp_path / "shards"

        entries = [{"path": str(tsv_a), "reference_query_sdf": str(ref)}]
        shards = _split_collection_entries(
            entries,
            target_dir,
            item_path_field="path",
            chunks=None,
            chunk_size=1,
            strategy="tsv",
            resolve_path=lambda v: Path(v).resolve(),
        )

        assert len(shards) == 2
        # Each shard entry should be a dict with the reference preserved
        for shard in shards:
            assert len(shard) == 1
            assert isinstance(shard[0], dict)
            assert shard[0]["reference_query_sdf"] == str(ref)
            assert Path(shard[0]["path"]).exists()

    def test_rejects_mismatched_headers(self, tmp_path: Path) -> None:
        tsv_a = _write_tsv(tmp_path / "a.tsv", ["ID", "Col1"], [["A1", "x"]])
        tsv_b = _write_tsv(tmp_path / "b.tsv", ["ID", "Col2"], [["B1", "y"]])
        target_dir = tmp_path / "shards"

        with pytest.raises(ValueError, match="identical headers"):
            _split_collection_entries(
                [str(tsv_a), str(tsv_b)],
                target_dir,
                item_path_field="path",
                chunks=None,
                chunk_size=10,
                strategy="tsv",
                resolve_path=lambda v: Path(v).resolve(),
            )

    def test_rejects_empty_data(self, tmp_path: Path) -> None:
        tsv = tmp_path / "empty.tsv"
        tsv.write_text("ID\tVal\n", encoding="utf-8")  # header only, no data
        target_dir = tmp_path / "shards"

        with pytest.raises(ValueError, match="no data rows"):
            _split_collection_entries(
                [str(tsv)],
                target_dir,
                item_path_field="path",
                chunks=None,
                chunk_size=5,
                strategy="tsv",
                resolve_path=lambda v: Path(v).resolve(),
            )

    def test_rejects_non_tsv_strategy(self, tmp_path: Path) -> None:
        tsv = _write_tsv(tmp_path / "data.tsv", ["ID"], [["A"]])
        target_dir = tmp_path / "shards"

        with pytest.raises(ValueError, match="tsv"):
            _split_collection_entries(
                [str(tsv)],
                target_dir,
                item_path_field="path",
                chunks=None,
                chunk_size=5,
                strategy="csv",
                resolve_path=lambda v: Path(v).resolve(),
            )

    def test_preserves_total_row_count_across_shards(self, tmp_path: Path) -> None:
        """All rows from inputs must appear exactly once across all shards."""
        tsv_a = _write_tsv(tmp_path / "a.tsv", ["ID"], [[f"A{i}"] for i in range(13)])
        tsv_b = _write_tsv(tmp_path / "b.tsv", ["ID"], [[f"B{i}"] for i in range(7)])
        target_dir = tmp_path / "shards"

        shards = _split_collection_entries(
            [str(tsv_a), str(tsv_b)],
            target_dir,
            item_path_field="path",
            chunks=None,
            chunk_size=5,
            strategy="tsv",
            resolve_path=lambda v: Path(v).resolve(),
        )

        all_ids: list[str] = []
        for shard in shards:
            for entry in shard:
                for row in _read_tsv_rows(entry):
                    all_ids.append(row["ID"])
        expected = [f"A{i}" for i in range(13)] + [f"B{i}" for i in range(7)]
        assert all_ids == expected


# ---------------------------------------------------------------------------
# _merge_csv tests
# ---------------------------------------------------------------------------


class TestMergeCsv:
    def test_merges_consistent_headers(self, tmp_path: Path) -> None:
        shard_a = _write_csv(tmp_path / "a.csv", [{"x": "1", "y": "a"}], ["x", "y"])
        shard_b = _write_csv(tmp_path / "b.csv", [{"x": "2", "y": "b"}, {"x": "3", "y": "c"}], ["x", "y"])
        target = tmp_path / "merged.csv"

        _merge_csv([shard_a, shard_b], target)

        rows = _read_csv_rows(target)
        assert len(rows) == 3
        assert rows[0] == {"x": "1", "y": "a"}
        assert rows[2] == {"x": "3", "y": "c"}

    def test_merges_superset_headers(self, tmp_path: Path) -> None:
        shard_a = _write_csv(tmp_path / "a.csv", [{"x": "1"}], ["x"])
        shard_b = _write_csv(tmp_path / "b.csv", [{"x": "2", "extra": "e"}], ["x", "extra"])
        target = tmp_path / "merged.csv"

        _merge_csv([shard_a, shard_b], target)

        rows = _read_csv_rows(target)
        assert len(rows) == 2
        assert rows[0] == {"x": "1", "extra": ""}
        assert rows[1] == {"x": "2", "extra": "e"}

    def test_creates_parent_directory(self, tmp_path: Path) -> None:
        shard = _write_csv(tmp_path / "s.csv", [{"a": "1"}], ["a"])
        target = tmp_path / "nested" / "dir" / "merged.csv"

        _merge_csv([shard], target)

        assert target.exists()
        assert _read_csv_rows(target) == [{"a": "1"}]


# ---------------------------------------------------------------------------
# _merge_delimited tests
# ---------------------------------------------------------------------------


class TestMergeDelimited:
    def test_merges_tsv_files(self, tmp_path: Path) -> None:
        shard_a = _write_tsv(tmp_path / "a.tsv", ["ID", "Score"], [["A", "1.0"], ["B", "2.0"]])
        shard_b = _write_tsv(tmp_path / "b.tsv", ["ID", "Score"], [["C", "3.0"]])
        target = tmp_path / "merged.tsv"

        _merge_delimited([shard_a, shard_b], target, delimiter="\t")

        rows = _read_tsv_rows(target)
        assert len(rows) == 3
        assert rows[0] == {"ID": "A", "Score": "1.0"}
        assert rows[2] == {"ID": "C", "Score": "3.0"}

    def test_rejects_mismatched_headers(self, tmp_path: Path) -> None:
        shard_a = _write_tsv(tmp_path / "a.tsv", ["ID", "Score"], [["A", "1"]])
        shard_b = _write_tsv(tmp_path / "b.tsv", ["ID", "Value"], [["B", "2"]])
        target = tmp_path / "merged.tsv"

        with pytest.raises(ValueError, match="different headers"):
            _merge_delimited([shard_a, shard_b], target, delimiter="\t")

    def test_rejects_empty_inputs(self, tmp_path: Path) -> None:
        target = tmp_path / "merged.tsv"

        with pytest.raises(ValueError, match="without a header"):
            _merge_delimited([], target, delimiter="\t")

    def test_preserves_row_order(self, tmp_path: Path) -> None:
        shards = []
        for i in range(4):
            shard = _write_tsv(
                tmp_path / f"shard_{i}.tsv",
                ["ID"],
                [[f"row-{i}-{j}"] for j in range(3)],
            )
            shards.append(shard)
        target = tmp_path / "merged.tsv"

        _merge_delimited(shards, target, delimiter="\t")

        rows = _read_tsv_rows(target)
        assert len(rows) == 12
        assert rows[0]["ID"] == "row-0-0"
        assert rows[3]["ID"] == "row-1-0"
        assert rows[11]["ID"] == "row-3-2"


# ---------------------------------------------------------------------------
# split_path integration (auto-detect strategy)
# ---------------------------------------------------------------------------


class TestSplitPath:
    def test_auto_detects_sdf(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path / "molecules.sdf", ["a", "b", "c"])
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = split_path(sdf, target_dir, chunks=None, chunk_size=2)

        assert len(shards) == 2
        assert _count_sdf_records(shards[0]) == 2
        assert _count_sdf_records(shards[1]) == 1

    def test_auto_detects_csv(self, tmp_path: Path) -> None:
        csv_file = _write_csv(tmp_path / "data.csv", [{"a": "1"}, {"a": "2"}], ["a"])
        target_dir = tmp_path / "shards"
        target_dir.mkdir()

        shards = split_path(csv_file, target_dir, chunks=None, chunk_size=1)

        assert len(shards) == 2


# ---------------------------------------------------------------------------
# Gzip-aware split/merge (gz sources -> gz shards; plain -> gz merge target)
# ---------------------------------------------------------------------------


import gzip  # noqa: E402

import caddforge.pipeline.executor as executor_module  # noqa: E402
from caddforge.core.compression import is_gzip_file, smart_open  # noqa: E402
from caddforge.pipeline.executor import _merge_delimited as _merge_delim  # noqa: E402


class TestGzipSplitMerge:
    def _write_csv_gz(self, path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> Path:
        with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_split_csv_gz_source_yields_compressed_shards(self, tmp_path: Path) -> None:
        rows = [{"id": str(i), "v": str(i * 2)} for i in range(5)]
        src = self._write_csv_gz(tmp_path / "in.csv.gz", rows, ["id", "v"])
        target_dir = tmp_path / "shards"

        shards = split_path(src, target_dir, chunks=None, chunk_size=2, strategy="auto")

        assert len(shards) == 3
        for shard in shards:
            assert shard.name.endswith(".csv.gz")
            assert is_gzip_file(shard)
        merged = []
        for shard in shards:
            with smart_open(shard, "r", encoding="utf-8", newline="") as handle:
                merged.extend(dict(row) for row in csv.DictReader(handle))
        assert merged == rows

    def test_fixed_size_csv_gzip_scatter_reads_source_once(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        rows = [{"id": str(index)} for index in range(5)]
        src = self._write_csv_gz(tmp_path / "in.csv.gz", rows, ["id"])
        source_reads = 0
        real_smart_open = executor_module.smart_open

        def counting_open(path, mode="r", **kwargs):
            nonlocal source_reads
            if Path(path) == src and mode.startswith("r"):
                source_reads += 1
            return real_smart_open(path, mode, **kwargs)

        monkeypatch.setattr(executor_module, "smart_open", counting_open)

        shards = split_path(src, tmp_path / "shards", chunks=None, chunk_size=2)

        assert source_reads == 1
        assert len(shards) == 3
        assert all(is_gzip_file(shard) for shard in shards)

    def test_split_sdf_gz_source_yields_compressed_shards(self, tmp_path: Path) -> None:
        content = "".join(f"mol-{i}\n  x\n\n$$$$\n" for i in range(4))
        src = tmp_path / "in.sdf.gz"
        with gzip.open(src, "wt", encoding="utf-8") as handle:
            handle.write(content)

        shards = split_path(src, tmp_path / "shards", chunks=None, chunk_size=2, strategy="auto")

        assert len(shards) == 2
        for shard in shards:
            assert shard.name.endswith(".sdf.gz")
            assert is_gzip_file(shard)
        total = 0
        for shard in shards:
            with smart_open(shard, "r", encoding="utf-8") as handle:
                total += handle.read().count("$$$$")
        assert total == 4

    def test_split_tsv_gz_lines_strategy_yields_compressed_tsv_shards(self, tmp_path: Path) -> None:
        src = tmp_path / "in.tsv.gz"
        with gzip.open(src, "wt", encoding="utf-8") as handle:
            handle.write("a\tb\n1\t2\n3\t4\n5\t6\n")

        shards = split_path(src, tmp_path / "shards", chunks=None, chunk_size=2, strategy="lines")

        for shard in shards:
            assert shard.name.endswith(".tsv.gz")
            assert is_gzip_file(shard)

    def test_fixed_size_tsv_gzip_scatter_reads_source_once(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        src = tmp_path / "input.tsv.gz"
        with gzip.open(src, "wt", encoding="utf-8") as handle:
            handle.write("id\tvalue\n")
            for index in range(10):
                handle.write(f"{index}\tvalue-{index}\n")
        source_reads = 0
        real_smart_open = executor_module.smart_open

        def counting_open(path, mode="r", **kwargs):
            nonlocal source_reads
            if Path(path) == src and mode.startswith("r"):
                source_reads += 1
            return real_smart_open(path, mode, **kwargs)

        monkeypatch.setattr(executor_module, "smart_open", counting_open)

        shards = split_path(
            src,
            tmp_path / "shards",
            chunks=None,
            chunk_size=3,
            strategy="tsv",
        )

        assert source_reads == 1
        assert len(shards) == 4
        assert all(is_gzip_file(shard) for shard in shards)

    def test_merge_delimited_to_gz_target(self, tmp_path: Path) -> None:
        a = _write_tsv(tmp_path / "a.tsv", ["id", "v"], [["1", "x"], ["2", "y"]])
        b = _write_tsv(tmp_path / "b.tsv", ["id", "v"], [["3", "z"]])
        target = tmp_path / "merged.tsv.gz"

        _merge_delim([a, b], target, delimiter="\t")

        assert is_gzip_file(target)
        with gzip.open(target, "rt", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        assert [row["id"] for row in rows] == ["1", "2", "3"]
