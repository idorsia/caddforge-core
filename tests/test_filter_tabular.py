"""Tests for the enhanced ``filter.tabular`` built-in stage."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from caddforge.core.artifacts import ArtifactKind, ArtifactRef
from caddforge.pipeline.filters import run_builtin_stage


def _write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _read_delimited(path: Path, delimiter: str) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def test_reads_raw_tsv_input_path_filters_and_writes_tsv(tmp_path: Path) -> None:
    source = tmp_path / "reinvent_export.tsv"
    header = ["Structure [idcode]", "Name", "Score"]
    _write_tsv(
        source,
        header,
        [
            ["idc_a", "mol-a", "0.90"],
            ["idc_b", "mol-b", "0.50"],
            ["idc_c", "mol-c", "0.75"],
            ["idc_d", "mol-d", "0.10"],
        ],
    )

    outputs = run_builtin_stage(
        stage_type="filter.tabular",
        stage_id="score_filter",
        config={
            "input_path": str(source),
            "output_name": "filtered.tsv",
            "filters": [{"column": "Score", "op": ">=", "value": 0.75}],
        },
        inputs={},
        output_dir=tmp_path / "stage",
    )

    out_path = outputs["filtered_table"].primary_path()
    assert out_path.name == "filtered.tsv"
    assert outputs["filtered_table"].kind == ArtifactKind.TABULAR_SCORES

    # Output must be tab-delimited and NOT comma-delimited.
    raw = out_path.read_text(encoding="utf-8")
    assert "\t" in raw
    header_line = raw.splitlines()[0]
    assert header_line.split("\t") == header
    assert "," not in raw

    rows = _read_delimited(out_path, "\t")
    # Only rows with Score >= 0.75 retained (0.90 and 0.75).
    assert [row["Name"] for row in rows] == ["mol-a", "mol-c"]
    # Bracketed header column preserved exactly and round-trips.
    assert all("Structure [idcode]" in row for row in rows)
    assert [row["Structure [idcode]"] for row in rows] == ["idc_a", "idc_c"]


def test_reads_raw_csv_input_path_and_writes_csv(tmp_path: Path) -> None:
    source = tmp_path / "scores.csv"
    _write_csv(
        source,
        ["ligand", "Score"],
        [["lig-a", "0.9"], ["lig-b", "0.4"], ["lig-c", "0.8"]],
    )

    outputs = run_builtin_stage(
        stage_type="filter.tabular",
        stage_id="score_filter",
        config={
            "input_path": str(source),
            "output_name": "filtered.csv",
            "filters": [{"column": "Score", "op": ">=", "value": 0.75}],
        },
        inputs={},
        output_dir=tmp_path / "stage",
    )

    out_path = outputs["filtered_table"].primary_path()
    assert out_path.name == "filtered.csv"
    raw = out_path.read_text(encoding="utf-8")
    assert "\t" not in raw
    rows = _read_delimited(out_path, ",")
    assert [row["ligand"] for row in rows] == ["lig-a", "lig-c"]


def test_tsv_table_artifact_is_auto_detected(tmp_path: Path) -> None:
    table_path = tmp_path / "poses.tsv"
    _write_tsv(
        table_path,
        ["ligand", "Score"],
        [["lig-a", "0.9"], ["lig-b", "0.2"], ["lig-c", "0.76"]],
    )

    outputs = run_builtin_stage(
        stage_type="filter.tabular",
        stage_id="score_filter",
        config={
            "output_name": "filtered.tsv",
            "filters": [{"column": "Score", "op": ">=", "value": 0.75}],
        },
        inputs={
            "table": ArtifactRef(
                id="poses",
                kind=ArtifactKind.TABULAR_SCORES,
                producer_stage_id="dock",
                path=table_path,
            )
        },
        output_dir=tmp_path / "stage",
    )

    rows = _read_delimited(outputs["filtered_table"].primary_path(), "\t")
    assert [row["ligand"] for row in rows] == ["lig-a", "lig-c"]


def test_both_table_and_input_path_raises(tmp_path: Path) -> None:
    table_path = tmp_path / "poses.tsv"
    _write_tsv(table_path, ["ligand", "Score"], [["lig-a", "0.9"]])
    source = tmp_path / "raw.tsv"
    _write_tsv(source, ["ligand", "Score"], [["lig-b", "0.8"]])

    with pytest.raises(ValueError, match="not both"):
        run_builtin_stage(
            stage_type="filter.tabular",
            stage_id="score_filter",
            config={"input_path": str(source)},
            inputs={
                "table": ArtifactRef(
                    id="poses",
                    kind=ArtifactKind.TABULAR_SCORES,
                    producer_stage_id="dock",
                    path=table_path,
                )
            },
            output_dir=tmp_path / "stage",
        )


def test_missing_table_and_input_path_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires either"):
        run_builtin_stage(
            stage_type="filter.tabular",
            stage_id="score_filter",
            config={},
            inputs={},
            output_dir=tmp_path / "stage",
        )


def test_relative_input_path_resolved_against_base_dir(tmp_path: Path) -> None:
    spec_dir = tmp_path / "spec"
    spec_dir.mkdir()
    source = spec_dir / "raw.tsv"
    _write_tsv(source, ["ligand", "Score"], [["lig-a", "0.9"], ["lig-b", "0.2"]])

    outputs = run_builtin_stage(
        stage_type="filter.tabular",
        stage_id="score_filter",
        config={
            "input_path": "raw.tsv",
            "output_name": "filtered.tsv",
            "filters": [{"column": "Score", "op": ">=", "value": 0.75}],
        },
        inputs={},
        output_dir=tmp_path / "stage",
        base_dir=spec_dir,
    )

    rows = _read_delimited(outputs["filtered_table"].primary_path(), "\t")
    assert [row["ligand"] for row in rows] == ["lig-a"]


def test_relative_input_path_does_not_fall_back_to_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec_dir = tmp_path / "spec"
    spec_dir.mkdir()
    launch_dir = tmp_path / "launch"
    launch_dir.mkdir()
    _write_tsv(
        launch_dir / "raw.tsv",
        ["ligand", "Score"],
        [["wrong-input", "0.9"]],
    )
    monkeypatch.chdir(launch_dir)

    with pytest.raises(FileNotFoundError, match=str(spec_dir / "raw.tsv")):
        run_builtin_stage(
            stage_type="filter.tabular",
            stage_id="score_filter",
            config={"input_path": "raw.tsv"},
            inputs={},
            output_dir=tmp_path / "stage",
            base_dir=spec_dir,
        )


def test_explicit_delimiter_overrides_extension(tmp_path: Path) -> None:
    # File has a .txt extension but is tab-delimited; explicit input_delimiter wins.
    source = tmp_path / "raw.txt"
    _write_tsv(source, ["ligand", "Score"], [["lig-a", "0.9"], ["lig-b", "0.1"]])

    outputs = run_builtin_stage(
        stage_type="filter.tabular",
        stage_id="score_filter",
        config={
            "input_path": str(source),
            "input_delimiter": "\t",
            "output_name": "filtered.out",
            "output_delimiter": "\t",
            "filters": [{"column": "Score", "op": ">=", "value": 0.75}],
        },
        inputs={},
        output_dir=tmp_path / "stage",
    )

    rows = _read_delimited(outputs["filtered_table"].primary_path(), "\t")
    assert [row["ligand"] for row in rows] == ["lig-a"]


def test_filter_reads_gzipped_tsv_input(tmp_path: Path) -> None:
    import gzip

    source = tmp_path / "export.tsv.gz"
    with gzip.open(source, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["Name", "Score"])
        writer.writerows([["a", "0.9"], ["b", "0.1"]])

    outputs = run_builtin_stage(
        stage_type="filter.tabular",
        stage_id="f",
        config={
            "input_path": str(source),
            "output_name": "kept.tsv",
            "filters": [{"column": "Score", "op": ">=", "value": 0.5}],
        },
        inputs={},
        output_dir=tmp_path / "stage",
    )

    out_path = outputs["filtered_table"].primary_path()
    rows = _read_delimited(out_path, "\t")
    assert [row["Name"] for row in rows] == ["a"]


def test_filter_writes_gzipped_tsv_output(tmp_path: Path) -> None:
    import gzip

    from caddforge.core.compression import is_gzip_file

    source = tmp_path / "in.tsv"
    _write_tsv(source, ["Name", "Score"], [["a", "0.9"], ["b", "0.1"]])

    outputs = run_builtin_stage(
        stage_type="filter.tabular",
        stage_id="f",
        config={
            "input_path": str(source),
            "output_name": "kept.tsv.gz",
            "filters": [{"column": "Score", "op": ">=", "value": 0.5}],
        },
        inputs={},
        output_dir=tmp_path / "stage",
    )

    out_path = outputs["filtered_table"].primary_path()
    assert out_path.name == "kept.tsv.gz"
    assert is_gzip_file(out_path)
    with gzip.open(out_path, "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [row["Name"] for row in rows] == ["a"]


def test_filter_gz_roundtrip_csv(tmp_path: Path) -> None:
    import gzip

    from caddforge.core.compression import is_gzip_file

    source = tmp_path / "in.csv.gz"
    with gzip.open(source, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Name", "Score"])
        writer.writerows([["a", "0.9"], ["b", "0.1"]])

    outputs = run_builtin_stage(
        stage_type="filter.tabular",
        stage_id="f",
        config={
            "input_path": str(source),
            "output_name": "kept.csv.gz",
            "filters": [{"column": "Score", "op": ">=", "value": 0.5}],
        },
        inputs={},
        output_dir=tmp_path / "stage",
    )

    out_path = outputs["filtered_table"].primary_path()
    assert is_gzip_file(out_path)
    with gzip.open(out_path, "rt", encoding="utf-8", newline="") as handle:
        raw = handle.read()
    assert "\t" not in raw  # comma-delimited
    assert raw.splitlines()[1:] == ["a,0.9"]
