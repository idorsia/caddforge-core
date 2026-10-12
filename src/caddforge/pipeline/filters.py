"""Built-in pipeline stages for generic filtering and ranking."""

from __future__ import annotations

import ast
import csv
import gzip
import json
import operator
import re
import shutil
from pathlib import Path
from typing import Any, Iterable

from caddforge.core.artifacts import ArtifactKind, ArtifactRef
from caddforge.core.compression import logical_suffix, smart_open


_ALLOWED_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_ALLOWED_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_ALLOWED_COMPARE_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_FILTER_OPS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "in": lambda actual, expected: actual in expected,
    "not in": lambda actual, expected: actual not in expected,
}
_SDF_COUNTS_LINE_RE = re.compile(r"^\s*(\d+)\s+(\d+)\s+.*(?:V2000|V3000)?\s*$")


def run_builtin_stage(
    *,
    stage_id: str,
    stage_type: str,
    config: dict[str, Any],
    inputs: dict[str, ArtifactRef],
    output_dir: Path,
    base_dir: Path | None = None,
) -> dict[str, ArtifactRef]:
    """Run a core built-in pipeline stage.

    Args:
        base_dir: Directory used to resolve relative file paths supplied via
            config (e.g. ``filter.tabular``'s ``input_path``). Usually the
            pipeline spec directory. When ``None``, relative paths are resolved
            against the current working directory.
    """
    if stage_type == "filter.tabular":
        return _run_tabular_filter(
            stage_id=stage_id,
            config=config,
            inputs=inputs,
            output_dir=output_dir,
            base_dir=base_dir,
        )
    if stage_type == "filter.molecules":
        return _run_molecule_filter(
            stage_id=stage_id, config=config, inputs=inputs, output_dir=output_dir
        )
    if stage_type == "poses.extract":
        return _run_pose_extractor(
            stage_id=stage_id, config=config, inputs=inputs, output_dir=output_dir
        )
    if stage_type == "molecules.hydrogenate":
        return _run_molecule_hydrogenation(
            stage_id=stage_id, config=config, inputs=inputs, output_dir=output_dir
        )
    if stage_type == "results.collect":
        return _run_results_collect(
            stage_id=stage_id, config=config, inputs=inputs, output_dir=output_dir
        )
    raise ValueError(f"Unknown built-in pipeline stage type: {stage_type}")


def _run_tabular_filter(
    *,
    stage_id: str,
    config: dict[str, Any],
    inputs: dict[str, ArtifactRef],
    output_dir: Path,
    base_dir: Path | None = None,
) -> dict[str, ArtifactRef]:
    table = inputs.get("table")
    input_path_cfg = config.get("input_path")
    if table is not None and input_path_cfg is not None:
        raise ValueError(
            "filter.tabular accepts either a 'table' input artifact or an 'input_path' "
            "config value, not both."
        )
    if table is None and input_path_cfg is None:
        raise ValueError(
            "filter.tabular requires either a 'table' input artifact or an 'input_path' "
            "config value."
        )

    ids_table = inputs.get("ids")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_name = str(config.get("output_name", "filtered_scores.csv"))
    output_path = output_dir / output_name

    input_delimiter = config.get("input_delimiter")
    input_delimiter = str(input_delimiter) if input_delimiter is not None else None

    if table is not None:
        rows = _read_csv_artifact(table, delimiter=input_delimiter)
    else:
        source_path = _resolve_input_path(str(input_path_cfg), base_dir)
        rows = _read_delimited_file(source_path, delimiter=input_delimiter)
    if ids_table is not None:
        id_column = str(config.get("id_column", "ligand"))
        ids_column = str(config.get("ids_column", id_column))
        ids = {
            str(row.get(ids_column, "")).strip()
            for row in _read_csv_artifact(ids_table)
            if str(row.get(ids_column, "")).strip()
        }
        rows = [row for row in rows if str(row.get(id_column, "")).strip() in ids]
    derived = dict(config.get("derive", {}) or {})
    filters = list(config.get("filters", []) or [])
    where = config.get("where")
    for row in rows:
        env = {key: _coerce_scalar(value) for key, value in row.items()}
        for name, expression in derived.items():
            value = _safe_eval(str(expression), {**row, **env})
            row[name] = _format_scalar(value)
            env[name] = value

    rows = [row for row in rows if _row_matches(row, filters=filters, where=where)]

    sort_by = config.get("sort_by")
    if sort_by:
        rows.sort(
            key=lambda row: _sort_key(row.get(str(sort_by))),
            reverse=not bool(config.get("ascending", True)),
        )

    group_by = config.get("group_by")
    top_n_per_group = config.get("top_n_per_group")
    if group_by and top_n_per_group is not None:
        rows = _top_n_per_group(
            rows,
            group_by=str(group_by),
            top_n=int(top_n_per_group),
        )

    top_n = config.get("top_n")
    if top_n is not None:
        rows = rows[: int(top_n)]

    columns = list(config.get("columns", []) or [])
    fieldnames = columns if columns else _fieldnames(rows, preferred=[])
    output_delimiter = config.get("output_delimiter")
    if output_delimiter is not None:
        write_delimiter = str(output_delimiter)
    else:
        write_delimiter = _write_delimiter_for_name(output_name)
    _write_csv(output_path, rows, fieldnames, delimiter=write_delimiter)
    return {
        "filtered_table": ArtifactRef(
            id=f"{stage_id}.filtered_table",
            kind=ArtifactKind.TABULAR_SCORES,
            producer_stage_id=stage_id,
            path=output_path,
            metadata={"rows": len(rows)},
        )
    }


def _run_pose_extractor(
    *,
    stage_id: str,
    config: dict[str, Any],
    inputs: dict[str, ArtifactRef],
    output_dir: Path,
) -> dict[str, ArtifactRef]:
    poses = _require_input(inputs, "poses")
    table = inputs.get("table")
    output_dir.mkdir(parents=True, exist_ok=True)
    pose_dir = output_dir / "poses"
    pose_dir.mkdir(parents=True, exist_ok=True)

    ligand_column = str(config.get("ligand_column", "ligand"))
    path_column = str(config.get("path_column") or "")
    score_column = str(config.get("score_column") or "")
    output_name = str(config.get("output_name", "pose_manifest.csv"))

    table_rows = _read_csv_artifact(table) if table is not None else []
    if not path_column:
        path_column = _detect_path_column(table_rows) or "pose_file"

    pose_sources = _pose_source_paths(poses, table_rows=table_rows, path_column=path_column)
    table_index = _index_pose_table_rows(
        table_rows,
        ligand_column=ligand_column,
        path_column=path_column,
        source_paths=pose_sources,
    )

    manifest_rows: list[dict[str, Any]] = []
    retained_paths: list[Path] = []
    ligand_counts: dict[str, int] = {}
    for source_path in pose_sources:
        for record_index, record in enumerate(_iter_sdf_records_from_path(source_path), start=1):
            if not record.strip():
                continue
            title = _extract_sdf_title(record) or source_path.stem
            ligand = _match_ligand_name(
                title=title,
                source_path=source_path,
                table_index=table_index,
                ligand_column=ligand_column,
            )
            ligand_counts[ligand] = ligand_counts.get(ligand, 0) + 1
            pose_rank = ligand_counts[ligand]
            pose_id = f"{_sanitize_filename(ligand)}__pose_{pose_rank:04d}"
            target = _deduplicated_target(pose_dir / f"{pose_id}.sdf")
            target.write_text(_normalize_sdf_record_header(record), encoding="utf-8")
            retained_paths.append(target)

            metadata = _metadata_for_pose(
                ligand=ligand,
                title=title,
                source_path=source_path,
                record_index=record_index,
                table_index=table_index,
            )
            row: dict[str, Any] = {
                **metadata,
                "ligand": ligand,
                "pose_id": pose_id,
                "pose_rank": pose_rank,
                "pose_file": str(target),
                "source_pose_file": str(source_path),
                "source_record_index": record_index,
            }
            if score_column and score_column not in row:
                score = _extract_sdf_property(record, score_column)
                if score is not None:
                    row[score_column] = score
            manifest_rows.append(row)

    sort_by = config.get("sort_by")
    if sort_by:
        manifest_rows.sort(
            key=lambda row: _sort_key(row.get(str(sort_by))),
            reverse=not bool(config.get("ascending", True)),
        )
    top_n_per_ligand = config.get("top_n_per_ligand")
    if top_n_per_ligand is not None:
        manifest_rows = _top_n_per_group(
            manifest_rows,
            group_by="ligand",
            top_n=int(top_n_per_ligand),
        )
        retained_paths = [Path(str(row["pose_file"])) for row in manifest_rows]

    manifest_path = output_dir / output_name
    fieldnames = _fieldnames(
        manifest_rows,
        preferred=[
            "ligand",
            "pose_id",
            "pose_rank",
            "pose_file",
            "source_pose_file",
            "source_record_index",
        ],
    )
    _write_csv(manifest_path, manifest_rows, fieldnames)
    return {
        "manifest": ArtifactRef(
            id=f"{stage_id}.manifest",
            kind=ArtifactKind.POSE_MANIFEST,
            producer_stage_id=stage_id,
            path=manifest_path,
            metadata={"rows": len(manifest_rows)},
        ),
        "poses": ArtifactRef(
            id=f"{stage_id}.poses",
            kind=ArtifactKind.POSE_COLLECTION,
            producer_stage_id=stage_id,
            path=manifest_path,
            paths=retained_paths,
            metadata={
                "retained": len(retained_paths),
                "path_collection": True,
                "manifest": str(manifest_path),
            },
        ),
    }


def _run_molecule_filter(
    *,
    stage_id: str,
    config: dict[str, Any],
    inputs: dict[str, ArtifactRef],
    output_dir: Path,
) -> dict[str, ArtifactRef]:
    molecules = _require_input(inputs, "molecules")
    ids_table = _require_input(inputs, "ids")
    output_dir.mkdir(parents=True, exist_ok=True)

    id_column = str(config.get("id_column", "ligand_id"))
    id_rows = _read_csv_artifact(ids_table)
    id_values = {
        str(row[id_column])
        for row in id_rows
        if id_column in row and str(row[id_column]).strip()
    }
    output_path = output_dir / str(config.get("output_name", "filtered_molecules.sdf"))
    source_paths = molecules.paths or [molecules.primary_path()]

    path_column = str(config.get("path_column") or _detect_path_column(id_rows) or "")
    if path_column:
        explicit = _filter_from_explicit_paths(
            stage_id=stage_id,
            id_rows=id_rows,
            id_column=id_column,
            path_column=path_column,
            source_paths=source_paths,
            output_dir=output_dir,
            output_path=output_path,
        )
        if explicit is not None:
            return {"molecules": explicit}

    if all(path.is_dir() for path in source_paths):
        manifest_path = output_dir / "filtered_paths.json"
        retained: list[Path] = []
        for source_path in source_paths:
            retained.extend(_copy_matching_files(source_path, output_dir / "molecules", id_values))
        manifest_path.write_text(
            json.dumps({"paths": [str(path) for path in retained]}, indent=2),
            encoding="utf-8",
        )
        return {
            "molecules": ArtifactRef(
                id=f"{stage_id}.molecules",
                kind=ArtifactKind.POSE_COLLECTION,
                producer_stage_id=stage_id,
                path=manifest_path,
                paths=retained,
                metadata={"retained": len(retained), "path_collection": True},
            )
        }

    retained_records = 0
    for source_path in source_paths:
        retained_records += _filter_sdf_records(
            source_path, output_path, id_values, id_column=id_column, append=True
        )
    return {
        "molecules": ArtifactRef(
            id=f"{stage_id}.molecules",
            kind=ArtifactKind.MOLECULE_COLLECTION,
            producer_stage_id=stage_id,
            path=output_path,
            metadata={"retained": retained_records},
        )
    }


def _run_molecule_hydrogenation(
    *,
    stage_id: str,
    config: dict[str, Any],
    inputs: dict[str, ArtifactRef],
    output_dir: Path,
) -> dict[str, ArtifactRef]:
    molecules = _require_input(inputs, "molecules")
    templates = inputs.get("templates")
    table = inputs.get("table")
    output_dir.mkdir(parents=True, exist_ok=True)
    molecule_dir = output_dir / "molecules"
    molecule_dir.mkdir(parents=True, exist_ok=True)

    ligand_column = str(config.get("ligand_column", "ligand"))
    pose_id_column = str(config.get("pose_id_column", "pose_id"))
    template_path_column = str(config.get("template_path_column", "auto"))
    on_template_failure = str(config.get("on_template_failure", "warn")).lower()
    on_failure = str(config.get("on_failure", "fail")).lower()
    add_coords = bool(config.get("add_coords", True))
    output_name = str(config.get("output_name", "hydrogenated_manifest.csv"))
    if on_template_failure not in {"warn", "fail", "ignore"}:
        raise ValueError("on_template_failure must be one of: warn, fail, ignore.")
    if on_failure not in {"warn", "fail"}:
        raise ValueError("on_failure must be one of: warn, fail.")

    molecule_rows = _artifact_csv_rows(molecules)
    table_rows = _read_csv_artifact(table) if table is not None else []
    metadata_rows = _merge_metadata_rows(molecule_rows, table_rows)
    template_column = (
        _detect_template_path_column(metadata_rows)
        if template_path_column == "auto"
        else template_path_column
    )
    template_sources = _artifact_sdf_paths(templates) if templates is not None else []
    template_index = None if template_column else _build_template_index(template_sources)
    metadata_index = _index_metadata_for_hydrogenation(metadata_rows)

    manifest_rows: list[dict[str, Any]] = []
    retained_paths: list[Path] = []
    for entry in _iter_molecule_entries(molecules, metadata_rows=metadata_rows):
        metadata = _metadata_for_hydrogenation_entry(entry, metadata_index)
        ligand = str(metadata.get(ligand_column) or entry["title"] or entry["source_path"].stem)
        pose_id = str(metadata.get(pose_id_column) or f"{_sanitize_filename(ligand)}__{entry['record_index']:04d}")
        target = _deduplicated_target(molecule_dir / f"{_sanitize_filename(pose_id)}.sdf")
        template_record, template_file, template_status = _resolve_template_record(
            metadata=metadata,
            ligand=ligand,
            title=str(entry["title"] or ""),
            template_column=template_column,
            template_sources=template_sources,
            template_index=template_index,
        )
        try:
            repaired = _hydrogenate_sdf_record(
                record=str(entry["record"]),
                target_path=target,
                title=pose_id,
                template_record=template_record,
                add_coords=add_coords,
                on_template_failure=on_template_failure,
                template_status=template_status,
            )
        except Exception as exc:  # noqa: BLE001
            if on_failure == "fail":
                raise
            manifest_rows.append(
                {
                    **metadata,
                    "ligand": ligand,
                    "pose_id": pose_id,
                    "input_file": str(entry["source_path"]),
                    "output_file": "",
                    "template_file": str(template_file) if template_file is not None else "",
                    "template_status": template_status,
                    "hydrogens_before": "",
                    "hydrogens_after": "",
                    "status": "failed",
                    "message": str(exc),
                }
            )
            continue

        retained_paths.append(target)
        manifest_rows.append(
            {
                **metadata,
                "ligand": ligand,
                "pose_id": pose_id,
                "input_file": str(entry["source_path"]),
                "output_file": str(target),
                "template_file": str(template_file) if template_file is not None else "",
                "template_status": repaired["template_status"],
                "hydrogens_before": repaired["hydrogens_before"],
                "hydrogens_after": repaired["hydrogens_after"],
                "status": "completed",
                "message": repaired["message"],
            }
        )

    manifest_path = output_dir / output_name
    fieldnames = _fieldnames(
        manifest_rows,
        preferred=[
            "ligand",
            "pose_id",
            "input_file",
            "output_file",
            "template_file",
            "template_status",
            "hydrogens_before",
            "hydrogens_after",
            "status",
            "message",
        ],
    )
    _write_csv(manifest_path, manifest_rows, fieldnames)
    return {
        "manifest": ArtifactRef(
            id=f"{stage_id}.manifest",
            kind=ArtifactKind.TABULAR_SCORES,
            producer_stage_id=stage_id,
            path=manifest_path,
            metadata={"rows": len(manifest_rows)},
        ),
        "molecules": ArtifactRef(
            id=f"{stage_id}.molecules",
            kind=ArtifactKind.MOLECULE_COLLECTION,
            producer_stage_id=stage_id,
            path=manifest_path,
            paths=retained_paths,
            metadata={
                "retained": len(retained_paths),
                "path_collection": True,
                "manifest": str(manifest_path),
            },
        ),
    }


def _run_results_collect(
    *,
    stage_id: str,
    config: dict[str, Any],
    inputs: dict[str, ArtifactRef],
    output_dir: Path,
) -> dict[str, ArtifactRef]:
    results = _require_input(inputs, "results")
    table = inputs.get("table")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / str(config.get("output_name", "collected_results.csv"))

    metric_map = dict(config.get("metrics", {}) or {})
    if not metric_map:
        metric_map = {"status": "status"}
    provenance_rows = _result_provenance_rows(results, table)
    provenance_by_shard = _group_rows_by_shard(provenance_rows)
    result_paths = _result_artifact_paths(results)
    rows: list[dict[str, Any]] = []
    for index, result_path in enumerate(result_paths):
        payload = _canonical_result_payload(result_path)
        if provenance_by_shard:
            provenance_for_result = provenance_by_shard.get(str(index), [{}])
        elif index < len(provenance_rows):
            provenance_for_result = [provenance_rows[index]]
        else:
            provenance_for_result = [{}]
        for provenance in provenance_for_result:
            row: dict[str, Any] = dict(provenance)
            row.update(
                {
                    "result_index": index,
                    "result_file": str(result_path),
                    "job_id": payload.get("job_id", ""),
                    "tool_name": payload.get("tool_name", ""),
                    "status": payload.get("status", ""),
                }
            )
            for output_column, json_path in metric_map.items():
                value = _json_path(payload, str(json_path))
                row[str(output_column)] = "" if value is None else _format_scalar(value)
            rows.append(row)

    _write_csv(
        output_path,
        rows,
        _fieldnames(
            rows,
            preferred=[
                "ligand",
                "pose_id",
                "pose_rank",
                "pose_file",
                "output_file",
                "input_file",
                "result_index",
                "result_file",
                "job_id",
                "tool_name",
                "status",
                *[str(key) for key in metric_map],
            ],
        ),
    )
    return {
        "table": ArtifactRef(
            id=f"{stage_id}.table",
            kind=ArtifactKind.TABULAR_SCORES,
            producer_stage_id=stage_id,
            path=output_path,
            metadata={"rows": len(rows)},
        )
    }


def _require_input(inputs: dict[str, ArtifactRef], name: str) -> ArtifactRef:
    try:
        return inputs[name]
    except KeyError as exc:
        raise ValueError(f"Built-in stage requires input '{name}'.") from exc


def _read_csv_artifact(
    artifact: ArtifactRef, *, delimiter: str | None = None
) -> list[dict[str, str]]:
    paths = [artifact.path] if artifact.path is not None else list(artifact.paths)
    rows: list[dict[str, str]] = []
    for path in paths:
        if path.is_dir():
            continue
        rows.extend(_read_delimited_file(path, delimiter=delimiter))
    return rows


def _read_delimited_file(path: Path, *, delimiter: str | None = None) -> list[dict[str, str]]:
    """Read a delimited table file, auto-detecting the delimiter when not given."""
    resolved_delimiter = delimiter or _detect_read_delimiter(path)
    with smart_open(path, "r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle, delimiter=resolved_delimiter)]


def _detect_read_delimiter(path: Path) -> str:
    """Detect the field delimiter for reading a table by extension, then by sniffing."""
    suffix = logical_suffix(path)
    if suffix in {".tsv", ".tab"}:
        return "\t"
    if suffix == ".csv":
        return ","
    try:
        with smart_open(path, "r", encoding="utf-8", newline="") as handle:
            sample = handle.read(8192)
        if sample.strip():
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
            return dialect.delimiter
    except (csv.Error, OSError):
        pass
    return ","


def _write_delimiter_for_name(output_name: str) -> str:
    """Choose the output delimiter based on the output file extension."""
    suffix = logical_suffix(output_name)
    if suffix in {".tsv", ".tab"}:
        return "\t"
    return ","


def _resolve_input_path(raw_path: str, base_dir: Path | None) -> Path:
    """Resolve a config-supplied input file path.

    Absolute paths are used directly. Relative paths are resolved against
    ``base_dir`` (the pipeline spec directory) when provided, and otherwise
    against the current working directory.
    """
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        root = Path(base_dir) if base_dir is not None else Path.cwd()
        candidate = root / candidate
    resolved = candidate.resolve()
    if resolved.is_file():
        return resolved
    raise FileNotFoundError(
        f"filter.tabular input_path does not exist or is not a file: {resolved}"
    )


def _result_provenance_rows(
    results: ArtifactRef,
    table: ArtifactRef | None,
) -> list[dict[str, str]]:
    if table is not None:
        return _read_csv_artifact(table)
    scatter_manifest = results.metadata.get("scatter_manifest")
    if not scatter_manifest:
        return []
    path = Path(str(scatter_manifest))
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _group_rows_by_shard(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        shard_index = str(row.get("shard_index", "")).strip()
        if shard_index:
            grouped.setdefault(shard_index, []).append(row)
    return grouped


def _result_artifact_paths(results: ArtifactRef) -> list[Path]:
    if results.paths:
        return list(results.paths)
    if results.path is None:
        return []
    if results.path.suffix.lower() == ".json":
        data = json.loads(results.path.read_text(encoding="utf-8"))
        paths = data.get("paths")
        if isinstance(paths, list):
            return [Path(str(path)) for path in paths]
    return [results.path]


def _canonical_result_payload(result_path: Path) -> dict[str, Any]:
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    if _looks_like_result_record(payload):
        return payload
    sibling_record = result_path.parent / "result_record.json"
    if sibling_record.exists():
        sibling_payload = json.loads(sibling_record.read_text(encoding="utf-8"))
        if _looks_like_result_record(sibling_payload):
            return sibling_payload
    return payload


def _looks_like_result_record(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and "job_id" in payload
        and "tool_name" in payload
        and "status" in payload
    )


def _json_path(payload: Any, path: str) -> Any:
    current = payload
    for part in path.split("."):
        if isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
        if current is None:
            return None
    return current


def _write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
    *,
    delimiter: str = ",",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with smart_open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _fieldnames(rows: list[dict[str, Any]], *, preferred: list[str]) -> list[str]:
    names: list[str] = []
    for name in preferred:
        if name not in names:
            names.append(name)
    for row in rows:
        for key in row:
            if key not in names:
                names.append(key)
    return names


def _top_n_per_group(
    rows: list[dict[str, Any]],
    *,
    group_by: str,
    top_n: int,
) -> list[dict[str, Any]]:
    if top_n < 1:
        return []
    counts: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    for row in rows:
        key = str(row.get(group_by, ""))
        count = counts.get(key, 0)
        if count >= top_n:
            continue
        selected.append(row)
        counts[key] = count + 1
    return selected


def _row_matches(
    row: dict[str, Any],
    *,
    filters: list[dict[str, Any]],
    where: str | None,
) -> bool:
    env = {key: _coerce_scalar(value) for key, value in row.items()}
    for filter_spec in filters:
        column = str(filter_spec["column"])
        op = str(filter_spec.get("op", "=="))
        if op not in _FILTER_OPS:
            raise ValueError(f"Unsupported filter operator: {op}")
        expected = filter_spec.get("value")
        actual = env.get(column)
        if not _FILTER_OPS[op](actual, expected):
            return False
    if where:
        return bool(_safe_eval(where, {**row, **env}))
    return True


def _safe_eval(expression: str, env: dict[str, Any]) -> Any:
    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree.body, env)


def _eval_node(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"Unknown expression variable: {node.id}")
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINARY_OPS:
        return _ALLOWED_BINARY_OPS[type(node.op)](
            _eval_node(node.left, env), _eval_node(node.right, env)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return _ALLOWED_UNARY_OPS[type(node.op)](_eval_node(node.operand, env))
    if isinstance(node, ast.BoolOp):
        values = [_eval_node(value, env) for value in node.values]
        if isinstance(node.op, ast.And):
            return all(values)
        if isinstance(node.op, ast.Or):
            return any(values)
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        for op_node, comparator in zip(node.ops, node.comparators):
            if type(op_node) not in _ALLOWED_COMPARE_OPS:
                raise ValueError("Unsupported comparison operator in expression.")
            right = _eval_node(comparator, env)
            if not _ALLOWED_COMPARE_OPS[type(op_node)](left, right):
                return False
            left = right
        return True
    raise ValueError(f"Unsupported expression syntax: {ast.dump(node)}")


def _coerce_scalar(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if stripped == "":
        return value
    try:
        return int(stripped)
    except ValueError:
        pass
    try:
        return float(stripped)
    except ValueError:
        return value


def _format_scalar(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def _sort_key(value: Any) -> tuple[int, Any]:
    coerced = _coerce_scalar(value)
    if isinstance(coerced, (int, float)):
        return (0, coerced)
    return (1, str(coerced))


def _copy_matching_files(source_dir: Path, target_dir: Path, ids: set[str]) -> list[Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    retained: list[Path] = []
    for path in source_dir.rglob("*"):
        if not path.is_file():
            continue
        if any(identifier in path.stem for identifier in ids):
            target = _deduplicated_target(target_dir / path.name)
            shutil.copy2(path, target)
            retained.append(target)
    return retained


def _detect_path_column(rows: list[dict[str, str]]) -> str | None:
    if not rows:
        return None
    columns = set().union(*(row.keys() for row in rows))
    for candidate in ("pose_file", "molecule_file", "ligand_file", "path", "file"):
        if candidate in columns:
            return candidate
    return None


def _pose_source_paths(
    poses: ArtifactRef,
    *,
    table_rows: list[dict[str, str]],
    path_column: str,
) -> list[Path]:
    candidates: list[Path] = []
    candidates.extend(poses.paths)
    if poses.path is not None:
        candidates.append(poses.path)
    for row in table_rows:
        raw_path = str(row.get(path_column, "")).strip()
        if not raw_path:
            continue
        resolved = _resolve_explicit_path(raw_path, candidates or [Path.cwd()])
        if resolved is not None:
            candidates.append(resolved)
    expanded: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        for path in _expand_pose_source(candidate):
            resolved = path.resolve()
            if resolved not in seen:
                expanded.append(resolved)
                seen.add(resolved)
    return expanded


def _expand_pose_source(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(
            item
            for item in path.rglob("*")
            if item.is_file() and _is_sdf_like(item)
        )
    if path.is_file() and _is_sdf_like(path):
        return [path]
    return []


def _is_sdf_like(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".sdf") or name.endswith(".sdfgz")


def _index_pose_table_rows(
    rows: list[dict[str, str]],
    *,
    ligand_column: str,
    path_column: str,
    source_paths: list[Path],
) -> dict[str, Any]:
    by_ligand: dict[str, list[dict[str, str]]] = {}
    by_path: dict[Path, list[dict[str, str]]] = {}
    by_path_ligand: dict[tuple[Path, str], list[dict[str, str]]] = {}
    for row in rows:
        ligand = str(row.get(ligand_column, "")).strip()
        if ligand:
            by_ligand.setdefault(ligand, []).append(row)
        raw_path = str(row.get(path_column, "")).strip()
        resolved = _resolve_explicit_path(raw_path, source_paths) if raw_path else None
        if resolved is None:
            continue
        by_path.setdefault(resolved, []).append(row)
        if ligand:
            by_path_ligand.setdefault((resolved, ligand), []).append(row)
    return {
        "by_ligand": by_ligand,
        "by_path": by_path,
        "by_path_ligand": by_path_ligand,
    }


def _match_ligand_name(
    *,
    title: str,
    source_path: Path,
    table_index: dict[str, Any],
    ligand_column: str,
) -> str:
    by_path_ligand: dict[tuple[Path, str], list[dict[str, str]]] = table_index["by_path_ligand"]
    if (source_path, title) in by_path_ligand:
        return title
    by_ligand: dict[str, list[dict[str, str]]] = table_index["by_ligand"]
    if title in by_ligand:
        return title
    by_path: dict[Path, list[dict[str, str]]] = table_index["by_path"]
    path_rows = by_path.get(source_path, [])
    if len(path_rows) == 1:
        candidate = str(path_rows[0].get(ligand_column, "")).strip()
        if candidate:
            return candidate
    return title or source_path.stem


def _metadata_for_pose(
    *,
    ligand: str,
    title: str,
    source_path: Path,
    record_index: int,
    table_index: dict[str, Any],
) -> dict[str, str]:
    by_path_ligand: dict[tuple[Path, str], list[dict[str, str]]] = table_index["by_path_ligand"]
    by_ligand: dict[str, list[dict[str, str]]] = table_index["by_ligand"]
    by_path: dict[Path, list[dict[str, str]]] = table_index["by_path"]
    candidates = (
        by_path_ligand.get((source_path, ligand))
        or by_path_ligand.get((source_path, title))
        or by_ligand.get(ligand)
        or by_ligand.get(title)
        or by_path.get(source_path)
        or []
    )
    if not candidates:
        return {}
    if len(candidates) >= record_index:
        return dict(candidates[record_index - 1])
    return dict(candidates[0])


def _sanitize_filename(name: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return sanitized[:128] or "pose"


def _artifact_csv_rows(artifact: ArtifactRef) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    manifest = artifact.metadata.get("manifest")
    candidate_paths: list[Path] = []
    if manifest:
        candidate_paths.append(Path(str(manifest)))
    if artifact.path is not None and artifact.path.suffix.lower() == ".csv":
        candidate_paths.append(artifact.path)
    seen: set[Path] = set()
    for path in candidate_paths:
        resolved = path.resolve()
        if resolved in seen or not resolved.exists():
            continue
        seen.add(resolved)
        with resolved.open("r", encoding="utf-8", newline="") as handle:
            rows.extend(dict(row) for row in csv.DictReader(handle))
    return rows


def _merge_metadata_rows(
    primary_rows: list[dict[str, str]],
    table_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    if not primary_rows:
        return [dict(row) for row in table_rows]
    if not table_rows:
        return [dict(row) for row in primary_rows]
    table_index = _index_metadata_rows(table_rows)
    merged: list[dict[str, str]] = []
    for row in primary_rows:
        match = _metadata_for_hydrogenation_entry(
            {
                "source_path": Path(str(row.get("pose_file") or row.get("output_file") or "")),
                "record_index": int(_coerce_scalar(row.get("source_record_index", "1")) or 1),
                "title": row.get("ligand", ""),
            },
            table_index,
        )
        merged.append({**match, **row})
    return merged


def _detect_template_path_column(rows: list[dict[str, str]]) -> str | None:
    if not rows:
        return None
    columns = set().union(*(row.keys() for row in rows))
    for candidate in (
        "template_file",
        "template_path",
        "original_ligand_file",
        "source_molecule_file",
        "input_file",
        "ligand_file",
        "molecule_file",
    ):
        if candidate in columns:
            return candidate
    return None


def _artifact_sdf_paths(artifact: ArtifactRef | None) -> list[Path]:
    if artifact is None:
        return []
    candidates: list[Path] = []
    candidates.extend(artifact.paths)
    if artifact.path is not None:
        candidates.append(artifact.path)
    paths: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        for path in _expand_pose_source(candidate):
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                paths.append(resolved)
    return paths


def _index_metadata_rows(rows: list[dict[str, str]]) -> dict[str, Any]:
    by_path: dict[Path, list[dict[str, str]]] = {}
    by_path_record: dict[tuple[Path, int], dict[str, str]] = {}
    by_ligand: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        ligand = str(row.get("ligand", "")).strip()
        if ligand:
            by_ligand.setdefault(ligand, []).append(row)
        raw_path = str(
            row.get("pose_file")
            or row.get("output_file")
            or row.get("input_file")
            or row.get("molecule_file")
            or row.get("path")
            or row.get("file")
            or ""
        ).strip()
        if not raw_path:
            continue
        path = Path(raw_path).expanduser()
        if path.exists():
            path = path.resolve()
        by_path.setdefault(path, []).append(row)
        record_index = row.get("source_record_index")
        if record_index:
            try:
                by_path_record[(path, int(record_index))] = row
            except ValueError:
                pass
    return {"by_path": by_path, "by_path_record": by_path_record, "by_ligand": by_ligand}


def _index_metadata_for_hydrogenation(rows: list[dict[str, str]]) -> dict[str, Any]:
    return _index_metadata_rows(rows)


def _metadata_for_hydrogenation_entry(
    entry: dict[str, Any],
    metadata_index: dict[str, Any],
) -> dict[str, str]:
    source_path = Path(entry["source_path"]).resolve()
    record_index = int(entry.get("record_index") or 1)
    by_path_record: dict[tuple[Path, int], dict[str, str]] = metadata_index["by_path_record"]
    if (source_path, record_index) in by_path_record:
        return dict(by_path_record[(source_path, record_index)])
    by_path: dict[Path, list[dict[str, str]]] = metadata_index["by_path"]
    path_rows = by_path.get(source_path)
    if path_rows:
        if len(path_rows) >= record_index:
            return dict(path_rows[record_index - 1])
        return dict(path_rows[0])
    title = str(entry.get("title") or "")
    by_ligand: dict[str, list[dict[str, str]]] = metadata_index["by_ligand"]
    ligand_rows = by_ligand.get(title)
    if ligand_rows:
        return dict(ligand_rows[0])
    return {}


def _iter_molecule_entries(
    artifact: ArtifactRef,
    *,
    metadata_rows: list[dict[str, str]],
) -> Iterable[dict[str, Any]]:
    source_paths = _artifact_sdf_paths(artifact)
    if not source_paths:
        for row in metadata_rows:
            raw_path = str(row.get("pose_file") or row.get("output_file") or row.get("input_file") or "")
            if not raw_path:
                continue
            path = Path(raw_path).expanduser()
            if path.exists() and _is_sdf_like(path):
                source_paths.append(path.resolve())
    seen: set[tuple[Path, int]] = set()
    for source_path in source_paths:
        for record_index, record in enumerate(_iter_sdf_records_from_path(source_path), start=1):
            key = (source_path.resolve(), record_index)
            if key in seen or not record.strip():
                continue
            seen.add(key)
            yield {
                "source_path": source_path.resolve(),
                "record_index": record_index,
                "record": record,
                "title": _extract_sdf_title(record),
            }


def _build_template_index(template_sources: list[Path]) -> dict[str, list[dict[str, Any]]]:
    index: dict[str, list[dict[str, Any]]] = {}
    for source_path in template_sources:
        for record_index, record in enumerate(_iter_sdf_records_from_path(source_path), start=1):
            title = _extract_sdf_title(record)
            if not title:
                continue
            index.setdefault(title, []).append(
                {
                    "source_path": source_path,
                    "record_index": record_index,
                    "record": record,
                }
            )
    return index


def _resolve_template_record(
    *,
    metadata: dict[str, str],
    ligand: str,
    title: str,
    template_column: str | None,
    template_sources: list[Path],
    template_index: dict[str, list[dict[str, Any]]] | None,
) -> tuple[str | None, Path | None, str]:
    if template_column:
        raw_path = str(metadata.get(template_column, "")).strip()
        if raw_path:
            resolved = _resolve_explicit_path(raw_path, template_sources or [Path.cwd()])
            if resolved is not None:
                record = _template_record_from_path(resolved, ligand=ligand, title=title)
                if record is not None:
                    return record, resolved, "matched_by_path"
                return None, resolved, "path_no_matching_record"
            return None, None, "path_not_found"
    if template_index is None:
        return None, None, "not_configured"
    for key in (ligand, title):
        if key and key in template_index:
            item = template_index[key][0]
            return str(item["record"]), Path(item["source_path"]), "matched_by_ligand"
    return None, None, "not_found"


def _template_record_from_path(path: Path, *, ligand: str, title: str) -> str | None:
    first_record: str | None = None
    for record in _iter_sdf_records_from_path(path):
        if first_record is None and record.strip():
            first_record = record
        record_title = _extract_sdf_title(record) or ""
        if record_title and record_title in {ligand, title}:
            return record
    return first_record


def _hydrogenate_sdf_record(
    *,
    record: str,
    target_path: Path,
    title: str,
    template_record: str | None,
    add_coords: bool,
    on_template_failure: str,
    template_status: str,
) -> dict[str, Any]:
    try:
        from rdkit import Chem  # type: ignore
        from rdkit.Chem import AllChem  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "RDKit is required for molecules.hydrogenate. Install RDKit in the active environment."
        ) from exc

    pose_mol = _rdkit_mol_from_sdf_record(record, Chem)
    properties = _extract_sdf_properties(record)
    hydrogens_before = _rdkit_hydrogen_count(pose_mol)
    message = ""
    if template_record is not None:
        try:
            template_mol = _rdkit_mol_from_sdf_record(template_record, Chem)
            pose_heavy = Chem.RemoveHs(pose_mol, sanitize=False)
            template_heavy = Chem.RemoveHs(template_mol, sanitize=False)
            repaired_heavy = AllChem.AssignBondOrdersFromTemplate(template_heavy, pose_heavy)
            _sanitize_rdkit_mol(repaired_heavy, Chem)
            repaired = Chem.AddHs(repaired_heavy, addCoords=add_coords)
            template_status = "used"
        except Exception as exc:  # noqa: BLE001
            if on_template_failure == "fail":
                raise RuntimeError(f"Template-based hydrogen repair failed: {exc}") from exc
            repaired = _add_hydrogens_direct(pose_mol, Chem, add_coords=add_coords)
            message = f"Template repair failed; direct hydrogenation used: {exc}"
            if on_template_failure == "ignore":
                message = ""
            template_status = "fallback_direct"
    else:
        repaired = _add_hydrogens_direct(pose_mol, Chem, add_coords=add_coords)
        if template_status not in {"not_configured", "not_found", "path_not_found", "path_no_matching_record"}:
            template_status = "not_configured"

    repaired.SetProp("_Name", title)
    for key, value in properties.items():
        if key != "_Name":
            repaired.SetProp(key, value)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(target_path))
    try:
        writer.write(repaired)
    finally:
        writer.close()
    return {
        "hydrogens_before": hydrogens_before,
        "hydrogens_after": _rdkit_hydrogen_count(repaired),
        "template_status": template_status,
        "message": message,
    }


def _rdkit_mol_from_sdf_record(record: str, Chem):
    molblock = _sdf_molblock(record)
    mol = Chem.MolFromMolBlock(molblock, sanitize=False, removeHs=False)
    if mol is None:
        raise ValueError("Failed to parse SDF record with RDKit.")
    _sanitize_rdkit_mol(mol, Chem)
    return mol


def _sanitize_rdkit_mol(mol, Chem) -> None:
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        mol.UpdatePropertyCache(strict=False)


def _add_hydrogens_direct(mol, Chem, *, add_coords: bool):
    _sanitize_rdkit_mol(mol, Chem)
    return Chem.AddHs(mol, addCoords=add_coords)


def _rdkit_hydrogen_count(mol) -> int:
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 1)


def _sdf_molblock(record: str) -> str:
    lines: list[str] = []
    for line in record.splitlines():
        if line.strip() == "$$$$" or line.lstrip().startswith(">"):
            break
        lines.append(line)
    return "\n".join(lines)


def _extract_sdf_properties(record: str) -> dict[str, str]:
    properties: dict[str, str] = {}
    lines = record.splitlines()
    marker_pattern = re.compile(r"^>\s*<([^>]+)>")
    index = 0
    while index < len(lines):
        match = marker_pattern.match(lines[index].strip())
        if match is None:
            index += 1
            continue
        key = match.group(1).strip()
        index += 1
        values: list[str] = []
        while index < len(lines) and lines[index].strip():
            values.append(lines[index].strip())
            index += 1
        properties[key] = "\n".join(values)
        while index < len(lines) and not lines[index].strip():
            index += 1
    return properties


def _filter_from_explicit_paths(
    *,
    stage_id: str,
    id_rows: list[dict[str, str]],
    id_column: str,
    path_column: str,
    source_paths: list[Path],
    output_dir: Path,
    output_path: Path,
) -> ArtifactRef | None:
    grouped: dict[Path, set[str]] = {}
    for row in id_rows:
        raw_path = str(row.get(path_column, "")).strip()
        identifier = str(row.get(id_column, "")).strip()
        if not raw_path or not identifier:
            continue
        resolved = _resolve_explicit_path(raw_path, source_paths)
        if resolved is None:
            continue
        grouped.setdefault(resolved, set()).add(identifier)
    if not grouped:
        return None

    retained_paths: list[Path] = []
    retained_records = 0
    copied_dir = output_dir / "molecules"
    for source_path, identifiers in grouped.items():
        if source_path.suffix.lower() == ".sdf":
            if _sdf_record_count(source_path) <= 1:
                copied_dir.mkdir(parents=True, exist_ok=True)
                target = _deduplicated_target(copied_dir / source_path.name)
                retained_records += _copy_sdf_records(source_path, target)
                retained_paths.append(target)
                continue
            before = retained_records
            retained_records += _filter_sdf_records(
                source_path,
                output_path,
                identifiers,
                id_column=id_column,
                append=True,
            )
            if retained_records > before and output_path not in retained_paths:
                retained_paths.append(output_path)
            continue
        copied_dir.mkdir(parents=True, exist_ok=True)
        target = _deduplicated_target(copied_dir / source_path.name)
        shutil.copy2(source_path, target)
        retained_paths.append(target)

    if not retained_paths:
        retained_paths = [output_path] if output_path.exists() else []
    if len(retained_paths) == 1 and retained_paths[0] == output_path:
        return ArtifactRef(
            id=f"{stage_id}.molecules",
            kind=ArtifactKind.MOLECULE_COLLECTION,
            producer_stage_id=stage_id,
            path=output_path,
            metadata={"retained": retained_records, "path_column": path_column},
        )

    manifest_path = output_dir / "filtered_paths.json"
    manifest_path.write_text(
        json.dumps({"paths": [str(path) for path in retained_paths]}, indent=2),
        encoding="utf-8",
    )
    return ArtifactRef(
        id=f"{stage_id}.molecules",
        kind=ArtifactKind.POSE_COLLECTION,
        producer_stage_id=stage_id,
        path=manifest_path,
        paths=retained_paths,
        metadata={
            "retained": retained_records or len(retained_paths),
            "path_collection": True,
            "path_column": path_column,
        },
    )


def _resolve_explicit_path(raw_path: str, source_paths: list[Path]) -> Path | None:
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute() and candidate.exists():
        return candidate.resolve()
    if candidate.exists():
        return candidate.resolve()
    for source_path in source_paths:
        search_root = source_path if source_path.is_dir() else source_path.parent
        direct = search_root / raw_path
        if direct.exists():
            return direct.resolve()
        by_name = list(search_root.rglob(candidate.name))
        if by_name:
            return by_name[0].resolve()
    return None


def _sdf_record_count(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        return sum(1 for record in _iter_sdf_records(handle) if record.strip())


def _deduplicated_target(target: Path) -> Path:
    if not target.exists():
        return target
    stem = target.stem
    suffix = target.suffix
    for index in range(1, 1000000):
        candidate = target.with_name(f"{stem}_{index}{suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find a free target path for {target}")


def _filter_sdf_records(
    source_path: Path,
    output_path: Path,
    ids: set[str],
    *,
    id_column: str,
    append: bool = False,
) -> int:
    del id_column
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append and output_path.exists() else "w"
    retained = 0
    with source_path.open("r", encoding="utf-8", errors="ignore") as source, output_path.open(
        mode, encoding="utf-8"
    ) as target:
        for record in _iter_sdf_records(source):
            if any(identifier in record for identifier in ids):
                target.write(_normalize_sdf_record_header(record))
                retained += 1
    return retained


def _copy_sdf_records(source_path: Path, target_path: Path) -> int:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    retained = 0
    with source_path.open("r", encoding="utf-8", errors="ignore") as source, target_path.open(
        "w", encoding="utf-8"
    ) as target:
        for record in _iter_sdf_records(source):
            if not record.strip():
                continue
            target.write(_normalize_sdf_record_header(record))
            retained += 1
    return retained


def _iter_sdf_records_from_path(path: Path) -> Iterable[str]:
    opener = gzip.open if path.name.lower().endswith(".sdfgz") else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as handle:
        yield from _iter_sdf_records(handle)


def _iter_sdf_records(lines: Iterable[str]) -> Iterable[str]:
    buffer: list[str] = []
    for line in lines:
        buffer.append(line)
        if line.strip() == "$$$$":
            yield "".join(buffer)
            buffer = []
    if buffer:
        yield "".join(buffer)


def _extract_sdf_title(record: str) -> str | None:
    for line in record.splitlines():
        title = line.strip()
        return title if title else None
    return None


def _extract_sdf_property(record: str, property_name: str) -> str | None:
    lines = record.splitlines()
    marker_pattern = re.compile(r"^>\s*<([^>]+)>")
    for index, line in enumerate(lines):
        match = marker_pattern.match(line.strip())
        if match is None or match.group(1).strip() != property_name:
            continue
        values: list[str] = []
        for value_line in lines[index + 1 :]:
            if not value_line.strip():
                break
            values.append(value_line.strip())
        if values:
            return "\n".join(values)
        return ""
    return None


def _normalize_sdf_record_header(record: str) -> str:
    lines = record.splitlines()
    has_terminator = False
    while lines and lines[-1].strip() == "$$$$":
        has_terminator = True
        lines.pop()
    if not lines:
        return "$$$$\n" if has_terminator else ""

    counts_index = _find_sdf_counts_line(lines)
    if counts_index is not None and counts_index < 3:
        lines[counts_index:counts_index] = [""] * (3 - counts_index)

    text = "\n".join(lines).rstrip()
    if has_terminator:
        return f"{text}\n$$$$\n"
    return f"{text}\n"


def _find_sdf_counts_line(lines: list[str]) -> int | None:
    for idx, line in enumerate(lines[:8]):
        match = _SDF_COUNTS_LINE_RE.match(line)
        if match is not None:
            return idx
        if len(line) >= 3 and line[:3].strip().isdigit():
            return idx
    return None
