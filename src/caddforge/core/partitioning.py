"""Shared streaming partition and collection primitives.

Pipeline executor re-exports the original names for compatibility.
"""
from __future__ import annotations
import csv
from pathlib import Path
from typing import Any, Callable
from .compression import smart_open, logical_suffix, is_gzip_path, strip_gz

def split_path(
    source_path: Path,
    target_dir: Path,
    *,
    chunks: int | None,
    chunk_size: int | None,
    strategy: str = "auto",
) -> list[Path]:
    """Split a supported path into shard files."""
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_strategy = _resolve_split_strategy(source_path, strategy)
    if resolved_strategy == "sdf":
        return _split_sdf(source_path, target_dir, chunks=chunks, chunk_size=chunk_size)
    if resolved_strategy == "csv":
        return _split_csv(source_path, target_dir, chunks=chunks, chunk_size=chunk_size)
    if resolved_strategy == "tsv":
        return _split_tsv(source_path, target_dir, chunks=chunks, chunk_size=chunk_size)
    return _split_lines(source_path, target_dir, chunks=chunks, chunk_size=chunk_size)


def _merge_paths(paths: list[Path], target: Path, reducer: str) -> None:
    if reducer == "csv":
        _merge_csv(paths, target)
        return
    if reducer == "tsv":
        _merge_delimited(paths, target, delimiter="\t")
        return
    if reducer in {"sdf", "jsonl"}:
        _concatenate_text(paths, target)
        return
    raise ValueError(f"Unsupported output reducer: {reducer}")


def _merge_csv(paths: list[Path], target: Path) -> None:
    fieldnames: list[str] = []
    # First pass: collect all unique field names in order
    for path in paths:
        with smart_open(path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames:
                for name in reader.fieldnames:
                    if name not in fieldnames:
                        fieldnames.append(name)
    # Second pass: stream rows directly to output
    target.parent.mkdir(parents=True, exist_ok=True)
    with smart_open(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for path in paths:
            with smart_open(path, "r", encoding="utf-8", newline="") as src:
                reader = csv.DictReader(src)
                for row in reader:
                    writer.writerow({key: row.get(key, "") for key in fieldnames})


def _merge_delimited(paths: list[Path], target: Path, *, delimiter: str) -> None:
    # First pass: determine and validate header from all files
    fieldnames: list[str] = []
    for path in paths:
        with smart_open(path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            if reader.fieldnames:
                if not fieldnames:
                    fieldnames = list(reader.fieldnames)
                elif list(reader.fieldnames) != fieldnames:
                    raise ValueError(f"Cannot merge files with different headers: {path}")
    if not fieldnames:
        raise ValueError("Cannot merge delimited outputs without a header.")
    # Second pass: stream rows directly to output
    target.parent.mkdir(parents=True, exist_ok=True)
    with smart_open(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        for path in paths:
            with smart_open(path, "r", encoding="utf-8", newline="") as src:
                reader = csv.DictReader(src, delimiter=delimiter)
                for row in reader:
                    writer.writerow(row)


def _concatenate_text(paths: list[Path], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with smart_open(target, "w", encoding="utf-8") as output:
        for path in paths:
            with smart_open(path, "r", encoding="utf-8") as handle:
                last = ""
                for text in iter(lambda: handle.read(1024 * 1024), ""):
                    output.write(text)
                    last = text[-1]
            if last and last != "\n":
                output.write("\n")


def _resolve_split_strategy(source_path: Path, strategy: str) -> str:
    if strategy != "auto":
        return strategy
    suffix = logical_suffix(source_path)
    if suffix == ".sdf":
        return "sdf"
    if suffix == ".csv":
        return "csv"
    if suffix == ".tsv":
        return "tsv"
    return "lines"


def _split_sdf(
    source_path: Path,
    target_dir: Path,
    *,
    chunks: int | None,
    chunk_size: int | None,
) -> list[Path]:
    if chunk_size is None:
        # Need total count first — lightweight pass counting delimiters only
        record_count = 0
        with smart_open(source_path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if line.strip() == "$$$$":
                    record_count += 1
        size = _chunk_size_for_count(record_count, int(chunks or 1))
    else:
        size = chunk_size

    # Stream records into shard files
    outputs: list[Path] = []
    shard_index = 0
    current_count = 0
    buffer: list[str] = []
    out_handle = None

    def _open_next_shard() -> Any:
        nonlocal shard_index, out_handle
        suffix = ".sdf.gz" if is_gzip_path(source_path) else ".sdf"
        target = target_dir / f"shard_{shard_index:05d}{suffix}"
        out_handle = smart_open(target, "w", encoding="utf-8")
        outputs.append(target)
        return out_handle

    with smart_open(source_path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            buffer.append(line)
            if line.strip() == "$$$$":
                if out_handle is None:
                    _open_next_shard()
                assert out_handle is not None
                out_handle.write("".join(buffer))
                buffer = []
                current_count += 1
                if current_count >= size:
                    out_handle.close()
                    out_handle = None
                    shard_index += 1
                    current_count = 0
    # Handle trailing content without $$$$ delimiter
    if buffer:
        if out_handle is None:
            _open_next_shard()
        assert out_handle is not None
        out_handle.write("".join(buffer))
    if out_handle is not None:
        out_handle.close()
    return outputs


def _split_csv(
    source_path: Path,
    target_dir: Path,
    *,
    chunks: int | None,
    chunk_size: int | None,
) -> list[Path]:
    fieldnames: list[str] = []
    # Determine chunk size: if chunks is specified, count rows first (lightweight pass).
    # Fixed-size scattering discovers the header during its single data pass.
    if chunk_size is None:
        with smart_open(source_path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            row_count = sum(1 for _ in reader)
        size = _chunk_size_for_count(row_count, int(chunks or 1))
    else:
        size = chunk_size

    # Stream rows into shard files
    outputs: list[Path] = []
    shard_index = 0
    current_count = 0
    out_handle = None
    writer = None
    with smart_open(source_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        runtime_fieldnames = list(reader.fieldnames or [])
        if not runtime_fieldnames:
            raise ValueError(f"CSV input has no header: {source_path}")
        if fieldnames and runtime_fieldnames != fieldnames:
            raise ValueError(f"CSV input header changed while scattering: {source_path}")
        fieldnames = runtime_fieldnames
        for row in reader:
            if current_count == 0:
                suffix = ".csv.gz" if is_gzip_path(source_path) else ".csv"
                target = target_dir / f"shard_{shard_index:05d}{suffix}"
                out_handle = smart_open(target, "w", encoding="utf-8", newline="")
                writer = csv.DictWriter(out_handle, fieldnames=fieldnames)
                writer.writeheader()
                outputs.append(target)
            assert writer is not None and out_handle is not None
            writer.writerow(row)
            current_count += 1
            if current_count >= size:
                out_handle.close()
                out_handle = None
                writer = None
                shard_index += 1
                current_count = 0
    if out_handle is not None:
        out_handle.close()
    return outputs


def _split_tsv(
    source_path: Path,
    target_dir: Path,
    *,
    chunks: int | None,
    chunk_size: int | None,
) -> list[Path]:
    entries = _split_collection_entries(
        [source_path],
        target_dir,
        item_path_field="path",
        chunks=chunks,
        chunk_size=chunk_size,
        strategy="tsv",
        resolve_path=lambda value: Path(value).expanduser().resolve(),
    )
    return [Path(shard[0]) for shard in entries]


def _split_collection_entries(
    value: Any,
    target_dir: Path,
    *,
    item_path_field: str,
    chunks: int | None,
    chunk_size: int | None,
    strategy: str,
    resolve_path: Callable[[str | Path], Path],
) -> list[list[Any]]:
    if strategy != "tsv":
        raise ValueError(
            "Collection item splitting currently supports only the 'tsv' strategy, "
            f"not '{strategy}'."
        )
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("Collection scatter requires a non-empty list of input entries.")

    # --- Resolve sources and validate headers without loading all rows ---
    source_meta: list[tuple[Any, Path, list[str], bool]] = []
    expected_header: list[str] | None = None
    total_rows = 0
    for item in value:
        if isinstance(item, (str, Path)):
            raw_path = item
        elif isinstance(item, dict):
            if item_path_field not in item:
                raise ValueError(
                    f"Collection scatter entry is missing path field '{item_path_field}'."
                )
            raw_path = item[item_path_field]
        else:
            raise ValueError(
                "Collection scatter entries must be paths or mappings containing the path field."
            )
        source_path = resolve_path(raw_path)
        header: list[str] = []
        row_count = -1
        if chunk_size is None:
            with smart_open(source_path, "r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                header = list(reader.fieldnames or [])
                row_count = sum(1 for _ in reader)
            if not header:
                raise ValueError(f"TSV input has no header: {source_path}")
            if row_count == 0:
                raise ValueError(f"TSV input has no data rows: {source_path}")
            if expected_header is None:
                expected_header = header
            elif header != expected_header:
                raise ValueError("All collection TSV inputs must have identical headers.")
        source_meta.append((item, source_path, header, is_gzip_path(source_path)))
        if row_count > 0:
            total_rows += row_count

    size = chunk_size or _chunk_size_for_count(total_rows, int(chunks or 1))
    target_dir.mkdir(parents=True, exist_ok=True)

    # --- Stream rows into shard files without holding all data in memory ---
    shards: list[list[Any]] = []
    shard_index = 0
    current_count = 0
    # Track open writers per source within the current shard
    shard_writers: dict[int, tuple[Any, Any]] = {}  # source_index -> (file_handle, writer)
    shard_entries_order: list[int] = []  # ordered unique source indices in current shard

    def _cleanup_partial_shards() -> None:
        for handle, _writer in shard_writers.values():
            handle.close()
        for path in target_dir.glob("shard_*_input_*.tsv*"):
            path.unlink(missing_ok=True)

    def _flush_shard() -> None:
        nonlocal shard_index, current_count, shard_writers, shard_entries_order
        # Close all open file handles for this shard
        for _src_idx, (handle, _writer) in shard_writers.items():
            handle.close()
        # Build shard entry list preserving source order
        entries: list[Any] = []
        for src_idx in shard_entries_order:
            template, _source_path, _header, compressed = source_meta[src_idx]
            suffix = ".tsv.gz" if compressed else ".tsv"
            target = target_dir / f"shard_{shard_index:05d}_input_{src_idx:05d}{suffix}"
            if isinstance(template, dict):
                entry = dict(template)
                entry[item_path_field] = target
                entries.append(entry)
            else:
                entries.append(target)
        shards.append(entries)
        shard_index += 1
        current_count = 0
        shard_writers = {}
        shard_entries_order = []

    for source_index, (item, source_path, header, compressed) in enumerate(source_meta):
        source_row_count = 0
        with smart_open(source_path, "r", encoding="utf-8", newline="") as src_handle:
            reader = csv.DictReader(src_handle, delimiter="\t")
            runtime_header = list(reader.fieldnames or [])
            if not runtime_header:
                _cleanup_partial_shards()
                raise ValueError(f"TSV input has no header: {source_path}")
            if expected_header is None:
                expected_header = runtime_header
            elif runtime_header != expected_header:
                _cleanup_partial_shards()
                raise ValueError("All collection TSV inputs must have identical headers.")
            header = runtime_header
            for row in reader:
                if current_count >= size:
                    _flush_shard()
                # Lazily open a writer for this source in the current shard
                if source_index not in shard_writers:
                    suffix = ".tsv.gz" if compressed else ".tsv"
                    target = (
                        target_dir
                        / f"shard_{shard_index:05d}_input_{source_index:05d}{suffix}"
                    )
                    fh = smart_open(target, "w", encoding="utf-8", newline="")
                    writer = csv.DictWriter(fh, fieldnames=header, delimiter="\t")
                    writer.writeheader()
                    shard_writers[source_index] = (fh, writer)
                    shard_entries_order.append(source_index)
                _, writer = shard_writers[source_index]
                writer.writerow(row)
                current_count += 1
                source_row_count += 1
        if source_row_count == 0:
            _cleanup_partial_shards()
            raise ValueError(f"TSV input has no data rows: {source_path}")

    # Flush the last shard if it has rows
    if current_count > 0:
        _flush_shard()

    return shards


def _split_lines(
    source_path: Path,
    target_dir: Path,
    *,
    chunks: int | None,
    chunk_size: int | None,
) -> list[Path]:
    if chunk_size is None:
        # Lightweight count pass
        with smart_open(source_path, "r", encoding="utf-8") as handle:
            line_count = sum(1 for _ in handle)
        size = _chunk_size_for_count(line_count, int(chunks or 1))
    else:
        size = chunk_size

    # Stream lines into shard files
    outputs: list[Path] = []
    shard_index = 0
    current_count = 0
    out_handle = None
    with smart_open(source_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if current_count == 0:
                logical_suffix_value = strip_gz(source_path).suffix
                suffix = (
                    f"{logical_suffix_value}.gz"
                    if is_gzip_path(source_path)
                    else logical_suffix_value
                )
                target = target_dir / f"shard_{shard_index:05d}{suffix}"
                out_handle = smart_open(target, "w", encoding="utf-8")
                outputs.append(target)
            assert out_handle is not None
            out_handle.write(line)
            current_count += 1
            if current_count >= size:
                out_handle.close()
                out_handle = None
                shard_index += 1
                current_count = 0
    if out_handle is not None:
        out_handle.close()
    return outputs


def _chunk_size_for_count(count: int, chunks: int) -> int:
    if count == 0:
        return 1
    return max(1, (count + chunks - 1) // chunks)
