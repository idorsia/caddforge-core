"""Execution-time materialization of declared transparent gzip inputs."""

from __future__ import annotations

import errno
import gzip
import hashlib
import os
import re
import shutil
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from pydantic import BaseModel

from .artifacts import InputCompressionPolicy, InputPort
from .compression import is_gzip_file, is_gzip_path, logical_name
from .job import Job
from .result import Result
from .runtime_context import RuntimeContext, invoke_workflow_callable

_SELECTOR_PART = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\[\])?$")


def iter_input_paths(config: BaseModel, input_ports: Iterable[InputPort]) -> Iterable[Path]:
    """Enumerate existing declared files for retention/provenance, including selectors."""
    seen: set[Path] = set()

    def files(value):
        if isinstance(value, (list, tuple)):
            for item in value:
                yield from files(item)
        elif isinstance(value, (str, Path)):
            path = Path(value).expanduser()
            if path.is_file():
                yield path.resolve()

    for port in input_ports:
        for address in _selector_addresses(
            config, port.runtime_selector or port.config_field, optional=not port.required
        ):
            for path in files(_get_at_address(config, address)):
                if path not in seen:
                    seen.add(path)
                    yield path


@dataclass(frozen=True)
class RuntimeInputBinding:
    """One config value that must be materialized before tool execution."""

    address: tuple[str | int, ...]
    source: Path


@dataclass(frozen=True)
class RuntimeInputPlan:
    """Serializable execution-time input plan."""

    bindings: tuple[RuntimeInputBinding, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.bindings)


def _get_member(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value[name]
    return getattr(value, name)


def _set_member(value: Any, name: str, replacement: Any) -> None:
    if isinstance(value, dict):
        value[name] = replacement
    else:
        setattr(value, name, replacement)


def selector_parts(selector: str) -> list[str]:
    """Validate runtime input syntax without constructing a configuration."""
    parts = selector.split(".")
    if not selector or any(not _SELECTOR_PART.fullmatch(part) for part in parts):
        raise ValueError(
            f"Invalid input selector '{selector}'. Use dotted fields and optional [] collection "
            "segments, for example 'input_files[].path'."
        )

    return parts


def _selector_addresses(
    root: Any, selector: str, *, optional: bool = False
) -> list[tuple[str | int, ...]]:
    parts = selector_parts(selector)
    current: list[tuple[Any, tuple[str | int, ...]]] = [(root, ())]
    for part in parts:
        expand = part.endswith("[]")
        name = part[:-2] if expand else part
        next_values: list[tuple[Any, tuple[str | int, ...]]] = []
        for value, address in current:
            if value is None and optional and "[]" not in selector:
                # A nullable parent model need not exist when its file was omitted.
                continue
            try:
                child = _get_member(value, name)
            except (AttributeError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"Input selector '{selector}' cannot resolve field '{name}'."
                ) from exc
            child_address = (*address, name)
            if expand:
                if not isinstance(child, (list, tuple)):
                    raise ValueError(
                        f"Input selector '{selector}' expects '{name}' to be a collection."
                    )
                next_values.extend(
                    (item, (*child_address, index)) for index, item in enumerate(child)
                )
            else:
                next_values.append((child, child_address))
        current = next_values

    addresses: list[tuple[str | int, ...]] = []

    def _append_paths(value: Any, address: tuple[str | int, ...]) -> None:
        if isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                _append_paths(item, (*address, index))
            return
        addresses.append(address)

    for value, address in current:
        _append_paths(value, address)
    return addresses


def _get_at_address(root: Any, address: tuple[str | int, ...]) -> Any:
    value = root
    for part in address:
        value = value[part] if isinstance(part, int) else _get_member(value, part)
    return value


def _replace_at_address(root: Any, address: tuple[str | int, ...], replacement: Any) -> None:
    if not address:
        raise ValueError("Runtime input address cannot be empty.")

    def _replace(value: Any, remaining: tuple[str | int, ...]) -> Any:
        part = remaining[0]
        if len(remaining) == 1:
            if isinstance(part, int):
                if isinstance(value, tuple):
                    items = list(value)
                    items[part] = replacement
                    return tuple(items)
                value[part] = replacement
            else:
                _set_member(value, part, replacement)
            return value

        child = value[part] if isinstance(part, int) else _get_member(value, part)
        updated = _replace(child, remaining[1:])
        if updated is not child:
            if isinstance(part, int):
                if isinstance(value, tuple):
                    items = list(value)
                    items[part] = updated
                    return tuple(items)
                value[part] = updated
            else:
                _set_member(value, part, updated)
        return value

    _replace(root, address)


def build_runtime_input_plan(
    config: BaseModel,
    input_ports: Iterable[InputPort],
) -> RuntimeInputPlan:
    """Build and validate a plan while retaining original config paths."""
    bindings: list[RuntimeInputBinding] = []
    seen_addresses: set[tuple[str | int, ...]] = set()
    for port in input_ports:
        if not isinstance(port, InputPort):
            continue
        try:
            policy = InputCompressionPolicy(port.compression)
        except ValueError as exc:
            raise ValueError(
                f"InputPort '{port.name}' has unsupported compression policy '{port.compression}'."
            ) from exc
        if policy is InputCompressionPolicy.NATIVE:
            continue
        selector = port.runtime_selector or port.config_field
        for address in _selector_addresses(config, selector, optional=not port.required):
            value = _get_at_address(config, address)
            if value is None or not isinstance(value, (str, Path)) or not is_gzip_path(value):
                continue
            if address in seen_addresses:
                raise ValueError(f"Multiple InputPorts select gzip config value '{selector}'.")
            source = Path(value).expanduser()
            if not source.is_file():
                raise FileNotFoundError(f"Declared gzip input does not exist: {source}")
            source = source.resolve()
            if not is_gzip_file(source):
                raise ValueError(f"Declared gzip input is not valid gzip data: {source}")
            bindings.append(RuntimeInputBinding(address=address, source=source))
            seen_addresses.add(address)
    return RuntimeInputPlan(tuple(bindings))


def _staging_root(mode: str, job: Job, context: RuntimeContext) -> Path:
    if mode == "node_local":
        return context.scratch_subdir("caddforge/runtime_inputs") / job.id
    if mode == "shared":
        return context.run_dir / ".caddforge" / "runtime_inputs" / job.id
    if mode == "local":
        return Path(tempfile.mkdtemp(prefix=f"caddforge-{job.id}-inputs-"))
    raise ValueError(f"Unsupported runtime input staging mode: {mode}")


def materialize_gzip_input(source: Path, root: Path) -> Path:
    """Stream one gzip wrapper into a collision-safe path below ``root``."""
    digest = hashlib.sha256(os.fsencode(str(source))).hexdigest()[:16]
    destination = root / digest / logical_name(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.part")
    try:
        with gzip.open(source, "rb") as src, temporary.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        os.replace(temporary, destination)
    except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Corrupt gzip input '{source}': {exc}") from exc
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        if exc.errno == errno.ENOSPC:
            raise RuntimeError(
                f"Insufficient runtime scratch space while decompressing '{source}' into "
                f"'{root}'. Request more local scratch or provide an uncompressed input."
            ) from exc
        raise RuntimeError(
            f"Failed to materialize gzip input '{source}' in runtime scratch '{root}': {exc}"
        ) from exc
    return destination


def _remap_result_value(value: Any, remaps: dict[Path, Path]) -> Any:
    if isinstance(value, Path):
        return remaps.get(value.expanduser().resolve(), value)
    if isinstance(value, str):
        try:
            resolved = Path(value).expanduser().resolve()
        except OSError:
            return value
        replacement = remaps.get(resolved)
        return str(replacement) if replacement is not None else value
    if isinstance(value, list):
        return [_remap_result_value(item, remaps) for item in value]
    if isinstance(value, tuple):
        return tuple(_remap_result_value(item, remaps) for item in value)
    if isinstance(value, dict):
        return {key: _remap_result_value(item, remaps) for key, item in value.items()}
    return value


@dataclass
class RuntimeInputAdapter:
    """Serializable callable that applies an input plan only during execution."""

    run_callable: Callable[..., Result]
    plan: RuntimeInputPlan
    staging_mode: str

    def __call__(self, job: Job, context: RuntimeContext) -> Result:
        workflow = getattr(self.run_callable, "__self__", None)
        config = getattr(workflow, "config", None)
        if config is None:
            raise RuntimeError("Runtime gzip staging requires a bound workflow with a config.")

        root = _staging_root(self.staging_mode, job, context)
        originals: list[tuple[tuple[str | int, ...], Any]] = []
        cache: dict[Path, Path] = {}
        remaps: dict[Path, Path] = {}
        try:
            root.mkdir(parents=True, exist_ok=True)
            for binding in self.plan.bindings:
                current = _get_at_address(config, binding.address)
                originals.append((binding.address, current))
                materialized = cache.get(binding.source)
                if materialized is None:
                    materialized = materialize_gzip_input(binding.source, root)
                    cache[binding.source] = materialized
                    remaps[materialized.resolve()] = binding.source
                replacement: Any = str(materialized) if isinstance(current, str) else materialized
                _replace_at_address(config, binding.address, replacement)
            result = invoke_workflow_callable(self.run_callable, job, context)
            result.paths = _remap_result_value(result.paths, remaps)
            return result
        finally:
            for address, original in reversed(originals):
                _replace_at_address(config, address, original)
            shutil.rmtree(root, ignore_errors=True)


def wrap_runtime_inputs(
    run_callable: Callable[..., Result],
    plan: RuntimeInputPlan,
    *,
    staging_mode: str,
) -> Callable[..., Result]:
    """Wrap a workflow callable only when transparent inputs were declared."""
    if not plan:
        return run_callable
    return RuntimeInputAdapter(run_callable, plan, staging_mode)
