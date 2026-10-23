"""Shared restart input retention and fresh execution submission."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel as PydanticModel

from caddforge.config import BaseConfig
from caddforge.plugins import discover_tools, get_tool

from .artifact_sync import publish_closed_tree
from .execution import submit_workflow
from .filesystem import copy_verified
from .job import Job


def _copy_restart_input_path(
    path: Path,
    *,
    old_run_dir: Path,
    new_run_dir: Path,
    copied_paths: dict[Path, Path],
) -> tuple[Path, bool]:
    """Copy one old-run-bound path into the restarted run directory when needed."""
    candidate = path.expanduser()
    resolved = candidate.resolve(strict=False)
    try:
        relative = resolved.relative_to(old_run_dir)
    except ValueError:
        return path, False

    if resolved in copied_paths:
        return copied_paths[resolved], True

    if not resolved.exists():
        raise FileNotFoundError(
            f"Restart input path no longer exists: {resolved}. The restarted job still depends on files from {old_run_dir}."
        )

    target = (new_run_dir / relative).resolve()
    if not target.is_relative_to(new_run_dir.resolve()):
        raise ValueError(f"Restart destination escapes the new run directory: {target}")
    if resolved.is_dir():
        report = publish_closed_tree(resolved, target)
        if not report.complete:
            details = "; ".join(f"{item.destination}: {item.error}" for item in report.pending)
            raise OSError(f"Restart input directory could not be fully copied: {details}")
    else:
        copy_verified(resolved, target)
    copied_paths[resolved] = target
    return target, True


def _rebase_restart_value(
    value,
    *,
    old_run_dir: Path,
    new_run_dir: Path,
    copied_paths: dict[Path, Path],
):
    """Recursively rewrite config values that still point into the old run directory."""
    if isinstance(value, Path):
        return _copy_restart_input_path(
            value,
            old_run_dir=old_run_dir,
            new_run_dir=new_run_dir,
            copied_paths=copied_paths,
        )

    if isinstance(value, PydanticModel):
        changed = False
        for field_name in value.__class__.model_fields:
            current = getattr(value, field_name)
            updated, field_changed = _rebase_restart_value(
                current,
                old_run_dir=old_run_dir,
                new_run_dir=new_run_dir,
                copied_paths=copied_paths,
            )
            if field_changed:
                setattr(value, field_name, updated)
                changed = True
        return value, changed

    if isinstance(value, list):
        changed = False
        updated_items = []
        for item in value:
            updated_item, item_changed = _rebase_restart_value(
                item,
                old_run_dir=old_run_dir,
                new_run_dir=new_run_dir,
                copied_paths=copied_paths,
            )
            updated_items.append(updated_item)
            changed = changed or item_changed
        return (updated_items if changed else value), changed

    if isinstance(value, tuple):
        changed = False
        updated_items = []
        for item in value:
            updated_item, item_changed = _rebase_restart_value(
                item,
                old_run_dir=old_run_dir,
                new_run_dir=new_run_dir,
                copied_paths=copied_paths,
            )
            updated_items.append(updated_item)
            changed = changed or item_changed
        return (tuple(updated_items) if changed else value), changed

    if isinstance(value, dict):
        changed = False
        updated_items = {}
        for key, item in value.items():
            updated_item, item_changed = _rebase_restart_value(
                item,
                old_run_dir=old_run_dir,
                new_run_dir=new_run_dir,
                copied_paths=copied_paths,
            )
            updated_items[key] = updated_item
            changed = changed or item_changed
        return (updated_items if changed else value), changed

    if isinstance(value, set):
        changed = False
        updated_items = []
        for item in value:
            updated_item, item_changed = _rebase_restart_value(
                item,
                old_run_dir=old_run_dir,
                new_run_dir=new_run_dir,
                copied_paths=copied_paths,
            )
            updated_items.append(updated_item)
            changed = changed or item_changed
        return (set(updated_items) if changed else value), changed

    return value, False


def rebase_restart_bound_paths(
    cfg: BaseConfig,
    *,
    old_run_dir: Path,
    new_run_dir: Path,
) -> bool:
    """Copy config-referenced files from the old run into the restarted run."""
    copied_paths: dict[Path, Path] = {}
    changed = False
    from caddforge.pipeline.workflow import PipelineRunConfig
    if isinstance(cfg, PipelineRunConfig):
        for stage in cfg.pipeline.stages:
            tool = get_tool(*stage.tool.split("/", 1))
            typed = tool.config_cls.model_validate(stage.config)
            typed.registry_path, typed.run_directory = cfg.registry_path, None
            changed |= rebase_restart_bound_paths(typed, old_run_dir=old_run_dir, new_run_dir=new_run_dir)
            stage.config = typed.model_dump(mode="json")
        cfg.resume, cfg.reviewed_stage_fingerprints = False, {}
    for field_name in cfg.__class__.model_fields:
        current = getattr(cfg, field_name)
        updated, field_changed = _rebase_restart_value(
            current,
            old_run_dir=old_run_dir,
            new_run_dir=new_run_dir,
            copied_paths=copied_paths,
        )
        if field_changed:
            setattr(cfg, field_name, updated)
            changed = True
    return changed


def load_recorded_config(job: Job, config_cls: type[BaseConfig]) -> BaseConfig:
    """Load the original validated config without replacing compute preferences."""
    root = Path(job.run_directory)
    path = next(
        (root / name for name in ("config.json", "config.yaml", "config.yml") if (root / name).is_file()),
        None,
    )
    if path is None:
        raise FileNotFoundError("The recorded configuration is unavailable")
    return config_cls.from_json(path) if path.suffix == ".json" else config_cls.from_yaml(path)


def restart_recorded_job(
    job: Job,
    *,
    registry_path: Path,
    runs_root: Path,
    local_async: bool = False,
    job_preparer: Callable[[Any, Job], None] | None = None,
    prepared_job_callback: Callable[[Job], None] | None = None,
) -> Job:
    """Create a new job and retain original-run inputs before submitting once."""
    section = job.metadata.get("section")
    if not section:
        matches = [name for name, entries in discover_tools().items() if job.tool_name in entries]
        if len(matches) != 1:
            raise LookupError("Recorded tool section is missing or ambiguous")
        section = matches[0]
    tool = get_tool(section, job.tool_name)
    if job.run_directory is None:
        raise ValueError("The original run directory is not recorded")
    old_root = Path(job.run_directory).resolve()
    cfg = load_recorded_config(job, tool.config_cls)
    cfg.registry_path = registry_path.resolve()
    cfg.backend = job.backend
    cfg.run_directory = None
    workflow = tool.workflow_cls(cfg)

    def retain(prepared: Job) -> None:
        prepared.tool_name = job.tool_name
        prepared.metadata.update(section=section, restarted_from_job_id=job.id)
        rebase_restart_bound_paths(
            cfg, old_run_dir=old_root, new_run_dir=Path(prepared.run_directory)
        )
        if job_preparer is not None:
            job_preparer(cfg, prepared)
        workflow.config = cfg
        if prepared_job_callback is not None:
            prepared_job_callback(prepared)

    return submit_workflow(
        workflow,
        cfg,
        backend_name=cfg.backend,
        registry_path=registry_path,
        runs_root=runs_root,
        local_async=local_async,
        input_ports=tuple(getattr(tool.plugin, "input_ports", ())),
        prepared_job_callback=retain,
    )
