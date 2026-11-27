"""Base configuration model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, get_args, get_origin

import yaml
from .distribution import DistributionConfig
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.fields import PydanticUndefined

try:
    import petname as _petname
except Exception:  # pragma: no cover - fallback only when dependency is unavailable at runtime
    _petname = None


def generate_default_job_name() -> str | None:
    """Return a generated human-readable job name when petname is available."""
    if _petname is not None:
        return _petname.Generate(3)
    return None


def _generate_default_job_name() -> str | None:
    """Backward-compatible private alias for job-name generation."""
    return generate_default_job_name()


class BaseConfig(BaseModel):
    """Common config options shared across tools."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    run_directory: Path | None = None
    registry_path: Path | None = None
    backend: str = "local"
    distribution: DistributionConfig = Field(default_factory=DistributionConfig)
    slurm_partition: str | None = None
    slurm_python_executable: str | None = None
    slurm_time: str | None = None
    slurm_account: str | None = None
    sbatch_options: list[str] = Field(default_factory=list)
    slurm_setup_commands: list[str] = Field(default_factory=list)
    job_name: str | None = None
    export_results: bool = False
    progress_update_interval_seconds: float = Field(
        5, gt=0, description="Minimum interval between measured stage reports."
    )
    heartbeat_interval_seconds: float = Field(
        30, gt=0, description="Quiet-worker activity heartbeat interval."
    )
    log_sync_interval_seconds: float = Field(
        30, gt=0, description="Scratch log and progress copy-back interval."
    )
    slurm_nodes: int = 1
    slurm_ntasks: int = 1
    slurm_cpus_per_task: int = 1
    slurm_env_pack_path: Path | None = None
    slurm_env_cache_enabled: bool = True
    slurm_env_cache_dir: Path | None = None
    slurm_wheelhouse_path: Path | None = None
    slurm_requirements_path: Path | None = None

    @model_validator(mode="after")
    def _validate_slurm_env_sources(self):
        """Validate mutual exclusivity for Slurm environment sources.

        Returns:
            BaseConfig: Validated config instance.

        Raises:
            ValueError: If mutually exclusive Slurm environment options are provided.
        """
        has_env_pack = self.slurm_env_pack_path is not None
        has_wheelhouse = self.slurm_wheelhouse_path is not None
        has_requirements = self.slurm_requirements_path is not None
        if has_env_pack and (has_wheelhouse or has_requirements):
            raise ValueError(
                "slurm_env_pack_path is mutually exclusive with wheelhouse/requirements paths."
            )
        if has_wheelhouse ^ has_requirements:
            raise ValueError(
                "Both slurm_wheelhouse_path and slurm_requirements_path must be provided together."
            )
        if self.slurm_env_cache_dir is not None and not self.slurm_env_cache_dir.is_absolute():
            raise ValueError("slurm_env_cache_dir must be an absolute compute-node path.")
        if self.job_name is None or not str(self.job_name).strip():
            generated = _generate_default_job_name()
            self.job_name = generated if generated else None
        else:
            self.job_name = str(self.job_name).strip()
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BaseConfig":
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML config file.

        Returns:
            BaseConfig: Parsed and validated configuration.
        """
        with Path(path).open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return cls.model_validate(data)

    @classmethod
    def from_json(cls, path: str | Path) -> "BaseConfig":
        """Load configuration from a JSON file.

        Args:
            path: Path to the JSON config file.

        Returns:
            BaseConfig: Parsed and validated configuration.
        """
        with Path(path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return cls.model_validate(data)

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        """Return a dict with defaults or placeholders for required fields.

        Returns:
            dict[str, Any]: Example config mapping.
        """
        example: dict[str, Any] = {}
        for name, field in cls.model_fields.items():
            value = field.get_default(call_default_factory=True)
            annotation = field.annotation
            item = get_args(annotation)[0] if get_origin(annotation) is list else None
            if (
                item is not None
                and isinstance(item, type)
                and issubclass(item, BaseModel)
                and (value is PydanticUndefined or not value)
            ):
                example[name] = [_nested_model_example(item)]
            elif value is PydanticUndefined:
                example[name] = (
                    _nested_model_example(annotation)
                    if isinstance(annotation, type) and issubclass(annotation, BaseModel)
                    else "<REQUIRED>"
                )
            else:
                if isinstance(value, BaseModel):
                    example[name] = value.model_dump(mode="json")
                elif isinstance(value, Path):
                    example[name] = str(value)
                else:
                    example[name] = value
        return example


def _nested_model_example(model: type[BaseModel]) -> dict[str, Any]:
    """Expose nested list-item fields without maintaining parallel config schemas."""
    from pydantic_core import to_jsonable_python

    result = {}
    for name, field in model.model_fields.items():
        value = field.get_default(call_default_factory=True)
        if value is PydanticUndefined and field.examples:
            value = field.examples[0]
        annotation = field.annotation
        item = get_args(annotation)[0] if get_origin(annotation) is list else None
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            result[name] = _nested_model_example(annotation)
        elif (
            isinstance(item, type)
            and issubclass(item, BaseModel)
            and (value is PydanticUndefined or not value)
        ):
            result[name] = [_nested_model_example(item)]
        else:
            result[name] = "<REQUIRED>" if value is PydanticUndefined else to_jsonable_python(value)
    return result
