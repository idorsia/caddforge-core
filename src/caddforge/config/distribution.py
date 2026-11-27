"""Backend-independent partitioning settings shared by submission entry points."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DistributionConfig(BaseModel):
    """Split independent inputs into tasks and collect their results."""

    model_config = ConfigDict(extra="forbid", title="Task distribution")
    enabled: bool = False
    by: str | None = None
    chunks: int | None = Field(default=None, ge=1)
    chunk_size: int | None = Field(default=None, ge=1)
    submission: Literal["auto", "individual", "array"] = "auto"
    max_concurrent: int | None = Field(default=None, ge=1, description="Maximum running array tasks. Local chunks execute serially.")
    array_task_limit: int = Field(default=1000, ge=1)

    @model_validator(mode="after")
    def validate_partition(self) -> "DistributionConfig":
        if self.enabled and (self.chunks is None) == (self.chunk_size is None):
            raise ValueError("Enabled distribution requires exactly one of chunks or chunk_size")
        return self
