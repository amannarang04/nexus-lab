"""Shared base model and validation primitives for NEXUS LAB schemas."""

from pydantic import BaseModel, ConfigDict


class FrozenModel(BaseModel):
    """Immutable base model forbidding extra fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


__all__ = ["FrozenModel"]
