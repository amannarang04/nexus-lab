"""Immutable baseline schemas for regression testing."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Literal, Self

from pydantic import (
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from nexus.core.schemas.base import FrozenModel

BASELINE_SCHEMA_VERSION = "1.0.0"
SUPPORTED_SCHEMA_MAJOR = 1

_METRIC_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*(@[1-9][0-9]*)?$")


class BaselineDataset(FrozenModel):
    """Dataset identity and content-hash metadata recorded in a baseline."""

    id: str = Field(min_length=1)
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    content_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    hash_algorithm: Literal["sha256"] = "sha256"
    canonicalization: str = Field(min_length=1)


class BaselineConfiguration(FrozenModel):
    """Evaluation configuration recorded in a baseline."""

    k: int = Field(ge=1)


class Baseline(FrozenModel):
    """Versioned baseline snapshot used for `nexus test` regression gating."""

    schema_version: str = Field(default=BASELINE_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    nexus_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    dataset: BaselineDataset
    configuration: BaselineConfiguration
    metrics: Mapping[str, float]

    @field_validator("created_at")
    @classmethod
    def _validate_created_at_tz(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value

    @field_validator("metrics", mode="before")
    @classmethod
    def _validate_metrics(cls, value: object) -> Mapping[str, float]:
        if not isinstance(value, Mapping):
            raise ValueError("metrics must be a mapping")
        validated: dict[str, float] = {}
        for key, raw_val in value.items():
            if not isinstance(key, str) or not _METRIC_KEY_RE.match(key):
                raise ValueError(
                    f"invalid metric key {key!r}; expected pattern {_METRIC_KEY_RE.pattern}"
                )
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise ValueError(
                    f"metric {key!r} must be a numeric float, got {type(raw_val).__name__}"
                )
            num_val = float(raw_val)
            if not math.isfinite(num_val) or not (0.0 <= num_val <= 1.0):
                raise ValueError(
                    f"metric {key!r} must be finite and within [0.0, 1.0], got {raw_val!r}"
                )
            validated[key] = num_val
        return validated

    @field_validator("metrics", mode="after")
    @classmethod
    def _freeze_metrics(cls, value: Mapping[str, float]) -> Mapping[str, float]:
        return MappingProxyType(dict(value))

    @field_serializer("metrics")
    def _serialize_metrics(self, value: Mapping[str, float]) -> dict[str, float]:
        return dict(value)

    @model_validator(mode="after")
    def _validate_metric_k_suffixes(self) -> Self:
        for key in self.metrics:
            if "@" in key:
                _, suffix = key.split("@", 1)
                metric_k = int(suffix)
                if metric_k != self.configuration.k:
                    raise ValueError(
                        f"metric {key!r} specifies @{metric_k}, which does not match "
                        f"configuration.k={self.configuration.k}"
                    )
        return self


__all__ = [
    "BASELINE_SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_MAJOR",
    "Baseline",
    "BaselineConfiguration",
    "BaselineDataset",
]
