"""Baseline persistence, loading, and regression comparison logic."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar

from pydantic import Field, ValidationError, field_serializer, field_validator

from nexus.core.schemas.base import FrozenModel
from nexus.core.schemas.baseline import SUPPORTED_SCHEMA_MAJOR, Baseline

_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


class BaselineConfigError(Exception):
    """Base exception for execution or configuration errors (exit code 2)."""

    exit_code: ClassVar[int] = 2


class BaselineNotFoundError(BaselineConfigError):
    """Raised when the baseline file does not exist."""


class BaselineParseError(BaselineConfigError):
    """Raised when the baseline file contains invalid JSON or fails schema validation."""


class UnsupportedSchemaError(BaselineConfigError):
    """Raised when the baseline schema major version is not supported."""


class DatasetMismatchError(BaselineConfigError):
    """Raised when current dataset content hash differs from baseline."""


class CanonicalizationMismatchError(BaselineConfigError):
    """Raised when current canonicalization version differs from baseline."""


class MissingMetricError(BaselineConfigError):
    """Raised when a gated metric is missing from the baseline or current run."""


class ConfigurationMismatchError(BaselineConfigError):
    """Raised when evaluation configuration (e.g. k) differs from baseline."""


class CurrentRun(FrozenModel):
    """Evaluation run results to compare against a saved Baseline."""

    dataset_content_hash: str = Field(min_length=1)
    canonicalization: str = Field(min_length=1)
    k: int = Field(ge=1)
    metrics: Mapping[str, float]

    @field_validator("metrics", mode="before")
    @classmethod
    def _validate_metrics(cls, value: object) -> Mapping[str, float]:
        if not isinstance(value, Mapping):
            raise ValueError("metrics must be a mapping")
        validated: dict[str, float] = {}
        for key, raw_val in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"metric keys must be non-empty strings, got {key!r}")
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise ValueError(
                    f"metric {key!r} must be a numeric float, got {type(raw_val).__name__}"
                )
            num_val = float(raw_val)
            if not math.isfinite(num_val):
                raise ValueError(f"metric {key!r} must be finite, got {raw_val!r}")
            validated[key] = num_val
        return validated

    @field_validator("metrics", mode="after")
    @classmethod
    def _freeze_metrics(cls, value: Mapping[str, float]) -> Mapping[str, float]:
        return MappingProxyType(dict(value))

    @field_serializer("metrics")
    def _serialize_metrics(self, value: Mapping[str, float]) -> dict[str, float]:
        return dict(value)


class MetricComparison(FrozenModel):
    """Comparison outcome for a single gated metric."""

    name: str
    baseline: float
    current: float
    delta: float
    regressed: bool


class ComparisonResult(FrozenModel):
    """Aggregate regression comparison result across all gated metrics."""

    comparisons: tuple[MetricComparison, ...]

    @property
    def passed(self) -> bool:
        """Return True when no gated metric regressed."""
        return not any(item.regressed for item in self.comparisons)

    @property
    def exit_code(self) -> int:
        """Return 0 when comparison passed, or 1 when any metric regressed."""
        return 0 if self.passed else 1


def write_baseline(path: Path | str, baseline: Baseline) -> None:
    """Write a baseline to disk as deterministic UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(baseline.model_dump_json())
    rendered = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    target.write_text(rendered, encoding="utf-8")


def load_baseline(path: Path | str) -> Baseline:
    """Load and validate a baseline JSON file, enforcing schema major checks first."""
    target = Path(path)
    if not target.is_file():
        raise BaselineNotFoundError(
            f"Baseline file not found: expected existing file at {target}, got missing path."
        )

    try:
        raw_text = target.read_text(encoding="utf-8")
        raw_data: object = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BaselineParseError(
            f"Invalid baseline JSON at {target}: expected valid UTF-8 JSON, got error: {exc}"
        ) from exc

    if not isinstance(raw_data, dict):
        raise BaselineParseError(
            f"Invalid baseline shape at {target}: expected JSON object, "
            f"got {type(raw_data).__name__}."
        )

    if "schema_version" in raw_data:
        raw_version = raw_data["schema_version"]
        if not isinstance(raw_version, str):
            raise BaselineParseError(
                f"Invalid schema_version at {target}: expected semver string, "
                f"got {type(raw_version).__name__}."
            )
        match = _SEMVER_RE.match(raw_version)
        if match is None:
            raise BaselineParseError(
                f"Invalid schema_version at {target}: expected semver X.Y.Z, got {raw_version!r}."
            )
        major = int(match.group(1))
        if major != SUPPORTED_SCHEMA_MAJOR:
            raise UnsupportedSchemaError(
                f"Unsupported baseline schema_version at {target}: "
                f"expected major version {SUPPORTED_SCHEMA_MAJOR}, got {major} ({raw_version!r})."
            )

    try:
        return Baseline.model_validate(raw_data)
    except ValidationError as exc:
        raise BaselineParseError(
            f"Baseline schema validation failed at {target}: "
            f"expected valid Baseline v{SUPPORTED_SCHEMA_MAJOR}.x schema, got error: {exc}"
        ) from exc


def _default_gated_metrics(baseline: Baseline) -> tuple[str, ...]:
    return tuple(
        key
        for key in baseline.metrics
        if key == "mrr" or key.startswith("recall@") or key.startswith("precision@")
    )


def compare_baseline(
    baseline: Baseline,
    current: CurrentRun,
    gated_metrics: Sequence[str] | None = None,
    tolerances: Mapping[str, float] | None = None,
) -> ComparisonResult:
    """Compare a current run against a baseline under strict comparability checks."""
    if tolerances is not None:
        for metric_name, tol in tolerances.items():
            if not math.isfinite(tol) or tol < 0.0:
                raise ValueError(
                    f"Tolerance for {metric_name!r} must be finite and >= 0.0, got {tol!r}"
                )

    if current.canonicalization != baseline.dataset.canonicalization:
        raise CanonicalizationMismatchError(
            f"Canonicalization mismatch: expected {baseline.dataset.canonicalization!r}, "
            f"got {current.canonicalization!r}."
        )

    if current.dataset_content_hash != baseline.dataset.content_hash:
        raise DatasetMismatchError(
            f"Dataset content hash mismatch: expected {baseline.dataset.content_hash!r}, "
            f"got {current.dataset_content_hash!r}."
        )

    if current.k != baseline.configuration.k:
        raise ConfigurationMismatchError(
            f"Configuration mismatch for k: expected {baseline.configuration.k}, got {current.k}."
        )

    target_metrics = (
        _default_gated_metrics(baseline) if gated_metrics is None else tuple(gated_metrics)
    )

    comparisons: list[MetricComparison] = []
    for metric_name in target_metrics:
        if metric_name not in baseline.metrics:
            raise MissingMetricError(
                f"Missing gated metric {metric_name!r}: expected metric in baseline "
                f"(available: {sorted(baseline.metrics)}), got missing."
            )
        if metric_name not in current.metrics:
            raise MissingMetricError(
                f"Missing gated metric {metric_name!r}: expected metric in current run "
                f"(available: {sorted(current.metrics)}), got missing."
            )

        baseline_val = baseline.metrics[metric_name]
        current_val = current.metrics[metric_name]
        tol = 0.0 if tolerances is None else tolerances.get(metric_name, 0.0)
        delta = current_val - baseline_val
        regressed = current_val < baseline_val - tol
        comparisons.append(
            MetricComparison(
                name=metric_name,
                baseline=baseline_val,
                current=current_val,
                delta=delta,
                regressed=regressed,
            )
        )

    return ComparisonResult(comparisons=tuple(comparisons))


__all__ = [
    "BaselineConfigError",
    "BaselineNotFoundError",
    "BaselineParseError",
    "CanonicalizationMismatchError",
    "ComparisonResult",
    "ConfigurationMismatchError",
    "CurrentRun",
    "DatasetMismatchError",
    "MetricComparison",
    "MissingMetricError",
    "UnsupportedSchemaError",
    "compare_baseline",
    "load_baseline",
    "write_baseline",
]
