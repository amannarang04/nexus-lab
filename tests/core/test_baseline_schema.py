"""Tests for baseline schema validation and serialization."""

from __future__ import annotations

from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any

import pytest
from pydantic import ValidationError

from nexus.core.schemas import (
    BASELINE_SCHEMA_VERSION,
    SUPPORTED_SCHEMA_MAJOR,
    Baseline,
    BaselineConfiguration,
    BaselineDataset,
)

VALID_HASH = "sha256:" + "a" * 64


def make_baseline(**overrides: Any) -> Baseline:
    """Construct a valid Baseline instance with optional overrides."""
    defaults: dict[str, Any] = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "nexus_version": "0.1.0",
        "created_at": datetime(2026, 1, 15, 12, 0, 0, tzinfo=UTC),
        "dataset": BaselineDataset(
            id="eval-set-1",
            version="1.0.0",
            content_hash=VALID_HASH,
            hash_algorithm="sha256",
            canonicalization="v1",
        ),
        "configuration": BaselineConfiguration(k=5),
        "metrics": {"recall@5": 0.85, "precision@5": 0.6, "mrr": 0.78},
    }
    defaults.update(overrides)
    return Baseline(**defaults)


def test_baseline_json_roundtrip_equality() -> None:
    """Valid baseline round-trips through JSON with exact equality."""
    assert SUPPORTED_SCHEMA_MAJOR == 1
    baseline = make_baseline()
    reloaded = Baseline.model_validate_json(baseline.model_dump_json())
    assert reloaded == baseline
    assert isinstance(reloaded.metrics, MappingProxyType)


@pytest.mark.parametrize(
    "bad_hash",
    [
        "a" * 64,
        "sha256:" + "a" * 63,
        "sha256:" + "A" * 64,
        "md5:" + "a" * 32,
    ],
)
def test_bad_content_hash_rejected(bad_hash: str) -> None:
    """Invalid content_hash format is rejected."""
    with pytest.raises(ValidationError):
        BaselineDataset(
            id="ds",
            version="1.0.0",
            content_hash=bad_hash,
            hash_algorithm="sha256",
            canonicalization="v1",
        )


@pytest.mark.parametrize("bad_val", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")])
def test_metric_out_of_range_or_non_finite_rejected(bad_val: float) -> None:
    """Metrics outside [0.0, 1.0] or non-finite values are rejected."""
    with pytest.raises(ValidationError):
        make_baseline(metrics={"mrr": bad_val})


@pytest.mark.parametrize("bad_key", ["MRR", "1recall", "recall@0", "recall@", "recall@-5", "a.b"])
def test_bad_metric_key_rejected(bad_key: str) -> None:
    """Metric keys violating the allowed naming regex are rejected."""
    with pytest.raises(ValidationError):
        make_baseline(metrics={bad_key: 0.5})


def test_metric_k_suffix_mismatch_rejected() -> None:
    """Metric key with @N not matching configuration.k is rejected."""
    with pytest.raises(ValidationError):
        make_baseline(
            configuration=BaselineConfiguration(k=5),
            metrics={"recall@10": 0.8},
        )


def test_naive_created_at_rejected() -> None:
    """Timezone-naive created_at datetime on Baseline is rejected."""
    with pytest.raises(ValidationError):
        make_baseline(created_at=datetime(2026, 1, 15, 12, 0, 0))


def test_metrics_mapping_is_read_only() -> None:
    """Baseline.metrics is wrapped in a read-only MappingProxyType."""
    baseline = make_baseline()
    assert isinstance(baseline.metrics, MappingProxyType)
    with pytest.raises(TypeError):
        baseline.metrics["mrr"] = 0.0  # type: ignore[index]
