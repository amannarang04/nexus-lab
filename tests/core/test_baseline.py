"""Tests for baseline loading, saving, error exit codes, and comparison logic."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from nexus.core.baseline import (
    BaselineConfigError,
    BaselineNotFoundError,
    BaselineParseError,
    CanonicalizationMismatchError,
    ConfigurationMismatchError,
    CurrentRun,
    DatasetMismatchError,
    MissingMetricError,
    UnsupportedSchemaError,
    compare_baseline,
    load_baseline,
    write_baseline,
)
from nexus.core.schemas import (
    BASELINE_SCHEMA_VERSION,
    Baseline,
    BaselineConfiguration,
    BaselineDataset,
)

VALID_HASH = "sha256:" + "b" * 64
OTHER_HASH = "sha256:" + "c" * 64


def make_baseline(**overrides: Any) -> Baseline:
    """Construct a valid Baseline instance."""
    defaults: dict[str, Any] = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "nexus_version": "0.1.0",
        "created_at": datetime(2026, 2, 1, 8, 30, 0, tzinfo=UTC),
        "dataset": BaselineDataset(
            id="eval-ds",
            version="1.0.0",
            content_hash=VALID_HASH,
            hash_algorithm="sha256",
            canonicalization="v1",
        ),
        "configuration": BaselineConfiguration(k=5),
        "metrics": {
            "recall@5": 0.80,
            "precision@5": 0.60,
            "mrr": 0.75,
            "avg_latency_norm": 0.25,
        },
    }
    defaults.update(overrides)
    return Baseline(**defaults)


def make_current(**overrides: Any) -> CurrentRun:
    """Construct a valid CurrentRun matching the default baseline."""
    defaults: dict[str, Any] = {
        "dataset_content_hash": VALID_HASH,
        "canonicalization": "v1",
        "k": 5,
        "metrics": {
            "recall@5": 0.80,
            "precision@5": 0.60,
            "mrr": 0.75,
            "avg_latency_norm": 0.25,
        },
    }
    defaults.update(overrides)
    return CurrentRun(**defaults)


def test_missing_file_raises_not_found(tmp_path: Path) -> None:
    """Loading a missing baseline file raises BaselineNotFoundError."""
    with pytest.raises(BaselineNotFoundError):
        load_baseline(tmp_path / "missing.json")


def test_invalid_json_raises_parse_error(tmp_path: Path) -> None:
    """Loading malformed JSON raises BaselineParseError."""
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(BaselineParseError):
        load_baseline(bad_file)


def test_unsupported_schema_major_raises_before_full_validation(tmp_path: Path) -> None:
    """schema_version with unsupported major raises UnsupportedSchemaError."""
    future_file = tmp_path / "v2.json"
    future_file.write_text(
        json.dumps({"schema_version": "2.0.0", "future_field": True}),
        encoding="utf-8",
    )
    with pytest.raises(UnsupportedSchemaError, match="expected major version 1"):
        load_baseline(future_file)


def test_write_then_load_roundtrip_equality(tmp_path: Path) -> None:
    """Writing a baseline and loading it back preserves exact equality and formatting."""
    baseline_path = tmp_path / "nested" / "baseline.json"
    baseline = make_baseline()

    write_baseline(baseline_path, baseline)
    raw = baseline_path.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    reloaded = load_baseline(baseline_path)
    assert reloaded == baseline


@pytest.mark.parametrize(
    "exc_cls",
    [
        BaselineConfigError,
        BaselineNotFoundError,
        BaselineParseError,
        UnsupportedSchemaError,
        DatasetMismatchError,
        CanonicalizationMismatchError,
        MissingMetricError,
        ConfigurationMismatchError,
    ],
)
def test_every_error_class_has_exit_code_2(exc_cls: type[BaselineConfigError]) -> None:
    """All baseline configuration/execution error classes expose exit_code == 2."""
    assert exc_cls.exit_code == 2
    assert exc_cls("msg").exit_code == 2


def test_identical_run_passes_exit_0() -> None:
    """Identical current run passes with exit_code == 0."""
    result = compare_baseline(make_baseline(), make_current())
    assert result.passed is True
    assert result.exit_code == 0
    assert all(not c.regressed for c in result.comparisons)


def test_regression_beyond_tolerance_fails_exit_1() -> None:
    """Metric drop exceeding tolerance triggers regression and exit_code == 1."""
    current = make_current(metrics={"recall@5": 0.72, "precision@5": 0.60, "mrr": 0.75})
    result = compare_baseline(
        make_baseline(),
        current,
        tolerances={"recall@5": 0.05},
    )
    assert result.passed is False
    assert result.exit_code == 1
    recall_cmp = next(c for c in result.comparisons if c.name == "recall@5")
    assert recall_cmp.regressed is True
    assert recall_cmp.delta == pytest.approx(-0.08)


def test_regression_within_tolerance_passes_exit_0() -> None:
    """Metric drop within tolerance does not fail."""
    current = make_current(metrics={"recall@5": 0.77, "precision@5": 0.60, "mrr": 0.75})
    result = compare_baseline(
        make_baseline(),
        current,
        tolerances={"recall@5": 0.05},
    )
    assert result.passed is True
    assert result.exit_code == 0


def test_improvement_passes() -> None:
    """Metric improvements produce positive delta and exit_code == 0."""
    current = make_current(metrics={"recall@5": 0.90, "precision@5": 0.70, "mrr": 0.85})
    result = compare_baseline(make_baseline(), current)
    assert result.passed is True
    assert result.exit_code == 0
    assert all(c.delta > 0 for c in result.comparisons)


def test_dataset_hash_mismatch_raises() -> None:
    """Mismatched dataset_content_hash raises DatasetMismatchError."""
    with pytest.raises(DatasetMismatchError, match=VALID_HASH):
        compare_baseline(make_baseline(), make_current(dataset_content_hash=OTHER_HASH))


def test_canonicalization_mismatch_raises() -> None:
    """Mismatched canonicalization raises CanonicalizationMismatchError."""
    with pytest.raises(CanonicalizationMismatchError, match="v1"):
        compare_baseline(make_baseline(), make_current(canonicalization="v2"))


def test_configuration_k_mismatch_raises() -> None:
    """Mismatched k raises ConfigurationMismatchError."""
    with pytest.raises(ConfigurationMismatchError, match="expected 5, got 10"):
        compare_baseline(make_baseline(), make_current(k=10))


def test_missing_metric_in_current_and_baseline_raises() -> None:
    """Missing gated metric in either baseline or current raises MissingMetricError."""
    missing_in_current = make_current(metrics={"recall@5": 0.80, "precision@5": 0.60})
    with pytest.raises(MissingMetricError, match="mrr"):
        compare_baseline(make_baseline(), missing_in_current)

    with pytest.raises(MissingMetricError, match="ndcg@5"):
        compare_baseline(make_baseline(), make_current(), gated_metrics=["ndcg@5"])


def test_negative_tolerance_raises_value_error() -> None:
    """Negative tolerances are rejected with ValueError."""
    with pytest.raises(ValueError):
        compare_baseline(make_baseline(), make_current(), tolerances={"mrr": -0.01})


def test_default_gated_metrics_ignore_non_gated_keys() -> None:
    """Default gating only inspects mrr, recall@*, and precision@*."""
    current = make_current(
        metrics={
            "recall@5": 0.80,
            "precision@5": 0.60,
            "mrr": 0.75,
            "avg_latency_norm": 0.01,
        }
    )
    result = compare_baseline(make_baseline(), current)
    compared_names = {c.name for c in result.comparisons}
    assert compared_names == {"recall@5", "precision@5", "mrr"}
    assert result.passed is True
    assert result.exit_code == 0


def test_comparison_check_order() -> None:
    """Comparison checks fail in order: canonicalization, hash, k, missing metric."""
    baseline = make_baseline()

    with pytest.raises(CanonicalizationMismatchError):
        compare_baseline(
            baseline,
            make_current(
                canonicalization="v2",
                dataset_content_hash=OTHER_HASH,
                k=10,
                metrics={},
            ),
        )

    with pytest.raises(DatasetMismatchError):
        compare_baseline(
            baseline,
            make_current(
                dataset_content_hash=OTHER_HASH,
                k=10,
                metrics={},
            ),
        )

    with pytest.raises(ConfigurationMismatchError):
        compare_baseline(
            baseline,
            make_current(
                k=10,
                metrics={},
            ),
        )

    with pytest.raises(MissingMetricError):
        compare_baseline(
            baseline,
            make_current(metrics={}),
        )
