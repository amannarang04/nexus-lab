"""Tests for the pure evaluator, results file loader, and baseline integration."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

import pytest

from nexus.core.baseline import compare_baseline
from nexus.core.hashing import CANONICALIZATION_VERSION, dataset_content_hash
from nexus.core.schemas import (
    BASELINE_SCHEMA_VERSION,
    Baseline,
    BaselineConfiguration,
    BaselineDataset,
    EvalDataset,
    EvalQuery,
)
from nexus.evaluation.evaluator import (
    EvaluationInputError,
    EvaluationReport,
    RetrievalResult,
    evaluate,
    load_results_file,
)
from nexus.storage.datasets import load_dataset_file

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DATASET_PATH = REPO_ROOT / "examples" / "demo_dataset.json"
DEMO_RESULTS_PATH = REPO_ROOT / "examples" / "demo_results.json"


def _sample_dataset() -> EvalDataset:
    return EvalDataset(
        dataset_id="sample",
        version="1.0.0",
        queries=(
            EvalQuery(query_id="q2", query="Second?", relevant_chunk_ids=("c2",)),
            EvalQuery(query_id="q1", query="First?", relevant_chunk_ids=("c1", "c3")),
        ),
    )


def test_evaluate_demo_dataset_matches_hand_computed_macro_averages() -> None:
    """Macro averages on demo dataset + demo results match hand-computed values."""
    dataset = load_dataset_file(DEMO_DATASET_PATH)
    results = load_results_file(DEMO_RESULTS_PATH)

    report = evaluate(dataset, results, k=2)

    assert set(report.metrics.keys()) == {"recall@2", "precision@2", "mrr"}
    assert report.metrics["recall@2"] == pytest.approx(0.5)
    assert report.metrics["precision@2"] == pytest.approx(0.4)
    assert report.metrics["mrr"] == pytest.approx(2.0 / 3.0)
    assert [score.query_id for score in report.query_scores] == ["q1", "q2", "q3", "q4", "q5"]


def test_evaluate_sorts_query_scores_by_query_id() -> None:
    """query_scores are sorted lexicographically by query_id."""
    dataset = _sample_dataset()
    results = (
        RetrievalResult(query_id="q2", retrieved_chunk_ids=("c2",)),
        RetrievalResult(query_id="q1", retrieved_chunk_ids=("c1",)),
    )
    report = evaluate(dataset, results, k=1)
    assert [score.query_id for score in report.query_scores] == ["q1", "q2"]


def test_evaluate_empty_retrieval_scores_zero_not_skipped() -> None:
    """A query with empty retrieved_chunk_ids scores 0.0 on all metrics and counts in mean."""
    dataset = _sample_dataset()
    results = (
        RetrievalResult(query_id="q1", retrieved_chunk_ids=("c1", "c3")),
        RetrievalResult(query_id="q2", retrieved_chunk_ids=()),
    )
    report = evaluate(dataset, results, k=2)

    q2_score = next(item for item in report.query_scores if item.query_id == "q2")
    assert q2_score.recall == 0.0
    assert q2_score.precision == 0.0
    assert q2_score.reciprocal_rank == 0.0
    assert report.metrics["recall@2"] == pytest.approx(0.5)
    assert report.metrics["precision@2"] == pytest.approx(0.5)
    assert report.metrics["mrr"] == pytest.approx(0.5)


def test_evaluate_missing_result_raises_evaluation_input_error() -> None:
    """Missing retrieval result for a dataset query raises EvaluationInputError."""
    dataset = _sample_dataset()
    results = (RetrievalResult(query_id="q1", retrieved_chunk_ids=("c1",)),)

    with pytest.raises(EvaluationInputError, match="Missing results") as exc_info:
        evaluate(dataset, results, k=2)
    assert isinstance(exc_info.value, ValueError)
    assert exc_info.value.exit_code == 2


def test_evaluate_unknown_query_id_raises_evaluation_input_error() -> None:
    """Result referencing unknown query_id raises EvaluationInputError."""
    dataset = _sample_dataset()
    results = (
        RetrievalResult(query_id="q1", retrieved_chunk_ids=("c1",)),
        RetrievalResult(query_id="q2", retrieved_chunk_ids=("c2",)),
        RetrievalResult(query_id="q99", retrieved_chunk_ids=("c99",)),
    )

    with pytest.raises(EvaluationInputError, match="unknown query_id") as exc_info:
        evaluate(dataset, results, k=2)
    assert exc_info.value.exit_code == 2


def test_evaluate_duplicate_result_raises_evaluation_input_error() -> None:
    """Duplicate results for the same query_id raise EvaluationInputError."""
    dataset = _sample_dataset()
    results = (
        RetrievalResult(query_id="q1", retrieved_chunk_ids=("c1",)),
        RetrievalResult(query_id="q1", retrieved_chunk_ids=("c3",)),
        RetrievalResult(query_id="q2", retrieved_chunk_ids=("c2",)),
    )

    with pytest.raises(EvaluationInputError, match="Duplicate results") as exc_info:
        evaluate(dataset, results, k=2)
    assert exc_info.value.exit_code == 2


def test_evaluate_invalid_k_raises_evaluation_input_error() -> None:
    """k < 1 raises EvaluationInputError."""
    dataset = _sample_dataset()
    results = (
        RetrievalResult(query_id="q1", retrieved_chunk_ids=("c1",)),
        RetrievalResult(query_id="q2", retrieved_chunk_ids=("c2",)),
    )
    with pytest.raises(EvaluationInputError, match="k must be >= 1") as exc_info:
        evaluate(dataset, results, k=0)
    assert exc_info.value.exit_code == 2


def test_evaluation_report_json_roundtrip_and_read_only_metrics() -> None:
    """EvaluationReport round-trips through JSON and exposes read-only metrics."""
    dataset = _sample_dataset()
    results = (
        RetrievalResult(query_id="q1", retrieved_chunk_ids=("c1", "c3")),
        RetrievalResult(query_id="q2", retrieved_chunk_ids=("c2",)),
    )
    report = evaluate(dataset, results, k=2)

    assert isinstance(report.metrics, MappingProxyType)
    with pytest.raises(TypeError):
        report.metrics["mrr"] = 0.0  # type: ignore[index]

    reloaded = EvaluationReport.model_validate_json(report.model_dump_json())
    assert reloaded == report
    assert isinstance(reloaded.metrics, MappingProxyType)


def test_to_current_run_integrates_with_compare_baseline() -> None:
    """EvaluationReport.to_current_run() integrates with compare_baseline (exit 0 and exit 1)."""
    dataset = load_dataset_file(DEMO_DATASET_PATH)
    good_results = load_results_file(DEMO_RESULTS_PATH)
    good_report = evaluate(dataset, good_results, k=2)

    baseline = Baseline(
        schema_version=BASELINE_SCHEMA_VERSION,
        nexus_version="0.1.0",
        created_at=datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC),
        dataset=BaselineDataset(
            id=dataset.dataset_id,
            version=dataset.version,
            content_hash=dataset_content_hash(dataset),
            hash_algorithm="sha256",
            canonicalization=CANONICALIZATION_VERSION,
        ),
        configuration=BaselineConfiguration(k=2),
        metrics=dict(good_report.metrics),
    )

    pass_cmp = compare_baseline(baseline, good_report.to_current_run())
    assert pass_cmp.passed is True
    assert pass_cmp.exit_code == 0

    degraded_results = tuple(
        RetrievalResult(query_id=item.query_id, retrieved_chunk_ids=()) for item in good_results
    )
    degraded_report = evaluate(dataset, degraded_results, k=2)
    fail_cmp = compare_baseline(baseline, degraded_report.to_current_run())
    assert fail_cmp.passed is False
    assert fail_cmp.exit_code == 1


def test_load_results_file_valid(tmp_path: Path) -> None:
    """load_results_file parses a valid results JSON file."""
    valid = tmp_path / "results.json"
    valid.write_text(
        json.dumps({"results": [{"query_id": "q1", "retrieved_chunk_ids": ["c1", "c2"]}]}),
        encoding="utf-8",
    )
    loaded = load_results_file(valid)
    assert loaded == (RetrievalResult(query_id="q1", retrieved_chunk_ids=("c1", "c2")),)


def test_load_results_file_missing_raises(tmp_path: Path) -> None:
    """Missing results file raises EvaluationInputError with exit_code 2."""
    with pytest.raises(EvaluationInputError, match="not found") as exc_info:
        load_results_file(tmp_path / "missing.json")
    assert exc_info.value.exit_code == 2


def test_load_results_file_invalid_json_raises(tmp_path: Path) -> None:
    """Malformed JSON in results file raises EvaluationInputError."""
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(EvaluationInputError, match="Failed to parse JSON"):
        load_results_file(bad_json)


def test_load_results_file_non_dict_root_raises(tmp_path: Path) -> None:
    """Non-object JSON root in results file raises EvaluationInputError."""
    list_json = tmp_path / "list.json"
    list_json.write_text("[]", encoding="utf-8")
    with pytest.raises(EvaluationInputError, match="expected JSON object"):
        load_results_file(list_json)


def test_load_results_file_extra_field_raises(tmp_path: Path) -> None:
    """Unknown top-level field in results file raises EvaluationInputError."""
    extra_key = tmp_path / "extra.json"
    extra_key.write_text(
        json.dumps(
            {
                "results": [{"query_id": "q1", "retrieved_chunk_ids": ["c1"]}],
                "unexpected": 123,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(EvaluationInputError, match="Invalid results schema"):
        load_results_file(extra_key)


def test_evaluate_preserves_dataset_metadata_and_hash() -> None:
    """EvaluationReport records dataset metadata, content hash, and canonicalization."""
    dataset = _sample_dataset()
    results = (
        RetrievalResult(query_id="q1", retrieved_chunk_ids=("c1",)),
        RetrievalResult(query_id="q2", retrieved_chunk_ids=("c2",)),
    )
    report = evaluate(dataset, results, k=1)
    assert report.dataset_id == dataset.dataset_id
    assert report.dataset_version == dataset.version
    assert report.dataset_content_hash == dataset_content_hash(dataset)
    assert report.canonicalization == CANONICALIZATION_VERSION
    assert report.k == 1
