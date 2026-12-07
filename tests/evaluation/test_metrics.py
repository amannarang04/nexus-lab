"""Tests for deterministic retrieval metrics (recall@k, precision@k, RR)."""

from __future__ import annotations

import pytest

from nexus.evaluation.metrics import precision_at_k, recall_at_k, reciprocal_rank


def test_recall_at_k_full_and_partial_hits() -> None:
    """recall_at_k computes |relevant ∩ top-k unique| / |relevant|."""
    relevant = ("c1", "c2", "c3", "c4")
    retrieved = ["c1", "x1", "c3", "c2"]
    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(0.25)
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=4) == pytest.approx(0.75)


def test_precision_at_k_hand_computed() -> None:
    """precision_at_k divides hits in top-k unique by k."""
    assert precision_at_k(["c1", "c2", "x1"], {"c1", "c2"}, k=3) == pytest.approx(2.0 / 3.0)
    assert precision_at_k(["x1", "c1", "c2"], {"c1", "c2"}, k=2) == pytest.approx(0.5)


def test_precision_at_k_denominator_fixed_with_short_list() -> None:
    """precision_at_k keeps denominator fixed at k even when fewer than k items are retrieved."""
    assert precision_at_k(["c1"], {"c1"}, k=5) == pytest.approx(0.2)
    assert precision_at_k([], {"c1"}, k=4) == 0.0


def test_duplicates_collapsed_before_top_k_recall_and_precision() -> None:
    """Duplicates in retrieved_ids collapse preserving first occurrence before top-k slice."""
    retrieved = ["a", "a", "b"]
    relevant = {"a", "b"}
    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(1.0)
    assert precision_at_k(retrieved, relevant, k=2) == pytest.approx(1.0)


def test_duplicates_collapsed_for_non_relevant_before_relevant() -> None:
    """Duplicate non-relevant items collapse before counting rank and top-k."""
    retrieved = ["x", "x", "x", "rel"]
    assert recall_at_k(retrieved, {"rel"}, k=2) == pytest.approx(1.0)
    assert precision_at_k(retrieved, {"rel"}, k=2) == pytest.approx(0.5)
    assert reciprocal_rank(retrieved, {"rel"}) == pytest.approx(0.5)


def test_reciprocal_rank_beyond_typical_k_and_absent() -> None:
    """reciprocal_rank scans the full retrieved list and returns 0.0 when absent."""
    retrieved = ["x1", "x2", "x3", "x4", "c1", "c2"]
    assert reciprocal_rank(retrieved, {"c1", "c2"}) == pytest.approx(1.0 / 5.0)
    assert reciprocal_rank(["x1", "x2"], {"c1"}) == 0.0
    assert reciprocal_rank([], {"c1"}) == 0.0


def test_recall_at_k_zero_hits_returns_zero() -> None:
    """recall_at_k returns 0.0 when no relevant item appears in top-k."""
    assert recall_at_k(["x1", "x2", "c1"], {"c1"}, k=2) == 0.0


def test_precision_at_k_with_duplicates_in_short_list() -> None:
    """precision_at_k collapses duplicates and still divides by k."""
    assert precision_at_k(["c1", "c1"], {"c1"}, k=4) == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("retrieved", "expected_rr"),
    [
        (["c1", "c2"], 1.0),
        (["x1", "c1"], 0.5),
        (["x1", "x2", "c2"], 1.0 / 3.0),
    ],
)
def test_reciprocal_rank_positions(retrieved: list[str], expected_rr: float) -> None:
    """reciprocal_rank returns 1/rank for the first relevant item."""
    assert reciprocal_rank(retrieved, {"c1", "c2"}) == pytest.approx(expected_rr)


@pytest.mark.parametrize("bad_k", [0, -1, -10])
def test_non_positive_k_raises_value_error(bad_k: int) -> None:
    """k < 1 raises ValueError in recall_at_k and precision_at_k."""
    with pytest.raises(ValueError, match="k must be >= 1"):
        recall_at_k(["c1"], {"c1"}, k=bad_k)
    with pytest.raises(ValueError, match="k must be >= 1"):
        precision_at_k(["c1"], {"c1"}, k=bad_k)


def test_empty_relevant_set_raises_value_error() -> None:
    """Empty relevant_ids raises ValueError across all metrics."""
    with pytest.raises(ValueError, match="relevant_ids must not be empty"):
        recall_at_k(["c1"], (), k=1)
    with pytest.raises(ValueError, match="relevant_ids must not be empty"):
        precision_at_k(["c1"], set(), k=1)
    with pytest.raises(ValueError, match="relevant_ids must not be empty"):
        reciprocal_rank(["c1"], [])


@pytest.mark.parametrize(
    ("retrieved", "relevant", "k"),
    [
        (["a", "a", "a", "b"], {"a"}, 1),
        (["a", "a", "b", "b"], {"a", "b"}, 2),
        (["a", "b", "c"], {"a", "b"}, 1),
        (["a", "b", "c"], {"a", "b", "c", "d"}, 10),
        (["x", "y"], {"a"}, 3),
        ([], {"a", "b"}, 2),
    ],
)
def test_metric_bounds_never_exceed_one_or_drop_below_zero(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> None:
    """All metric outputs remain within [0.0, 1.0] across duplicate and edge inputs."""
    r = recall_at_k(retrieved, relevant, k)
    p = precision_at_k(retrieved, relevant, k)
    rr = reciprocal_rank(retrieved, relevant)

    assert 0.0 <= r <= 1.0
    assert 0.0 <= p <= 1.0
    assert 0.0 <= rr <= 1.0
