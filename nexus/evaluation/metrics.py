"""Deterministic retrieval evaluation metrics for NEXUS LAB.

Duplicate handling rule:
- Before slicing top-``k`` (or determining rank), duplicate identifiers in
  ``retrieved_ids`` are collapsed while preserving the order of first
  occurrence. For example, ``["a", "a", "b"]`` at ``k=2`` evaluates as
  ``["a", "b"]``.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence


def _deduplicate_preserving_order(retrieved_ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(retrieved_ids))


def _validate_inputs(
    relevant_ids: Collection[str],
    k: int | None = None,
) -> set[str]:
    if k is not None and k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty")
    return set(relevant_ids)


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Collection[str],
    k: int,
) -> float:
    """Compute recall@k over unique retrieved IDs (first occurrence kept)."""
    relevant_set = _validate_inputs(relevant_ids, k=k)
    top_k = _deduplicate_preserving_order(retrieved_ids)[:k]
    hits = sum(1 for chunk_id in top_k if chunk_id in relevant_set)
    return float(hits / len(relevant_set))


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Collection[str],
    k: int,
) -> float:
    """Compute precision@k with fixed denominator k over unique top-k retrieved IDs."""
    relevant_set = _validate_inputs(relevant_ids, k=k)
    top_k = _deduplicate_preserving_order(retrieved_ids)[:k]
    hits = sum(1 for chunk_id in top_k if chunk_id in relevant_set)
    return float(hits / k)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Collection[str],
) -> float:
    """Compute 1/rank of the first relevant item in the full unique retrieved list."""
    relevant_set = _validate_inputs(relevant_ids)
    unique_retrieved = _deduplicate_preserving_order(retrieved_ids)
    for rank, chunk_id in enumerate(unique_retrieved, start=1):
        if chunk_id in relevant_set:
            return float(1.0 / rank)
    return 0.0


__all__ = [
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
