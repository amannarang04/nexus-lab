"""Deterministic retrieval evaluation metrics and evaluator for NEXUS LAB."""

from nexus.evaluation.evaluator import (
    EvaluationInputError,
    EvaluationReport,
    QueryScore,
    RetrievalResult,
    evaluate,
    load_results_file,
)
from nexus.evaluation.metrics import precision_at_k, recall_at_k, reciprocal_rank

__all__ = [
    "EvaluationInputError",
    "EvaluationReport",
    "QueryScore",
    "RetrievalResult",
    "evaluate",
    "load_results_file",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
