"""Pure retrieval evaluator and results file loader for NEXUS LAB."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar

from pydantic import Field, ValidationError, field_serializer, field_validator

from nexus.core.baseline import CurrentRun
from nexus.core.hashing import CANONICALIZATION_VERSION, dataset_content_hash
from nexus.core.schemas.base import FrozenModel
from nexus.core.schemas.dataset import EvalDataset
from nexus.evaluation.metrics import precision_at_k, recall_at_k, reciprocal_rank


class EvaluationInputError(ValueError):
    """Raised when evaluation inputs or results files are missing or invalid."""

    exit_code: ClassVar[int] = 2


class RetrievalResult(FrozenModel):
    """Retrieved chunk IDs produced for a single dataset query."""

    query_id: str = Field(min_length=1)
    retrieved_chunk_ids: tuple[str, ...]


class QueryScore(FrozenModel):
    """Per-query deterministic evaluation scores."""

    query_id: str = Field(min_length=1)
    recall: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    reciprocal_rank: float = Field(ge=0.0, le=1.0)


class EvaluationReport(FrozenModel):
    """Aggregate deterministic evaluation report for a dataset and result set."""

    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    dataset_content_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    canonicalization: str = Field(min_length=1)
    k: int = Field(ge=1)
    query_scores: tuple[QueryScore, ...]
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

    def to_current_run(self) -> CurrentRun:
        """Convert this report into a CurrentRun suitable for compare_baseline."""
        return CurrentRun(
            dataset_content_hash=self.dataset_content_hash,
            canonicalization=self.canonicalization,
            k=self.k,
            metrics=dict(self.metrics),
        )


class _ResultsFilePayload(FrozenModel):
    results: tuple[RetrievalResult, ...]


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(segment) for segment in err["loc"]) or "<root>"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def load_results_file(path: Path | str) -> tuple[RetrievalResult, ...]:
    """Load and validate retrieval results from a JSON file."""
    target = Path(path)
    if not target.is_file():
        raise EvaluationInputError(f"Results file not found: {target}")

    try:
        raw_text = target.read_text(encoding="utf-8")
        raw_data: object = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvaluationInputError(f"Failed to parse JSON results file {target}: {exc}") from exc

    if not isinstance(raw_data, dict):
        raise EvaluationInputError(
            f"Invalid results file {target}: expected JSON object, got {type(raw_data).__name__}."
        )

    try:
        payload = _ResultsFilePayload.model_validate(raw_data)
    except ValidationError as exc:
        summary = _format_validation_error(exc)
        raise EvaluationInputError(f"Invalid results schema in {target}: {summary}") from exc

    return payload.results


def evaluate(
    dataset: EvalDataset,
    results: Sequence[RetrievalResult],
    k: int,
) -> EvaluationReport:
    """Evaluate retrieval results against an EvalDataset deterministically."""
    if k < 1:
        raise EvaluationInputError(f"k must be >= 1, got {k}")

    expected_queries = {query.query_id: query for query in dataset.queries}
    results_by_id: dict[str, RetrievalResult] = {}
    duplicates: list[str] = []

    for item in results:
        if item.query_id in results_by_id:
            duplicates.append(item.query_id)
        else:
            results_by_id[item.query_id] = item

    if duplicates:
        raise EvaluationInputError(
            f"Duplicate results provided for query_id(s): {sorted(set(duplicates))}"
        )

    unknown_ids = sorted(set(results_by_id) - set(expected_queries))
    if unknown_ids:
        raise EvaluationInputError(
            f"Results contain unknown query_id(s) not in dataset "
            f"{dataset.dataset_id}@{dataset.version}: {unknown_ids}"
        )

    missing_ids = sorted(set(expected_queries) - set(results_by_id))
    if missing_ids:
        raise EvaluationInputError(
            f"Missing results for dataset {dataset.dataset_id}@{dataset.version} "
            f"query_id(s): {missing_ids}"
        )

    query_scores: list[QueryScore] = []
    for query_id in sorted(expected_queries):
        query = expected_queries[query_id]
        result = results_by_id[query_id]
        query_scores.append(
            QueryScore(
                query_id=query_id,
                recall=recall_at_k(result.retrieved_chunk_ids, query.relevant_chunk_ids, k),
                precision=precision_at_k(result.retrieved_chunk_ids, query.relevant_chunk_ids, k),
                reciprocal_rank=reciprocal_rank(
                    result.retrieved_chunk_ids, query.relevant_chunk_ids
                ),
            )
        )

    count = len(query_scores)
    mean_recall = sum(item.recall for item in query_scores) / count
    mean_precision = sum(item.precision for item in query_scores) / count
    mrr = sum(item.reciprocal_rank for item in query_scores) / count

    metrics = {
        f"recall@{k}": mean_recall,
        f"precision@{k}": mean_precision,
        "mrr": mrr,
    }

    return EvaluationReport(
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        dataset_content_hash=dataset_content_hash(dataset),
        canonicalization=CANONICALIZATION_VERSION,
        k=k,
        query_scores=tuple(query_scores),
        metrics=metrics,
    )


__all__ = [
    "EvaluationInputError",
    "EvaluationReport",
    "QueryScore",
    "RetrievalResult",
    "evaluate",
    "load_results_file",
]
