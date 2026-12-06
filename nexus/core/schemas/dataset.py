"""Evaluation dataset schemas for NEXUS LAB."""

from __future__ import annotations

from pydantic import Field, field_validator

from nexus.core.schemas.base import FrozenModel


class EvalQuery(FrozenModel):
    """Single evaluation query with expected relevant chunk identifiers."""

    query_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    relevant_chunk_ids: tuple[str, ...] = Field(min_length=1)

    @field_validator("relevant_chunk_ids")
    @classmethod
    def _validate_relevant_chunk_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(chunk_id == "" for chunk_id in value):
            raise ValueError("relevant_chunk_ids must not contain empty strings")
        if len(set(value)) != len(value):
            raise ValueError("relevant_chunk_ids must not contain duplicates")
        return value


class EvalDataset(FrozenModel):
    """Versioned evaluation dataset containing uniquely identified queries."""

    dataset_id: str = Field(min_length=1)
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    queries: tuple[EvalQuery, ...] = Field(min_length=1)

    @field_validator("queries")
    @classmethod
    def _validate_unique_query_ids(cls, value: tuple[EvalQuery, ...]) -> tuple[EvalQuery, ...]:
        seen: set[str] = set()
        duplicates: list[str] = []
        for item in value:
            if item.query_id in seen:
                duplicates.append(item.query_id)
            seen.add(item.query_id)
        if duplicates:
            raise ValueError(f"queries must have unique query_id values; duplicates: {duplicates}")
        return value


__all__ = ["EvalDataset", "EvalQuery"]
