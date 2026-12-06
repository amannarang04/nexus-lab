"""Immutable, versioned trace contract schemas for NEXUS LAB."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)


class FrozenModel(BaseModel):
    """Immutable base model forbidding extra fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class TraceStatus(StrEnum):
    """Execution status of a retrieval trace."""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


class EvidenceState(StrEnum):
    """Three-valued verification state for claims and provenance."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNKNOWN = "unknown"


Scalar = str | int | float | bool | None


class RetrievedChunk(FrozenModel):
    """Single retrieved text chunk with optional score, source, and flat metadata."""

    chunk_id: str = Field(min_length=1)
    text: str
    score: float | None = None
    source_id: str | None = None
    metadata: Mapping[str, Scalar] = Field(default_factory=lambda: MappingProxyType({}))

    @field_validator("score")
    @classmethod
    def _validate_score_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("score must be a finite number")
        return value

    @field_validator("metadata", mode="before")
    @classmethod
    def _validate_metadata_scalars(cls, value: object) -> Mapping[str, Scalar]:
        if not isinstance(value, Mapping):
            raise ValueError("metadata must be a mapping")
        validated: dict[str, Scalar] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"metadata keys must be str, got {type(key).__name__}")
            if item is not None and not isinstance(item, (str, int, float, bool)):
                raise ValueError(
                    f"metadata value for key {key!r} must be a scalar "
                    f"(str, int, float, bool, or None), got {type(item).__name__}"
                )
            validated[key] = item
        return validated

    @field_validator("metadata", mode="after")
    @classmethod
    def _freeze_metadata(cls, value: Mapping[str, Scalar]) -> Mapping[str, Scalar]:
        return MappingProxyType(dict(value))

    @field_serializer("metadata")
    def _serialize_metadata(self, value: Mapping[str, Scalar]) -> dict[str, Scalar]:
        return dict(value)


class GraphPath(FrozenModel):
    """Ordered graph traversal path connecting entities via relationships."""

    nodes: tuple[str, ...] = Field(min_length=1)
    relationships: tuple[str, ...]
    source_chunk_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_path_lengths(self) -> Self:
        if len(self.relationships) != len(self.nodes) - 1:
            raise ValueError(
                f"relationships length ({len(self.relationships)}) must equal "
                f"len(nodes) - 1 ({len(self.nodes) - 1})"
            )
        return self


class TokenUsage(FrozenModel):
    """Token consumption reported by an adapter."""

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class AdapterCapabilities(FrozenModel):
    """Declared capabilities of the adapter producing a trace."""

    supports_graph_paths: bool = False
    supports_token_usage: bool = False
    supports_provenance: bool = False
    supports_streaming: bool = False


class TraceError(FrozenModel):
    """Structured error recorded on a failed or partial trace."""

    error_type: str = Field(min_length=1)
    message: str


class RetrievalTrace(FrozenModel):
    """Immutable, capability-aware retrieval trace contract.

    The ``graph_paths`` field distinguishes missing capability from empty results:
    - ``graph_paths=None`` means the adapter did not provide graph paths.
    - ``graph_paths=()`` means the adapter supports and provided graph paths,
      and found none for this query.
    """

    trace_id: str = Field(min_length=1)
    contract_version: str = Field(default="1.0.0", pattern=r"^\d+\.\d+\.\d+$")
    query: str = Field(min_length=1)
    framework: str = Field(min_length=1)
    retrieved_chunks: tuple[RetrievedChunk, ...] = ()
    graph_paths: tuple[GraphPath, ...] | None = None
    latency_ms: float
    status: TraceStatus
    token_usage: TokenUsage | None = None
    error: TraceError | None = None
    capabilities: AdapterCapabilities = Field(default_factory=AdapterCapabilities)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("latency_ms")
    @classmethod
    def _validate_latency_ms(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0:
            raise ValueError("latency_ms must be a finite number >= 0")
        return value

    @field_validator("created_at")
    @classmethod
    def _validate_created_at_tz(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value

    @model_validator(mode="after")
    def _validate_trace_consistency(self) -> Self:
        if self.graph_paths is not None and not self.capabilities.supports_graph_paths:
            raise ValueError(
                "graph_paths cannot be set when capabilities.supports_graph_paths is False"
            )
        if self.token_usage is not None and not self.capabilities.supports_token_usage:
            raise ValueError(
                "token_usage cannot be set when capabilities.supports_token_usage is False"
            )
        if self.status is TraceStatus.FAILED and self.error is None:
            raise ValueError("error is required when status is 'failed'")
        if self.status is TraceStatus.SUCCESS and self.error is not None:
            raise ValueError("error is forbidden when status is 'success'")
        return self


__all__ = [
    "AdapterCapabilities",
    "EvidenceState",
    "FrozenModel",
    "GraphPath",
    "RetrievalTrace",
    "RetrievedChunk",
    "Scalar",
    "TokenUsage",
    "TraceError",
    "TraceStatus",
]
