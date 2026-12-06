"""Tests for the immutable trace contract schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any

import pytest
from pydantic import ValidationError

from nexus.core.schemas import (
    AdapterCapabilities,
    EvidenceState,
    GraphPath,
    RetrievalTrace,
    RetrievedChunk,
    TokenUsage,
    TraceError,
    TraceStatus,
)


def make_trace(**overrides: Any) -> RetrievalTrace:
    """Build a valid RetrievalTrace with optional field overrides."""
    defaults: dict[str, Any] = {
        "trace_id": "trace-001",
        "query": "What connects Alice and Bob?",
        "framework": "graphrag-v1",
        "latency_ms": 42.5,
        "status": TraceStatus.SUCCESS,
        "created_at": datetime(2026, 1, 15, 12, 0, 0, tzinfo=UTC),
    }
    defaults.update(overrides)
    return RetrievalTrace(**defaults)


def test_valid_trace_creation() -> None:
    """Valid trace creation populates defaults and validates successfully."""
    trace = make_trace()
    assert trace.trace_id == "trace-001"
    assert trace.contract_version == "1.0.0"
    assert trace.status is TraceStatus.SUCCESS
    assert trace.retrieved_chunks == ()
    assert trace.graph_paths is None
    assert trace.capabilities == AdapterCapabilities()
    assert trace.created_at.tzinfo is not None
    assert EvidenceState.UNKNOWN.value == "unknown"


def test_trace_is_frozen() -> None:
    """Assigning to a field on a frozen trace raises ValidationError."""
    trace = make_trace()
    with pytest.raises(ValidationError):
        trace.query = "mutated query"  # type: ignore[misc]


def test_negative_latency_rejected() -> None:
    """Negative latency_ms is rejected."""
    with pytest.raises(ValidationError):
        make_trace(latency_ms=-0.1)


@pytest.mark.parametrize("bad_latency", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_latency_rejected(bad_latency: float) -> None:
    """NaN and infinite latency_ms values are rejected."""
    with pytest.raises(ValidationError):
        make_trace(latency_ms=bad_latency)


def test_naive_datetime_rejected() -> None:
    """Timezone-naive created_at datetime is rejected."""
    with pytest.raises(ValidationError):
        make_trace(created_at=datetime(2026, 1, 15, 12, 0, 0))


def test_invalid_status_rejected() -> None:
    """Unknown status string is rejected."""
    with pytest.raises(ValidationError):
        make_trace(status="unknown_status")


def test_extra_field_rejected() -> None:
    """Extra fields are forbidden on trace models."""
    with pytest.raises(ValidationError):
        make_trace(latency_msec=10.0)


@pytest.mark.parametrize("field_name", ["trace_id", "query", "framework"])
def test_empty_required_strings_rejected(field_name: str) -> None:
    """Empty trace_id, query, and framework strings are rejected."""
    with pytest.raises(ValidationError):
        make_trace(**{field_name: ""})


@pytest.mark.parametrize("bad_version", ["1.0", "v1.0.0", "1.0.0.1", "1.a.0"])
def test_invalid_contract_version_rejected(bad_version: str) -> None:
    """Non-semver contract_version strings are rejected."""
    with pytest.raises(ValidationError):
        make_trace(contract_version=bad_version)


def test_graph_paths_none_vs_empty_preserved_in_json_roundtrip() -> None:
    """graph_paths None vs () semantics survive JSON serialization round-trip."""
    trace_none = make_trace(graph_paths=None)
    trace_empty = make_trace(
        graph_paths=(),
        capabilities=AdapterCapabilities(supports_graph_paths=True),
    )

    reloaded_none = RetrievalTrace.model_validate_json(trace_none.model_dump_json())
    reloaded_empty = RetrievalTrace.model_validate_json(trace_empty.model_dump_json())

    assert reloaded_none.graph_paths is None
    assert reloaded_empty.graph_paths == ()


def test_graph_paths_without_capability_rejected() -> None:
    """Setting graph_paths when supports_graph_paths is False is rejected."""
    path = GraphPath(nodes=("A", "B"), relationships=("KNOWS",))
    with pytest.raises(ValidationError):
        make_trace(
            graph_paths=(path,),
            capabilities=AdapterCapabilities(supports_graph_paths=False),
        )


def test_token_usage_without_capability_rejected() -> None:
    """Setting token_usage when supports_token_usage is False is rejected."""
    with pytest.raises(ValidationError):
        make_trace(
            token_usage=TokenUsage(input_tokens=10, output_tokens=5),
            capabilities=AdapterCapabilities(supports_token_usage=False),
        )


def test_failed_status_without_error_rejected() -> None:
    """FAILED status requires an error object."""
    with pytest.raises(ValidationError):
        make_trace(status=TraceStatus.FAILED, error=None)


def test_success_status_with_error_rejected() -> None:
    """SUCCESS status forbids an error object."""
    with pytest.raises(ValidationError):
        make_trace(
            status=TraceStatus.SUCCESS,
            error=TraceError(error_type="Timeout", message="Timed out"),
        )


def test_full_json_roundtrip_equality() -> None:
    """Full JSON round-trip preserves equality including chunks, metadata, paths, and tokens."""
    chunk = RetrievedChunk(
        chunk_id="chunk-1",
        text="Alice works with Bob.",
        score=0.92,
        source_id="doc-1",
        metadata={
            "page": 3,
            "confidence": 0.85,
            "verified": True,
            "section": "intro",
            "note": None,
        },
    )
    path = GraphPath(
        nodes=("Alice", "Acme", "Bob"),
        relationships=("WORKS_AT", "EMPLOYS"),
        source_chunk_ids=("chunk-1",),
    )
    trace = make_trace(
        retrieved_chunks=(chunk,),
        graph_paths=(path,),
        token_usage=TokenUsage(input_tokens=120, output_tokens=45),
        status=TraceStatus.PARTIAL,
        error=TraceError(error_type="PartialWarning", message="Secondary store unavailable"),
        capabilities=AdapterCapabilities(
            supports_graph_paths=True,
            supports_token_usage=True,
            supports_provenance=True,
        ),
    )

    json_payload = trace.model_dump_json()
    reloaded = RetrievalTrace.model_validate_json(json_payload)

    assert reloaded == trace
    assert isinstance(reloaded.retrieved_chunks[0].metadata, MappingProxyType)


@pytest.mark.parametrize(
    "bad_metadata",
    [
        {"nested": {"a": 1}},
        {"items": [1, 2, 3]},
    ],
)
def test_metadata_nested_values_rejected_and_mapping_read_only(
    bad_metadata: dict[str, Any],
) -> None:
    """Nested dicts/lists in metadata are rejected and valid metadata is read-only."""
    with pytest.raises(ValidationError):
        RetrievedChunk(chunk_id="c1", text="hello", metadata=bad_metadata)

    chunk = RetrievedChunk(chunk_id="c1", text="hello", metadata={"k": "v"})
    assert isinstance(chunk.metadata, MappingProxyType)
    with pytest.raises(TypeError):
        chunk.metadata["k"] = "mutated"  # type: ignore[index]


def test_graph_path_relationship_node_mismatch_rejected() -> None:
    """GraphPath rejects mismatched nodes and relationships lengths."""
    with pytest.raises(ValidationError):
        GraphPath(nodes=("A", "B"), relationships=())

    with pytest.raises(ValidationError):
        GraphPath(nodes=("A", "B"), relationships=("R1", "R2"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_tokens": -1},
        {"output_tokens": -5},
    ],
)
def test_negative_token_counts_rejected(kwargs: dict[str, int]) -> None:
    """Negative input_tokens or output_tokens are rejected."""
    with pytest.raises(ValidationError):
        TokenUsage(**kwargs)


def test_non_finite_chunk_score_rejected() -> None:
    """Non-finite chunk scores are rejected."""
    with pytest.raises(ValidationError):
        RetrievedChunk(chunk_id="c1", text="hello", score=float("nan"))
    with pytest.raises(ValidationError):
        RetrievedChunk(chunk_id="c1", text="hello", score=float("inf"))
