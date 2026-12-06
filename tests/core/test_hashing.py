"""Tests for dataset schemas and deterministic canonical hashing."""

from __future__ import annotations

import re
import unicodedata

import pytest
from pydantic import ValidationError

from nexus.core.hashing import (
    CANONICALIZATION_VERSION,
    canonical_dataset_bytes,
    dataset_content_hash,
)
from nexus.core.schemas import EvalDataset, EvalQuery


def _make_dataset(
    dataset_id: str = "ds-1",
    version: str = "1.0.0",
    queries: tuple[EvalQuery, ...] | None = None,
) -> EvalDataset:
    if queries is None:
        queries = (
            EvalQuery(query_id="q1", query="Who founded Acme?", relevant_chunk_ids=("c1", "c2")),
            EvalQuery(query_id="q2", query="Where is Acme HQ?", relevant_chunk_ids=("c3",)),
        )
    return EvalDataset(dataset_id=dataset_id, version=version, queries=queries)


def test_hash_format_matches_sha256_hex() -> None:
    """dataset_content_hash returns sha256:<64 lowercase hex chars>."""
    digest = dataset_content_hash(_make_dataset())
    assert re.match(r"^sha256:[0-9a-f]{64}$", digest) is not None


def test_reordered_queries_and_chunk_ids_produce_same_hash() -> None:
    """Changing query order or relevant_chunk_ids order produces identical hash."""
    ds_a = _make_dataset(
        queries=(
            EvalQuery(query_id="q1", query="Alpha", relevant_chunk_ids=("c2", "c1")),
            EvalQuery(query_id="q2", query="Beta", relevant_chunk_ids=("c4", "c3")),
        )
    )
    ds_b = _make_dataset(
        queries=(
            EvalQuery(query_id="q2", query="Beta", relevant_chunk_ids=("c3", "c4")),
            EvalQuery(query_id="q1", query="Alpha", relevant_chunk_ids=("c1", "c2")),
        )
    )
    assert canonical_dataset_bytes(ds_a) == canonical_dataset_bytes(ds_b)
    assert dataset_content_hash(ds_a) == dataset_content_hash(ds_b)


def test_changing_dataset_id_or_version_keeps_same_hash() -> None:
    """dataset_id and version are excluded from content hashing."""
    ds_a = _make_dataset(dataset_id="alpha", version="1.0.0")
    ds_b = _make_dataset(dataset_id="beta-renamed", version="2.3.4")
    assert dataset_content_hash(ds_a) == dataset_content_hash(ds_b)


def test_changing_query_text_id_or_ground_truth_changes_hash() -> None:
    """Any change to query text, query_id, or relevant_chunk_ids alters the hash."""
    base = _make_dataset()
    base_hash = dataset_content_hash(base)

    diff_text = _make_dataset(
        queries=(
            EvalQuery(
                query_id="q1",
                query="Who founded Acme Corp?",
                relevant_chunk_ids=("c1", "c2"),
            ),
            EvalQuery(query_id="q2", query="Where is Acme HQ?", relevant_chunk_ids=("c3",)),
        )
    )
    diff_id = _make_dataset(
        queries=(
            EvalQuery(query_id="q10", query="Who founded Acme?", relevant_chunk_ids=("c1", "c2")),
            EvalQuery(query_id="q2", query="Where is Acme HQ?", relevant_chunk_ids=("c3",)),
        )
    )
    diff_chunks = _make_dataset(
        queries=(
            EvalQuery(query_id="q1", query="Who founded Acme?", relevant_chunk_ids=("c1", "c9")),
            EvalQuery(query_id="q2", query="Where is Acme HQ?", relevant_chunk_ids=("c3",)),
        )
    )

    assert dataset_content_hash(diff_text) != base_hash
    assert dataset_content_hash(diff_id) != base_hash
    assert dataset_content_hash(diff_chunks) != base_hash


def test_nfc_and_nfd_unicode_forms_produce_same_hash() -> None:
    """NFC and NFD Unicode representations of identical text hash identically."""
    nfc_text = unicodedata.normalize("NFC", "Café résumé naïve")
    nfd_text = unicodedata.normalize("NFD", "Café résumé naïve")
    assert nfc_text != nfd_text

    ds_nfc = _make_dataset(
        queries=(EvalQuery(query_id="q-café", query=nfc_text, relevant_chunk_ids=("c1",)),)
    )
    ds_nfd = _make_dataset(
        queries=(
            EvalQuery(
                query_id=unicodedata.normalize("NFD", "q-café"),
                query=nfd_text,
                relevant_chunk_ids=("c1",),
            ),
        )
    )
    assert dataset_content_hash(ds_nfc) == dataset_content_hash(ds_nfd)


def test_golden_dataset_hash() -> None:
    """Pin canonical hash for a fixed dataset; if this changes, bump CANONICALIZATION_VERSION."""
    assert CANONICALIZATION_VERSION == "v1"
    ds = EvalDataset(
        dataset_id="golden-ds",
        version="1.0.0",
        queries=(
            EvalQuery(query_id="q1", query="Who founded Acme?", relevant_chunk_ids=("c2", "c1")),
            EvalQuery(query_id="q2", query="Where is Acme HQ?", relevant_chunk_ids=("c3",)),
        ),
    )
    # If this changes, bump CANONICALIZATION_VERSION.
    expected = "sha256:c8cdd6497bb9ffaae7487803d68e4aa9036d05f2e61cd1e8a833819f86f0f047"
    assert dataset_content_hash(ds) == expected


def test_dataset_duplicate_query_ids_rejected() -> None:
    """Duplicate query_ids within an EvalDataset are rejected."""
    with pytest.raises(ValidationError):
        EvalDataset(
            dataset_id="ds",
            version="1.0.0",
            queries=(
                EvalQuery(query_id="q1", query="First", relevant_chunk_ids=("c1",)),
                EvalQuery(query_id="q1", query="Second", relevant_chunk_ids=("c2",)),
            ),
        )


def test_dataset_empty_queries_rejected() -> None:
    """An EvalDataset with zero queries is rejected."""
    with pytest.raises(ValidationError):
        EvalDataset(dataset_id="ds", version="1.0.0", queries=())


def test_eval_query_empty_or_duplicate_relevant_chunk_ids_rejected() -> None:
    """relevant_chunk_ids rejects empty tuples, empty strings, and duplicates."""
    with pytest.raises(ValidationError):
        EvalQuery(query_id="q1", query="Q", relevant_chunk_ids=())
    with pytest.raises(ValidationError):
        EvalQuery(query_id="q1", query="Q", relevant_chunk_ids=("c1", ""))
    with pytest.raises(ValidationError):
        EvalQuery(query_id="q1", query="Q", relevant_chunk_ids=("c1", "c1"))


@pytest.mark.parametrize("bad_version", ["1.0", "v1.0.0", "1.0.0.1"])
def test_dataset_bad_semver_rejected(bad_version: str) -> None:
    """Invalid semver version strings on EvalDataset are rejected."""
    with pytest.raises(ValidationError):
        _make_dataset(version=bad_version)
