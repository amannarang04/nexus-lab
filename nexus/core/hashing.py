"""Deterministic canonicalization and content hashing for evaluation datasets.

Canonicalization v1 rules:
- Hash covers ONLY dataset content: each query's ``query_id``, ``query`` text,
  and ``relevant_chunk_ids``. ``dataset_id`` and ``version`` are excluded so
  renaming or re-tagging metadata does not alter the content hash.
- All strings (``query_id``, ``query``, and each entry in ``relevant_chunk_ids``)
  are Unicode NFC-normalized before sorting and serialization.
- ``queries`` are sorted lexicographically by normalized ``query_id``, and each
  query's ``relevant_chunk_ids`` are sorted lexicographically.
- Serialized as compact JSON with ``sort_keys=True``, ``separators=(",", ":")``,
  ``ensure_ascii=False``, and encoded as UTF-8 bytes.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata

from nexus.core.schemas.dataset import EvalDataset

CANONICALIZATION_VERSION = "v1"


def _nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value)


def canonical_dataset_bytes(dataset: EvalDataset) -> bytes:
    """Return canonical UTF-8 JSON bytes representing only dataset content."""
    normalized_queries = [
        {
            "query_id": _nfc(query.query_id),
            "query": _nfc(query.query),
            "relevant_chunk_ids": sorted(_nfc(chunk_id) for chunk_id in query.relevant_chunk_ids),
        }
        for query in dataset.queries
    ]
    normalized_queries.sort(key=lambda item: str(item["query_id"]))
    payload = {"queries": normalized_queries}
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return serialized.encode("utf-8")


def dataset_content_hash(dataset: EvalDataset) -> str:
    """Compute the SHA-256 content hash of a canonicalized dataset."""
    digest = hashlib.sha256(canonical_dataset_bytes(dataset)).hexdigest()
    return f"sha256:{digest}"


__all__ = [
    "CANONICALIZATION_VERSION",
    "canonical_dataset_bytes",
    "dataset_content_hash",
]
