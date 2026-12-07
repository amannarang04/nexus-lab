"""Tests for SQLite dataset storage and dataset JSON file loading."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from nexus.core.hashing import dataset_content_hash
from nexus.core.schemas import EvalDataset, EvalQuery
from nexus.storage.datasets import (
    DatasetConflictError,
    DatasetFileError,
    DatasetNotFoundError,
    add_dataset,
    get_dataset,
    list_datasets,
    load_dataset_file,
)
from nexus.storage.workspace import (
    WorkspaceError,
    WorkspaceNotInitializedError,
    init_workspace,
    workspace_db_path,
)


def _make_dataset(
    dataset_id: str = "demo",
    version: str = "1.0.0",
    query_text: str = "What is GraphRAG?",
) -> EvalDataset:
    return EvalDataset(
        dataset_id=dataset_id,
        version=version,
        queries=(
            EvalQuery(query_id="q1", query=query_text, relevant_chunk_ids=("c2", "c1")),
            EvalQuery(query_id="q2", query="How are paths scored?", relevant_chunk_ids=("c3",)),
        ),
    )


def test_add_before_init_raises_workspace_not_initialized(tmp_path: Path) -> None:
    """add_dataset raises WorkspaceNotInitializedError when workspace is uninitialized."""
    with pytest.raises(WorkspaceNotInitializedError):
        add_dataset(tmp_path, _make_dataset())


def test_list_before_init_raises_workspace_not_initialized(tmp_path: Path) -> None:
    """list_datasets raises WorkspaceNotInitializedError when workspace is uninitialized."""
    with pytest.raises(WorkspaceNotInitializedError):
        list_datasets(tmp_path)


def test_get_before_init_raises_workspace_not_initialized(tmp_path: Path) -> None:
    """get_dataset raises WorkspaceNotInitializedError when workspace is uninitialized."""
    with pytest.raises(WorkspaceNotInitializedError):
        get_dataset(tmp_path, "demo", "1.0.0")


def test_add_new_dataset_returns_added(tmp_path: Path) -> None:
    """Adding a new (dataset_id, version) stores it and returns status='added'."""
    init_workspace(tmp_path)
    ds = _make_dataset(dataset_id="alpha", version="1.0.0")

    res = add_dataset(tmp_path, ds)
    assert res.status == "added"
    assert res.dataset_id == "alpha"
    assert res.version == "1.0.0"
    assert res.content_hash == dataset_content_hash(ds)


def test_add_same_dataset_again_returns_unchanged(tmp_path: Path) -> None:
    """Re-adding identical (dataset_id, version, hash) returns status='unchanged'."""
    init_workspace(tmp_path)
    ds = _make_dataset(dataset_id="alpha", version="1.0.0")

    first = add_dataset(tmp_path, ds)
    second = add_dataset(tmp_path, ds)
    assert second.status == "unchanged"
    assert second.content_hash == first.content_hash


def test_add_conflicting_content_same_version_raises(tmp_path: Path) -> None:
    """Adding different content under an existing (id, version) raises DatasetConflictError."""
    init_workspace(tmp_path)
    add_dataset(tmp_path, _make_dataset(dataset_id="alpha", version="1.0.0", query_text="Old?"))

    modified = _make_dataset(dataset_id="alpha", version="1.0.0", query_text="New?")
    with pytest.raises(DatasetConflictError, match="bump"):
        add_dataset(tmp_path, modified)


def test_add_same_id_new_version_returns_added(tmp_path: Path) -> None:
    """Adding modified content under a bumped version succeeds with status='added'."""
    init_workspace(tmp_path)
    add_dataset(tmp_path, _make_dataset(dataset_id="alpha", version="1.0.0", query_text="Old?"))

    bumped = _make_dataset(dataset_id="alpha", version="1.1.0", query_text="New?")
    res = add_dataset(tmp_path, bumped)
    assert res.status == "added"
    assert res.version == "1.1.0"


def test_list_datasets_empty_returns_empty_tuple(tmp_path: Path) -> None:
    """list_datasets returns () on a newly initialized workspace."""
    init_workspace(tmp_path)
    assert list_datasets(tmp_path) == ()


def test_list_datasets_sorted_by_id_and_version(tmp_path: Path) -> None:
    """list_datasets returns summaries sorted by (dataset_id, version)."""
    init_workspace(tmp_path)
    add_dataset(tmp_path, _make_dataset(dataset_id="zeta", version="1.0.0"))
    add_dataset(tmp_path, _make_dataset(dataset_id="alpha", version="2.0.0"))
    add_dataset(tmp_path, _make_dataset(dataset_id="alpha", version="1.0.0"))

    summaries = list_datasets(tmp_path)
    assert [(s.dataset_id, s.version) for s in summaries] == [
        ("alpha", "1.0.0"),
        ("alpha", "2.0.0"),
        ("zeta", "1.0.0"),
    ]
    assert all(s.query_count == 2 for s in summaries)
    assert all(s.created_at.tzinfo is not None for s in summaries)


def test_get_dataset_roundtrip_and_hash_equality(tmp_path: Path) -> None:
    """get_dataset returns an equal EvalDataset with matching content hash."""
    init_workspace(tmp_path)
    ds = _make_dataset(dataset_id="roundtrip", version="1.0.0")
    add_dataset(tmp_path, ds)

    loaded = get_dataset(tmp_path, "roundtrip", "1.0.0")
    assert loaded == ds
    assert dataset_content_hash(loaded) == dataset_content_hash(ds)


def test_get_dataset_unknown_id_raises_not_found(tmp_path: Path) -> None:
    """get_dataset raises DatasetNotFoundError for unknown dataset_id/version."""
    init_workspace(tmp_path)
    with pytest.raises(DatasetNotFoundError):
        get_dataset(tmp_path, "unknown", "1.0.0")


def test_get_dataset_tampered_payload_raises_workspace_error(tmp_path: Path) -> None:
    """Editing stored payload directly in SQLite triggers corruption WorkspaceError."""
    init_workspace(tmp_path)
    ds = _make_dataset(dataset_id="tamper", version="1.0.0")
    add_dataset(tmp_path, ds)

    tampered = _make_dataset(dataset_id="tamper", version="1.0.0", query_text="Tampered text!")
    db_path = workspace_db_path(tmp_path)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute(
                "UPDATE datasets SET payload = ? WHERE dataset_id = ? AND version = ?",
                (tampered.model_dump_json(), "tamper", "1.0.0"),
            )

    with pytest.raises(WorkspaceError, match="stored dataset corrupted"):
        get_dataset(tmp_path, "tamper", "1.0.0")


def test_load_dataset_file_valid(tmp_path: Path) -> None:
    """load_dataset_file parses a valid JSON dataset file into EvalDataset."""
    valid_path = tmp_path / "valid.json"
    valid_payload = {
        "dataset_id": "file-ds",
        "version": "1.0.0",
        "queries": [
            {"query_id": "q1", "query": "Hello?", "relevant_chunk_ids": ["c1"]},
        ],
    }
    valid_path.write_text(json.dumps(valid_payload), encoding="utf-8")
    loaded = load_dataset_file(valid_path)
    assert loaded.dataset_id == "file-ds"
    assert loaded.version == "1.0.0"


def test_load_dataset_file_missing_raises(tmp_path: Path) -> None:
    """Missing dataset file raises DatasetFileError."""
    with pytest.raises(DatasetFileError, match="not found"):
        load_dataset_file(tmp_path / "does_not_exist.json")


def test_load_dataset_file_invalid_json_raises(tmp_path: Path) -> None:
    """Malformed JSON in dataset file raises DatasetFileError."""
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken json", encoding="utf-8")
    with pytest.raises(DatasetFileError, match="Failed to parse JSON"):
        load_dataset_file(bad_json)


def test_load_dataset_file_duplicate_query_ids_raises(tmp_path: Path) -> None:
    """Duplicate query_ids in dataset file raise DatasetFileError."""
    dup_ids = tmp_path / "dup.json"
    dup_ids.write_text(
        json.dumps(
            {
                "dataset_id": "dup",
                "version": "1.0.0",
                "queries": [
                    {"query_id": "q1", "query": "One", "relevant_chunk_ids": ["c1"]},
                    {"query_id": "q1", "query": "Two", "relevant_chunk_ids": ["c2"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DatasetFileError, match="Invalid dataset schema"):
        load_dataset_file(dup_ids)


def test_load_dataset_file_unknown_field_raises(tmp_path: Path) -> None:
    """Unknown top-level or nested fields in dataset file raise DatasetFileError."""
    extra_field = tmp_path / "extra.json"
    extra_field.write_text(
        json.dumps(
            {
                "dataset_id": "extra",
                "version": "1.0.0",
                "unexpected": True,
                "queries": [
                    {"query_id": "q1", "query": "One", "relevant_chunk_ids": ["c1"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DatasetFileError, match="unexpected"):
        load_dataset_file(extra_field)
