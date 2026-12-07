"""Tests for SQLite workspace initialization, schema versioning, and guards."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from nexus.core.schemas import EvalDataset, EvalQuery
from nexus.storage.datasets import add_dataset, list_datasets
from nexus.storage.workspace import (
    CURRENT_SCHEMA_VERSION,
    DB_FILENAME,
    WORKSPACE_DIR,
    WorkspaceError,
    init_workspace,
    open_workspace_db,
    workspace_db_path,
)


def _sample_dataset() -> EvalDataset:
    return EvalDataset(
        dataset_id="ws-test",
        version="1.0.0",
        queries=(EvalQuery(query_id="q1", query="Sample query?", relevant_chunk_ids=("c1",)),),
    )


def test_init_creates_nexus_dir_and_sqlite_db(tmp_path: Path) -> None:
    """init_workspace creates .nexus/nexus.db under the target root."""
    ws_path = init_workspace(tmp_path)
    expected_ws = tmp_path / WORKSPACE_DIR
    expected_db = expected_ws / DB_FILENAME

    assert ws_path == expected_ws
    assert expected_ws.is_dir()
    assert expected_db.is_file()


def test_init_sets_user_version_1(tmp_path: Path) -> None:
    """PRAGMA user_version equals 1 after initialization."""
    init_workspace(tmp_path)
    db_path = workspace_db_path(tmp_path)
    with closing(sqlite3.connect(db_path)) as conn:
        version_row = conn.execute("PRAGMA user_version").fetchone()
        assert version_row is not None
        assert int(version_row[0]) == CURRENT_SCHEMA_VERSION


def test_init_twice_is_idempotent_and_preserves_data(tmp_path: Path) -> None:
    """Calling init_workspace repeatedly does not error or wipe stored datasets."""
    init_workspace(tmp_path)
    add_dataset(tmp_path, _sample_dataset())

    init_workspace(tmp_path)
    summaries = list_datasets(tmp_path)
    assert len(summaries) == 1
    assert summaries[0].dataset_id == "ws-test"
    assert summaries[0].version == "1.0.0"


def test_newer_user_version_raises_workspace_error_on_init(tmp_path: Path) -> None:
    """init_workspace rejects a DB with higher user_version without modifying it."""
    init_workspace(tmp_path)
    db_path = workspace_db_path(tmp_path)

    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("PRAGMA user_version = 99")

    with pytest.raises(WorkspaceError, match="Unsupported workspace database schema version 99"):
        init_workspace(tmp_path)

    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute("PRAGMA user_version").fetchone()
        assert row is not None
        assert int(row[0]) == 99


def test_newer_user_version_raises_workspace_error_on_open(tmp_path: Path) -> None:
    """Opening a DB with higher user_version raises WorkspaceError."""
    init_workspace(tmp_path)
    db_path = workspace_db_path(tmp_path)

    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("PRAGMA user_version = 99")

    with pytest.raises(WorkspaceError, match="Unsupported workspace database schema version 99"):
        list_datasets(tmp_path)


def test_open_workspace_db_enables_foreign_keys(tmp_path: Path) -> None:
    """Connections opened via open_workspace_db have PRAGMA foreign_keys = ON."""
    init_workspace(tmp_path)
    with open_workspace_db(tmp_path) as conn:
        fk_row = conn.execute("PRAGMA foreign_keys").fetchone()
        assert fk_row is not None
        assert int(fk_row[0]) == 1
