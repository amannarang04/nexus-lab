"""SQLite workspace management and schema migrations for NEXUS LAB."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

WORKSPACE_DIR = ".nexus"
DB_FILENAME = "nexus.db"
CURRENT_SCHEMA_VERSION = 1


class WorkspaceError(Exception):
    """Base error for NEXUS workspace and storage failures."""


class WorkspaceNotInitializedError(WorkspaceError):
    """Raised when an operation requires an initialized NEXUS workspace."""


def workspace_dir(root: Path) -> Path:
    """Return the `.nexus` directory path under `root`."""
    return root / WORKSPACE_DIR


def workspace_db_path(root: Path) -> Path:
    """Return the SQLite database path under `root`."""
    return workspace_dir(root) / DB_FILENAME


def _read_user_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("PRAGMA user_version").fetchone()
    if row is None:
        return 0
    return int(row[0])


def _migrate_0_to_1(conn: sqlite3.Connection) -> None:
    """Apply schema migration from version 0 to version 1."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS datasets (
            dataset_id TEXT NOT NULL,
            version TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            canonicalization TEXT NOT NULL,
            query_count INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            payload TEXT NOT NULL,
            PRIMARY KEY (dataset_id, version)
        )
        """
    )
    conn.execute("PRAGMA user_version = 1")


def _apply_migrations(conn: sqlite3.Connection, current_version: int) -> None:
    """Migrate workspace schema forward to `CURRENT_SCHEMA_VERSION`."""
    version = current_version
    if version > CURRENT_SCHEMA_VERSION:
        raise WorkspaceError(
            f"Unsupported workspace database schema version {version}; "
            f"maximum supported version is {CURRENT_SCHEMA_VERSION}."
        )
    if version == 0:
        with conn:
            _migrate_0_to_1(conn)
        version = 1


def init_workspace(root: Path) -> Path:
    """Initialize `.nexus/nexus.db` under `root` idempotently and return `.nexus` path."""
    ws_dir = workspace_dir(root)
    db_path = workspace_db_path(root)
    ws_dir.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        user_version = _read_user_version(conn)
        if user_version > CURRENT_SCHEMA_VERSION:
            raise WorkspaceError(
                f"Unsupported workspace database schema version {user_version}; "
                f"maximum supported version is {CURRENT_SCHEMA_VERSION}."
            )
        if user_version < CURRENT_SCHEMA_VERSION:
            _apply_migrations(conn, user_version)

    return ws_dir


@contextmanager
def open_workspace_db(root: Path) -> Iterator[sqlite3.Connection]:
    """Open an initialized workspace SQLite connection with schema and FK checks."""
    db_path = workspace_db_path(root)
    if not db_path.is_file():
        raise WorkspaceNotInitializedError(
            f"Workspace is not initialized at {root} (missing {db_path}). Run 'nexus init' first."
        )

    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        user_version = _read_user_version(conn)
        if user_version > CURRENT_SCHEMA_VERSION:
            raise WorkspaceError(
                f"Unsupported workspace database schema version {user_version}; "
                f"maximum supported version is {CURRENT_SCHEMA_VERSION}."
            )
        if user_version == 0:
            raise WorkspaceNotInitializedError(
                f"Workspace database at {db_path} has uninitialized schema version 0. "
                "Run 'nexus init' first."
            )
        yield conn


__all__ = [
    "CURRENT_SCHEMA_VERSION",
    "DB_FILENAME",
    "WORKSPACE_DIR",
    "WorkspaceError",
    "WorkspaceNotInitializedError",
    "init_workspace",
    "open_workspace_db",
    "workspace_db_path",
    "workspace_dir",
]
