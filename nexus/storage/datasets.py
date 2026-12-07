"""Dataset file loading and SQLite dataset repository operations."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from nexus.core.hashing import CANONICALIZATION_VERSION, dataset_content_hash
from nexus.core.schemas.base import FrozenModel
from nexus.core.schemas.dataset import EvalDataset
from nexus.storage.workspace import WorkspaceError, open_workspace_db


class DatasetConflictError(WorkspaceError):
    """Raised when adding a dataset version with a different content hash."""


class DatasetNotFoundError(WorkspaceError):
    """Raised when a requested dataset version is not found in the workspace."""


class DatasetFileError(WorkspaceError):
    """Raised when a dataset JSON file cannot be read, parsed, or validated."""


class AddResult(FrozenModel):
    """Outcome of adding an evaluation dataset to the workspace."""

    status: Literal["added", "unchanged"]
    dataset_id: str
    version: str
    content_hash: str


class DatasetSummary(FrozenModel):
    """Summary metadata for a stored evaluation dataset version."""

    dataset_id: str
    version: str
    content_hash: str
    query_count: int
    created_at: datetime


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(segment) for segment in err["loc"]) or "<root>"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def load_dataset_file(path: Path | str) -> EvalDataset:
    """Load and validate an EvalDataset from a JSON file."""
    target = Path(path)
    if not target.is_file():
        raise DatasetFileError(f"Dataset file not found: {target}")

    try:
        raw_text = target.read_text(encoding="utf-8")
        raw_data: object = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetFileError(f"Failed to parse JSON dataset file {target}: {exc}") from exc

    if not isinstance(raw_data, dict):
        raise DatasetFileError(
            f"Invalid dataset file {target}: expected JSON object, got {type(raw_data).__name__}."
        )

    try:
        return EvalDataset.model_validate(raw_data)
    except ValidationError as exc:
        summary = _format_validation_error(exc)
        raise DatasetFileError(f"Invalid dataset schema in {target}: {summary}") from exc


def _canonical_dataset_payload(dataset: EvalDataset) -> str:
    payload_obj = json.loads(dataset.model_dump_json())
    return json.dumps(payload_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def add_dataset(root: Path, dataset: EvalDataset) -> AddResult:
    """Insert a new dataset version or verify immutability if already stored."""
    content_hash = dataset_content_hash(dataset)

    with open_workspace_db(root) as conn:
        existing = conn.execute(
            """
            SELECT content_hash
            FROM datasets
            WHERE dataset_id = ? AND version = ?
            """,
            (dataset.dataset_id, dataset.version),
        ).fetchone()

        if existing is not None:
            stored_hash = str(existing["content_hash"])
            if stored_hash == content_hash:
                return AddResult(
                    status="unchanged",
                    dataset_id=dataset.dataset_id,
                    version=dataset.version,
                    content_hash=content_hash,
                )
            raise DatasetConflictError(
                f"Dataset {dataset.dataset_id}@{dataset.version} already exists with "
                f"content hash {stored_hash} (attempted {content_hash}). "
                "Dataset versions are immutable; bump the dataset version to store changes."
            )

        created_at = datetime.now(UTC).isoformat()
        payload = _canonical_dataset_payload(dataset)
        with conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    dataset_id,
                    version,
                    content_hash,
                    canonicalization,
                    query_count,
                    created_at,
                    payload
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset.dataset_id,
                    dataset.version,
                    content_hash,
                    CANONICALIZATION_VERSION,
                    len(dataset.queries),
                    created_at,
                    payload,
                ),
            )

    return AddResult(
        status="added",
        dataset_id=dataset.dataset_id,
        version=dataset.version,
        content_hash=content_hash,
    )


def list_datasets(root: Path) -> tuple[DatasetSummary, ...]:
    """List all datasets in the workspace sorted by (dataset_id, version)."""
    with open_workspace_db(root) as conn:
        rows = conn.execute(
            """
            SELECT dataset_id, version, content_hash, query_count, created_at
            FROM datasets
            ORDER BY dataset_id ASC, version ASC
            """
        ).fetchall()

    return tuple(
        DatasetSummary(
            dataset_id=str(row["dataset_id"]),
            version=str(row["version"]),
            content_hash=str(row["content_hash"]),
            query_count=int(row["query_count"]),
            created_at=datetime.fromisoformat(str(row["created_at"])),
        )
        for row in rows
    )


def get_dataset(root: Path, dataset_id: str, version: str) -> EvalDataset:
    """Retrieve a dataset by (dataset_id, version) and verify its content hash."""
    with open_workspace_db(root) as conn:
        row = conn.execute(
            """
            SELECT content_hash, payload
            FROM datasets
            WHERE dataset_id = ? AND version = ?
            """,
            (dataset_id, version),
        ).fetchone()

    if row is None:
        raise DatasetNotFoundError(
            f"Dataset {dataset_id}@{version} not found in workspace at {root}."
        )

    stored_hash = str(row["content_hash"])
    raw_payload = str(row["payload"])
    try:
        dataset = EvalDataset.model_validate_json(raw_payload)
    except ValidationError as exc:
        raise WorkspaceError(f"stored dataset corrupted for {dataset_id}@{version}: {exc}") from exc

    recomputed_hash = dataset_content_hash(dataset)
    if recomputed_hash != stored_hash:
        raise WorkspaceError(
            f"stored dataset corrupted for {dataset_id}@{version}: "
            f"expected hash {stored_hash}, recomputed {recomputed_hash}."
        )

    return dataset


__all__ = [
    "AddResult",
    "DatasetConflictError",
    "DatasetFileError",
    "DatasetNotFoundError",
    "DatasetSummary",
    "add_dataset",
    "get_dataset",
    "list_datasets",
    "load_dataset_file",
]
