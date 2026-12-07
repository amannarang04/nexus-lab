"""Dataset management CLI commands for NEXUS LAB."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from nexus.storage.datasets import (
    DatasetFileError,
    DatasetSummary,
    add_dataset,
    list_datasets,
    load_dataset_file,
)
from nexus.storage.workspace import WorkspaceError

dataset_app = typer.Typer(help="Manage evaluation datasets.", no_args_is_help=True)


def _format_dataset_table(datasets: tuple[DatasetSummary, ...]) -> str:
    headers = ("ID", "VERSION", "QUERIES", "HASH", "CREATED_AT")
    rows = [
        (
            item.dataset_id,
            item.version,
            str(item.query_count),
            item.content_hash,
            item.created_at.isoformat(),
        )
        for item in datasets
    ]
    all_rows = [headers, *rows]
    widths = [max(len(row[idx]) for row in all_rows) for idx in range(len(headers))]

    lines: list[str] = []
    for row_idx, row in enumerate(all_rows):
        formatted_cols = [
            row[col_idx].rjust(widths[col_idx])
            if row_idx > 0 and col_idx == 2
            else row[col_idx].ljust(widths[col_idx])
            for col_idx in range(len(headers))
        ]
        lines.append("  ".join(formatted_cols))
    return "\n".join(lines)


@dataset_app.command("add")
def add_command(
    file: Annotated[
        Path,
        typer.Argument(help="Path to the evaluation dataset JSON file."),
    ],
    workspace: Annotated[
        Path,
        typer.Option("--workspace", help="Path to the NEXUS workspace root."),
    ] = Path("."),
) -> None:
    """Add an evaluation dataset file to the workspace."""
    try:
        dataset = load_dataset_file(file)
        result = add_dataset(workspace, dataset)
    except (WorkspaceError, DatasetFileError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if result.status == "added":
        typer.echo(f"Added dataset {result.dataset_id}@{result.version} ({result.content_hash})")
    else:
        typer.echo(f"Dataset {result.dataset_id}@{result.version} unchanged")


@dataset_app.command("list")
def list_command(
    workspace: Annotated[
        Path,
        typer.Option("--workspace", help="Path to the NEXUS workspace root."),
    ] = Path("."),
) -> None:
    """List evaluation datasets registered in the workspace."""
    try:
        datasets = list_datasets(workspace)
    except WorkspaceError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if not datasets:
        typer.echo("No datasets.")
        return

    typer.echo(_format_dataset_table(datasets))


__all__ = ["dataset_app"]
