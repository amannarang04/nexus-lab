"""NEXUS LAB command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from nexus import __version__
from nexus.cli.dataset import dataset_app
from nexus.storage.workspace import WorkspaceError, init_workspace, workspace_db_path

app = typer.Typer(add_completion=False, no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")


def _version_callback(value: bool) -> None:
    """Print package version and exit when --version is passed."""
    if value:
        typer.echo(f"nexus-lab {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the nexus-lab version and exit.",
        ),
    ] = None,
) -> None:
    """NEXUS LAB: GraphRAG Diagnostics & Evaluation Toolkit."""


@app.command("init")
def init_command(
    workspace: Annotated[
        Path,
        typer.Option("--workspace", help="Path to the NEXUS workspace root."),
    ] = Path("."),
) -> None:
    """Initialize a NEXUS workspace in the target directory."""
    already_initialized = workspace_db_path(workspace).is_file()
    try:
        ws_path = init_workspace(workspace)
    except WorkspaceError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if already_initialized:
        typer.echo(f"NEXUS workspace already initialized at {ws_path}")
    else:
        typer.echo(f"Initialized NEXUS workspace at {ws_path}")
