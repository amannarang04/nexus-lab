"""NEXUS LAB command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from nexus import __version__
from nexus.cli.dataset import dataset_app
from nexus.cli.errors import cli_error_guard
from nexus.cli.evaluate import baseline_app, evaluate_command, test_command
from nexus.storage.workspace import init_workspace, workspace_db_path

app = typer.Typer(add_completion=False, no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")
app.add_typer(baseline_app, name="baseline")
app.command("evaluate")(evaluate_command)
app.command("test")(test_command)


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
    with cli_error_guard():
        already_initialized = workspace_db_path(workspace).is_file()
        ws_path = init_workspace(workspace)

    if already_initialized:
        typer.echo(f"NEXUS workspace already initialized at {ws_path}")
    else:
        typer.echo(f"Initialized NEXUS workspace at {ws_path}")
