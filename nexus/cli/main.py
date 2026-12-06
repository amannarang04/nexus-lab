"""NEXUS LAB command-line interface."""

from typing import Annotated

import typer

from nexus import __version__

app = typer.Typer(add_completion=False)


def _version_callback(value: bool) -> None:
    """Print package version and exit when --version is passed."""
    if value:
        typer.echo(f"nexus-lab {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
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
