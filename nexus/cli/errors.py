"""Centralized CLI error-to-exit-code mapping for NEXUS LAB."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import typer
from pydantic import ValidationError

from nexus.core.baseline import BaselineConfigError
from nexus.evaluation.evaluator import EvaluationInputError
from nexus.storage.workspace import WorkspaceError


@contextmanager
def cli_error_guard() -> Iterator[None]:
    """Map domain, validation, I/O, and unexpected errors to exit code 2."""
    try:
        yield
    except typer.Exit:
        raise
    except (
        BaselineConfigError,
        WorkspaceError,
        EvaluationInputError,
        ValidationError,
        ValueError,
        OSError,
    ) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        typer.echo(f"error: internal error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


__all__ = ["cli_error_guard"]
