"""CLI tests for NEXUS LAB."""

from typer.testing import CliRunner

from nexus import __version__
from nexus.cli.main import app

runner = CliRunner()


def test_cli_version() -> None:
    """Verify `nexus --version` prints package name and version and exits 0."""
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"nexus-lab {__version__}"
