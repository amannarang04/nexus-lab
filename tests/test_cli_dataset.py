"""CLI tests for `nexus init` and `nexus dataset` commands."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from nexus import __version__
from nexus.cli.main import app

runner = CliRunner()

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DATASET_PATH = REPO_ROOT / "examples" / "demo_dataset.json"


def _write_dataset_json(path: Path, query_text: str = "What is GraphRAG?") -> Path:
    payload = {
        "dataset_id": "cli-ds",
        "version": "1.0.0",
        "queries": [
            {"query_id": "q1", "query": query_text, "relevant_chunk_ids": ["c1"]},
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_cli_version_still_works() -> None:
    """nexus --version outputs version string and exits 0."""
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"nexus-lab {__version__}"


def test_cli_init_creates_workspace(tmp_path: Path) -> None:
    """nexus init initializes a new workspace and exits 0."""
    res = runner.invoke(app, ["init", "--workspace", str(tmp_path)])
    assert res.exit_code == 0
    assert "Initialized NEXUS workspace at" in res.stdout


def test_cli_init_twice_reports_already_initialized(tmp_path: Path) -> None:
    """Running nexus init twice reports already initialized and exits 0."""
    assert runner.invoke(app, ["init", "--workspace", str(tmp_path)]).exit_code == 0
    second = runner.invoke(app, ["init", "--workspace", str(tmp_path)])
    assert second.exit_code == 0
    assert "already initialized" in second.stdout


def test_cli_dataset_list_empty(tmp_path: Path) -> None:
    """nexus dataset list prints 'No datasets.' when workspace has none."""
    assert runner.invoke(app, ["init", "--workspace", str(tmp_path)]).exit_code == 0
    res = runner.invoke(app, ["dataset", "list", "--workspace", str(tmp_path)])
    assert res.exit_code == 0
    assert res.stdout.strip() == "No datasets."


def test_cli_dataset_add_and_unchanged(tmp_path: Path) -> None:
    """nexus dataset add prints added on first insert and unchanged on repeat."""
    ds_file = _write_dataset_json(tmp_path / "ds.json")
    assert runner.invoke(app, ["init", "--workspace", str(tmp_path)]).exit_code == 0

    added = runner.invoke(app, ["dataset", "add", str(ds_file), "--workspace", str(tmp_path)])
    assert added.exit_code == 0
    assert "Added dataset cli-ds@1.0.0" in added.stdout

    unchanged = runner.invoke(app, ["dataset", "add", str(ds_file), "--workspace", str(tmp_path)])
    assert unchanged.exit_code == 0
    assert "Dataset cli-ds@1.0.0 unchanged" in unchanged.stdout


def test_cli_dataset_add_conflict_exits_2_no_traceback(tmp_path: Path) -> None:
    """Conflicting dataset content under same version exits 2 with stderr message."""
    ds_file = _write_dataset_json(tmp_path / "ds.json")
    assert runner.invoke(app, ["init", "--workspace", str(tmp_path)]).exit_code == 0
    assert (
        runner.invoke(app, ["dataset", "add", str(ds_file), "--workspace", str(tmp_path)]).exit_code
        == 0
    )

    modified = _write_dataset_json(tmp_path / "ds_mod.json", query_text="Changed question?")
    conflict = runner.invoke(app, ["dataset", "add", str(modified), "--workspace", str(tmp_path)])
    assert conflict.exit_code == 2
    assert conflict.stderr.startswith("error: ")
    assert "Traceback" not in conflict.stderr
    assert "Traceback" not in conflict.stdout


def test_cli_dataset_list_contains_id_and_version(tmp_path: Path) -> None:
    """nexus dataset list displays dataset_id and version in an aligned table."""
    ds_file = _write_dataset_json(tmp_path / "ds.json")
    assert runner.invoke(app, ["init", "--workspace", str(tmp_path)]).exit_code == 0
    assert (
        runner.invoke(app, ["dataset", "add", str(ds_file), "--workspace", str(tmp_path)]).exit_code
        == 0
    )

    listed = runner.invoke(app, ["dataset", "list", "--workspace", str(tmp_path)])
    assert listed.exit_code == 0
    assert "cli-ds" in listed.stdout
    assert "1.0.0" in listed.stdout


def test_cli_add_before_init_exits_2(tmp_path: Path) -> None:
    """nexus dataset add before nexus init exits 2 with stderr error."""
    ds_file = _write_dataset_json(tmp_path / "ds.json")
    res = runner.invoke(app, ["dataset", "add", str(ds_file), "--workspace", str(tmp_path)])
    assert res.exit_code == 2
    assert res.stderr.startswith("error: ")
    assert "Traceback" not in res.stderr


def test_cli_add_bad_file_exits_2(tmp_path: Path) -> None:
    """nexus dataset add with missing or invalid file exits 2 with stderr error."""
    assert runner.invoke(app, ["init", "--workspace", str(tmp_path)]).exit_code == 0
    res = runner.invoke(
        app, ["dataset", "add", str(tmp_path / "missing.json"), "--workspace", str(tmp_path)]
    )
    assert res.exit_code == 2
    assert res.stderr.startswith("error: ")
    assert "Traceback" not in res.stderr


def test_cli_list_before_init_exits_2(tmp_path: Path) -> None:
    """nexus dataset list before nexus init exits 2 with stderr error."""
    res = runner.invoke(app, ["dataset", "list", "--workspace", str(tmp_path)])
    assert res.exit_code == 2
    assert res.stderr.startswith("error: ")


def test_cli_end_to_end_with_demo_dataset(tmp_path: Path) -> None:
    """End-to-end flow: init -> add examples/demo_dataset.json -> list."""
    assert DEMO_DATASET_PATH.is_file()

    init_res = runner.invoke(app, ["init", "--workspace", str(tmp_path)])
    assert init_res.exit_code == 0

    add_res = runner.invoke(
        app, ["dataset", "add", str(DEMO_DATASET_PATH), "--workspace", str(tmp_path)]
    )
    assert add_res.exit_code == 0
    assert "Added dataset demo@1.0.0" in add_res.stdout

    list_res = runner.invoke(app, ["dataset", "list", "--workspace", str(tmp_path)])
    assert list_res.exit_code == 0
    assert "demo" in list_res.stdout
    assert "1.0.0" in list_res.stdout
    assert "5" in list_res.stdout
