"""CLI tests for `nexus evaluate` and `nexus baseline create`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nexus.cli.main import app
from nexus.core.baseline import load_baseline
from nexus.evaluation.evaluator import EvaluationReport

runner = CliRunner()

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DATASET_PATH = REPO_ROOT / "examples" / "demo_dataset.json"
DEMO_RESULTS_PATH = REPO_ROOT / "examples" / "demo_results.json"


def _seed_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    assert runner.invoke(app, ["init", "--workspace", str(ws)]).exit_code == 0
    assert (
        runner.invoke(
            app,
            ["dataset", "add", str(DEMO_DATASET_PATH), "--workspace", str(ws)],
        ).exit_code
        == 0
    )
    return ws


def test_evaluate_prints_metrics_and_per_query_table(tmp_path: Path) -> None:
    """nexus evaluate prints dataset info, aggregate metrics, and per-query scores."""
    ws = _seed_workspace(tmp_path)
    res = runner.invoke(
        app,
        [
            "evaluate",
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--k",
            "2",
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 0
    assert "demo@1.0.0" in res.stdout
    assert "recall@2" in res.stdout
    assert "0.5000" in res.stdout
    assert "precision@2" in res.stdout
    assert "0.4000" in res.stdout
    assert "mrr" in res.stdout
    assert "0.6667" in res.stdout
    assert "QUERY_ID" in res.stdout
    assert "q1" in res.stdout
    assert "q5" in res.stdout


def test_evaluate_output_writes_deterministic_valid_json(tmp_path: Path) -> None:
    """--output writes deterministic, sorted-key EvaluationReport JSON."""
    ws = _seed_workspace(tmp_path)
    out_a = tmp_path / "report_a.json"
    out_b = tmp_path / "report_b.json"

    res_a = runner.invoke(
        app,
        [
            "evaluate",
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--k",
            "2",
            "--workspace",
            str(ws),
            "--output",
            str(out_a),
        ],
    )
    res_b = runner.invoke(
        app,
        [
            "evaluate",
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--k",
            "2",
            "--workspace",
            str(ws),
            "--output",
            str(out_b),
        ],
    )
    assert res_a.exit_code == 0
    assert res_b.exit_code == 0

    raw_a = out_a.read_text(encoding="utf-8")
    raw_b = out_b.read_text(encoding="utf-8")
    assert raw_a == raw_b
    assert raw_a.endswith("\n")

    parsed = EvaluationReport.model_validate_json(raw_a)
    assert parsed.dataset_id == "demo"
    assert parsed.k == 2


@pytest.mark.parametrize("bad_ref", ["demo", "demo@", "@1.0.0", "a@b@c"])
def test_evaluate_bad_dataset_ref_exits_2(tmp_path: Path, bad_ref: str) -> None:
    """Malformed ID@VERSION dataset references exit 2 with stderr error."""
    ws = _seed_workspace(tmp_path)
    res = runner.invoke(
        app,
        [
            "evaluate",
            "--dataset",
            bad_ref,
            "--results",
            str(DEMO_RESULTS_PATH),
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 2
    assert res.stderr.startswith("error: ")
    assert "Traceback" not in res.stderr


@pytest.mark.parametrize("bad_k", ["0", "-2"])
def test_evaluate_invalid_k_exits_2(tmp_path: Path, bad_k: str) -> None:
    """Non-positive --k values exit 2 with stderr error."""
    ws = _seed_workspace(tmp_path)
    res = runner.invoke(
        app,
        [
            "evaluate",
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--k",
            bad_k,
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 2
    assert res.stderr.startswith("error: ")


def test_evaluate_missing_query_in_results_exits_2(tmp_path: Path) -> None:
    """Results missing a dataset query exit 2."""
    ws = _seed_workspace(tmp_path)
    partial_results = tmp_path / "partial.json"
    partial_results.write_text(
        json.dumps({"results": [{"query_id": "q1", "retrieved_chunk_ids": ["chunk-001"]}]}),
        encoding="utf-8",
    )

    res = runner.invoke(
        app,
        [
            "evaluate",
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(partial_results),
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 2
    assert res.stderr.startswith("error: ")
    assert "Traceback" not in res.stderr


def test_evaluate_unknown_dataset_exits_2(tmp_path: Path) -> None:
    """Evaluating an unknown dataset version exits 2."""
    ws = _seed_workspace(tmp_path)
    res = runner.invoke(
        app,
        [
            "evaluate",
            "--dataset",
            "missing@9.9.9",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 2
    assert res.stderr.startswith("error: ")


def test_evaluate_typer_usage_error_exits_2() -> None:
    """Typer missing-option usage errors exit with code 2."""
    res = runner.invoke(app, ["evaluate"])
    assert res.exit_code == 2


def test_baseline_create_writes_loadable_baseline(tmp_path: Path) -> None:
    """nexus baseline create writes a valid baseline file loadable by load_baseline."""
    ws = _seed_workspace(tmp_path)
    baseline_path = tmp_path / "baseline.json"

    res = runner.invoke(
        app,
        [
            "baseline",
            "create",
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--k",
            "5",
            "--output",
            str(baseline_path),
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 0
    assert baseline_path.is_file()

    loaded = load_baseline(baseline_path)
    assert loaded.dataset.id == "demo"
    assert loaded.dataset.version == "1.0.0"
    assert loaded.configuration.k == 5
    assert "recall@5" in loaded.metrics
    assert "precision@5" in loaded.metrics
    assert "mrr" in loaded.metrics


def test_baseline_create_refuses_overwrite_without_force(tmp_path: Path) -> None:
    """nexus baseline create refuses to overwrite existing files unless --force is passed."""
    ws = _seed_workspace(tmp_path)
    baseline_path = tmp_path / "baseline.json"

    first = runner.invoke(
        app,
        [
            "baseline",
            "create",
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--k",
            "5",
            "--output",
            str(baseline_path),
            "--workspace",
            str(ws),
        ],
    )
    assert first.exit_code == 0
    original_text = baseline_path.read_text(encoding="utf-8")

    second = runner.invoke(
        app,
        [
            "baseline",
            "create",
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--k",
            "2",
            "--output",
            str(baseline_path),
            "--workspace",
            str(ws),
        ],
    )
    assert second.exit_code == 2
    assert second.stderr.startswith("error: ")
    assert baseline_path.read_text(encoding="utf-8") == original_text


def test_baseline_create_force_overwrites(tmp_path: Path) -> None:
    """nexus baseline create --force overwrites an existing baseline file."""
    ws = _seed_workspace(tmp_path)
    baseline_path = tmp_path / "baseline.json"

    assert (
        runner.invoke(
            app,
            [
                "baseline",
                "create",
                "--dataset",
                "demo@1.0.0",
                "--results",
                str(DEMO_RESULTS_PATH),
                "--k",
                "5",
                "--output",
                str(baseline_path),
                "--workspace",
                str(ws),
            ],
        ).exit_code
        == 0
    )

    forced = runner.invoke(
        app,
        [
            "baseline",
            "create",
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--k",
            "2",
            "--output",
            str(baseline_path),
            "--workspace",
            str(ws),
            "--force",
        ],
    )
    assert forced.exit_code == 0
    assert load_baseline(baseline_path).configuration.k == 2
