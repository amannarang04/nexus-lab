"""CLI tests for `nexus test` regression gating and exit-code contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import nexus.cli.evaluate as cli_eval_module
from nexus.cli.main import app

runner = CliRunner()

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DATASET_PATH = REPO_ROOT / "examples" / "demo_dataset.json"
DEMO_RESULTS_PATH = REPO_ROOT / "examples" / "demo_results.json"


def _seed_ws_and_baseline(tmp_path: Path, k: int = 2) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    baseline_path = tmp_path / "baseline.json"
    assert runner.invoke(app, ["init", "--workspace", str(ws)]).exit_code == 0
    assert (
        runner.invoke(
            app,
            ["dataset", "add", str(DEMO_DATASET_PATH), "--workspace", str(ws)],
        ).exit_code
        == 0
    )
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
                str(k),
                "--output",
                str(baseline_path),
                "--workspace",
                str(ws),
            ],
        ).exit_code
        == 0
    )
    return ws, baseline_path


def _write_modified_results(path: Path, overrides: dict[str, list[str]]) -> Path:
    raw = json.loads(DEMO_RESULTS_PATH.read_text(encoding="utf-8"))
    for entry in raw["results"]:
        qid = entry["query_id"]
        if qid in overrides:
            entry["retrieved_chunk_ids"] = overrides[qid]
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_test_identical_results_passes_exit_0(tmp_path: Path) -> None:
    """Identical results pass with exit code 0 and RESULT: PASSED."""
    ws, baseline_path = _seed_ws_and_baseline(tmp_path)
    res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(baseline_path),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 0
    assert "PASS" in res.stdout
    assert "RESULT: PASSED" in res.stdout


def test_test_degraded_results_regresses_exit_1(tmp_path: Path) -> None:
    """Degraded results fail regression gate with exit code 1 (never 2)."""
    ws, baseline_path = _seed_ws_and_baseline(tmp_path)
    degraded = _write_modified_results(tmp_path / "degraded.json", {"q1": []})

    res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(baseline_path),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(degraded),
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 1
    assert res.exit_code != 2
    assert "REGRESSED" in res.stdout
    assert "RESULT: REGRESSION DETECTED" in res.stdout


def test_test_degradation_within_tolerance_passes_exit_0(tmp_path: Path) -> None:
    """Degradation smaller than --tolerance passes with exit code 0."""
    ws, baseline_path = _seed_ws_and_baseline(tmp_path)
    # Dropping chunk-001 from q1 lowers recall@2 by 0.10, precision@2 by 0.10, mrr by 0.20;
    # instead move chunk-003 to rank 2 in q2: recall@2=0.5, precision@2=0.4, mrr drops 0.10.
    slightly_degraded = _write_modified_results(
        tmp_path / "slight.json",
        {"q2": ["chunk-999", "chunk-003"]},
    )

    res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(baseline_path),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(slightly_degraded),
            "--tolerance",
            "0.15",
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 0
    assert "RESULT: PASSED" in res.stdout


def test_test_improved_results_passes_exit_0(tmp_path: Path) -> None:
    """Improved retrieval results pass with exit code 0."""
    ws, baseline_path = _seed_ws_and_baseline(tmp_path)
    improved = _write_modified_results(
        tmp_path / "improved.json",
        {"q5": ["chunk-007"]},
    )

    res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(baseline_path),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(improved),
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 0
    assert "RESULT: PASSED" in res.stdout


def test_test_missing_baseline_file_exits_2(tmp_path: Path) -> None:
    """Missing baseline file is a config error (exit 2, never 1)."""
    ws, _ = _seed_ws_and_baseline(tmp_path)
    res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(tmp_path / "missing_baseline.json"),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 2
    assert res.exit_code != 1
    assert res.stderr.startswith("error: ")


def test_test_unsupported_baseline_schema_version_exits_2(tmp_path: Path) -> None:
    """Baseline with schema_version 2.0.0 exits 2."""
    ws, baseline_path = _seed_ws_and_baseline(tmp_path)
    raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    raw["schema_version"] = "2.0.0"
    v2_path = tmp_path / "baseline_v2.json"
    v2_path.write_text(json.dumps(raw), encoding="utf-8")

    res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(v2_path),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 2
    assert res.exit_code != 1
    assert res.stderr.startswith("error: ")


def test_test_dataset_content_changed_hash_mismatch_exits_2(tmp_path: Path) -> None:
    """Pointing nexus test at a modified dataset version exits 2 with hash mismatch."""
    ws, baseline_path = _seed_ws_and_baseline(tmp_path)
    ds_raw = json.loads(DEMO_DATASET_PATH.read_text(encoding="utf-8"))
    ds_raw["version"] = "1.0.1"
    ds_raw["queries"][0]["relevant_chunk_ids"] = ["chunk-999"]
    ds_v2 = tmp_path / "demo_v2.json"
    ds_v2.write_text(json.dumps(ds_raw), encoding="utf-8")
    assert (
        runner.invoke(
            app,
            ["dataset", "add", str(ds_v2), "--workspace", str(ws)],
        ).exit_code
        == 0
    )

    res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(baseline_path),
            "--dataset",
            "demo@1.0.1",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 2
    assert "hash mismatch" in res.stderr.lower()


def test_test_different_k_than_baseline_exits_2(tmp_path: Path) -> None:
    """Specifying --k different from baseline.configuration.k exits 2."""
    ws, baseline_path = _seed_ws_and_baseline(tmp_path, k=2)
    res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(baseline_path),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--k",
            "5",
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 2
    assert res.exit_code != 1
    assert res.stderr.startswith("error: ")


def test_test_baseline_missing_gated_metric_exits_2(tmp_path: Path) -> None:
    """Baseline lacking a requested or default gated metric exits 2."""
    ws, baseline_path = _seed_ws_and_baseline(tmp_path, k=2)
    raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    del raw["metrics"]["mrr"]
    trimmed_path = tmp_path / "trimmed_baseline.json"
    trimmed_path.write_text(json.dumps(raw), encoding="utf-8")

    res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(trimmed_path),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--metric",
            "mrr",
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 2
    assert res.stderr.startswith("error: ")


def test_test_negative_tolerance_exits_2(tmp_path: Path) -> None:
    """Negative --tolerance exits 2."""
    ws, baseline_path = _seed_ws_and_baseline(tmp_path)
    res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(baseline_path),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--tolerance",
            "-0.01",
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 2
    assert res.stderr.startswith("error: ")


def test_test_metric_flag_restricts_gating(tmp_path: Path) -> None:
    """--metric restricts gating so regression outside selected metrics still exits 0."""
    ws, baseline_path = _seed_ws_and_baseline(tmp_path)
    # Moving chunk-003 to rank 2 drops mrr, while recall@2 and precision@2 stay identical.
    mrr_only_drop = _write_modified_results(
        tmp_path / "mrr_drop.json",
        {"q2": ["chunk-999", "chunk-003"]},
    )

    res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(baseline_path),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(mrr_only_drop),
            "--metric",
            "recall@2",
            "--metric",
            "precision@2",
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 0
    assert "RESULT: PASSED" in res.stdout


def test_test_malformed_results_json_exits_2_no_traceback(tmp_path: Path) -> None:
    """Malformed results JSON exits 2 with clean stderr and no traceback."""
    ws, baseline_path = _seed_ws_and_baseline(tmp_path)
    bad_results = tmp_path / "bad_results.json"
    bad_results.write_text("{broken json", encoding="utf-8")

    res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(baseline_path),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(bad_results),
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 2
    assert res.stderr.startswith("error: ")
    assert "Traceback" not in res.stderr
    assert "Traceback" not in res.stdout


def test_test_unexpected_runtime_error_exits_2_internal_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unexpected internal errors exit 2 with 'error: internal error:' and never exit 1."""
    ws, baseline_path = _seed_ws_and_baseline(tmp_path)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(cli_eval_module, "evaluate", _boom)

    res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(baseline_path),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 2
    assert res.exit_code != 1
    assert "error: internal error: boom" in res.stderr
    assert "Traceback" not in res.stderr


def test_end_to_end_init_add_baseline_create_and_test(tmp_path: Path) -> None:
    """Full end-to-end CLI flow: init -> add -> baseline create -> test (0) -> degraded (1)."""
    ws = tmp_path / "e2e_ws"
    baseline_path = tmp_path / "e2e_baseline.json"

    assert runner.invoke(app, ["init", "--workspace", str(ws)]).exit_code == 0
    assert (
        runner.invoke(
            app,
            ["dataset", "add", str(DEMO_DATASET_PATH), "--workspace", str(ws)],
        ).exit_code
        == 0
    )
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

    pass_res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(baseline_path),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(DEMO_RESULTS_PATH),
            "--workspace",
            str(ws),
        ],
    )
    assert pass_res.exit_code == 0
    assert "RESULT: PASSED" in pass_res.stdout

    degraded = _write_modified_results(tmp_path / "e2e_degraded.json", {"q1": [], "q3": []})
    fail_res = runner.invoke(
        app,
        [
            "test",
            "--baseline",
            str(baseline_path),
            "--dataset",
            "demo@1.0.0",
            "--results",
            str(degraded),
            "--workspace",
            str(ws),
        ],
    )
    assert fail_res.exit_code == 1
    assert "RESULT: REGRESSION DETECTED" in fail_res.stdout
