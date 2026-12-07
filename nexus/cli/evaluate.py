"""Evaluation, baseline creation, and regression test CLI commands."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from nexus import __version__
from nexus.cli.errors import cli_error_guard
from nexus.core.baseline import ComparisonResult, compare_baseline, load_baseline, write_baseline
from nexus.core.schemas.baseline import (
    BASELINE_SCHEMA_VERSION,
    Baseline,
    BaselineConfiguration,
    BaselineDataset,
)
from nexus.evaluation.evaluator import EvaluationReport, evaluate, load_results_file
from nexus.storage.datasets import get_dataset

baseline_app = typer.Typer(help="Manage evaluation baselines.", no_args_is_help=True)


def _parse_dataset_ref(ref: str) -> tuple[str, str]:
    parts = ref.split("@")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(
            f"Invalid dataset reference {ref!r}: expected 'ID@VERSION' "
            "with exactly one '@' and non-empty id and version."
        )
    return parts[0], parts[1]


def _format_aligned_table(
    headers: tuple[str, ...],
    rows: Sequence[tuple[str, ...]],
    right_align_cols: set[int] | None = None,
) -> str:
    right_cols = right_align_cols or set()
    all_rows = [headers, *rows]
    widths = [max(len(row[idx]) for row in all_rows) for idx in range(len(headers))]

    lines: list[str] = []
    for row_idx, row in enumerate(all_rows):
        cols = [
            row[col_idx].rjust(widths[col_idx])
            if row_idx > 0 and col_idx in right_cols
            else row[col_idx].ljust(widths[col_idx])
            for col_idx in range(len(headers))
        ]
        lines.append("  ".join(cols))
    return "\n".join(lines)


def _format_evaluation_summary(report: EvaluationReport) -> str:
    recall_key = f"recall@{report.k}"
    precision_key = f"precision@{report.k}"
    lines = [
        f"Dataset: {report.dataset_id}@{report.dataset_version}",
        f"Hash:    {report.dataset_content_hash}",
        f"k:       {report.k}",
        f"{recall_key}:    {report.metrics[recall_key]:.4f}",
        f"{precision_key}: {report.metrics[precision_key]:.4f}",
        f"mrr:         {report.metrics['mrr']:.4f}",
        "",
    ]
    rows = [
        (
            score.query_id,
            f"{score.recall:.4f}",
            f"{score.precision:.4f}",
            f"{score.reciprocal_rank:.4f}",
        )
        for score in report.query_scores
    ]
    lines.append(
        _format_aligned_table(
            ("QUERY_ID", "RECALL", "PRECISION", "RR"),
            rows,
            right_align_cols={1, 2, 3},
        )
    )
    return "\n".join(lines)


def _format_comparison_table(result: ComparisonResult) -> str:
    rows = [
        (
            item.name,
            f"{item.baseline:.4f}",
            f"{item.current:.4f}",
            f"{item.delta:+.4f}",
            "REGRESSED" if item.regressed else "PASS",
        )
        for item in result.comparisons
    ]
    table = _format_aligned_table(
        ("METRIC", "BASELINE", "CURRENT", "DELTA", "STATUS"),
        rows,
        right_align_cols={1, 2, 3},
    )
    verdict = "RESULT: PASSED" if result.passed else "RESULT: REGRESSION DETECTED"
    return f"{table}\n{verdict}"


def _write_report_json(path: Path, report: EvaluationReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(report.model_dump_json())
    rendered = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    path.write_text(rendered, encoding="utf-8")


def evaluate_command(
    dataset: Annotated[
        str,
        typer.Option("--dataset", help="Dataset reference in ID@VERSION format."),
    ],
    results: Annotated[
        Path,
        typer.Option("--results", help="Path to retrieval results JSON file."),
    ],
    k: Annotated[
        int,
        typer.Option("--k", help="Top-k cutoff for recall@k and precision@k (>= 1)."),
    ] = 5,
    workspace: Annotated[
        Path,
        typer.Option("--workspace", help="Path to the NEXUS workspace root."),
    ] = Path("."),
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional path to write EvaluationReport JSON."),
    ] = None,
) -> None:
    """Evaluate retrieval results against a stored workspace dataset."""
    with cli_error_guard():
        if k < 1:
            raise ValueError(f"--k must be >= 1, got {k}")
        dataset_id, version = _parse_dataset_ref(dataset)
        eval_dataset = get_dataset(workspace, dataset_id, version)
        retrieval_results = load_results_file(results)
        report = evaluate(eval_dataset, retrieval_results, k=k)
        if output is not None:
            _write_report_json(output, report)
        typer.echo(_format_evaluation_summary(report))


@baseline_app.command("create")
def baseline_create_command(
    dataset: Annotated[
        str,
        typer.Option("--dataset", help="Dataset reference in ID@VERSION format."),
    ],
    results: Annotated[
        Path,
        typer.Option("--results", help="Path to retrieval results JSON file."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", help="Path to write the baseline JSON file."),
    ],
    k: Annotated[
        int,
        typer.Option("--k", help="Top-k cutoff for baseline metrics (>= 1)."),
    ] = 5,
    workspace: Annotated[
        Path,
        typer.Option("--workspace", help="Path to the NEXUS workspace root."),
    ] = Path("."),
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite an existing baseline file."),
    ] = False,
) -> None:
    """Create a regression baseline JSON file from a dataset and results file."""
    with cli_error_guard():
        if k < 1:
            raise ValueError(f"--k must be >= 1, got {k}")
        if output.exists() and not force:
            raise ValueError(
                f"Baseline file already exists at {output}. Pass --force to overwrite."
            )
        dataset_id, version = _parse_dataset_ref(dataset)
        eval_dataset = get_dataset(workspace, dataset_id, version)
        retrieval_results = load_results_file(results)
        report = evaluate(eval_dataset, retrieval_results, k=k)

        baseline = Baseline(
            schema_version=BASELINE_SCHEMA_VERSION,
            nexus_version=__version__,
            created_at=datetime.now(UTC),
            dataset=BaselineDataset(
                id=report.dataset_id,
                version=report.dataset_version,
                content_hash=report.dataset_content_hash,
                hash_algorithm="sha256",
                canonicalization=report.canonicalization,
            ),
            configuration=BaselineConfiguration(k=report.k),
            metrics=dict(report.metrics),
        )
        write_baseline(output, baseline)
        typer.echo(
            f"Created baseline at {output} "
            f"(dataset={report.dataset_id}@{report.dataset_version}, k={report.k})"
        )


def test_command(
    baseline: Annotated[
        Path,
        typer.Option("--baseline", help="Path to the baseline JSON file."),
    ],
    dataset: Annotated[
        str,
        typer.Option("--dataset", help="Dataset reference in ID@VERSION format."),
    ],
    results: Annotated[
        Path,
        typer.Option("--results", help="Path to retrieval results JSON file."),
    ],
    k: Annotated[
        int | None,
        typer.Option("--k", help="Optional top-k override (must match baseline k)."),
    ] = None,
    tolerance: Annotated[
        float,
        typer.Option("--tolerance", help="Allowed non-negative regression tolerance."),
    ] = 0.0,
    metric: Annotated[
        list[str] | None,
        typer.Option("--metric", help="Gated metric name (repeatable)."),
    ] = None,
    workspace: Annotated[
        Path,
        typer.Option("--workspace", help="Path to the NEXUS workspace root."),
    ] = Path("."),
) -> None:
    """Run deterministic regression tests against a saved baseline."""
    with cli_error_guard():
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError(f"--tolerance must be finite and >= 0.0, got {tolerance}")
        if k is not None and k < 1:
            raise ValueError(f"--k must be >= 1, got {k}")

        dataset_id, version = _parse_dataset_ref(dataset)
        loaded_baseline = load_baseline(baseline)
        effective_k = loaded_baseline.configuration.k if k is None else k

        eval_dataset = get_dataset(workspace, dataset_id, version)
        retrieval_results = load_results_file(results)
        report = evaluate(eval_dataset, retrieval_results, k=effective_k)

        if metric is not None:
            gated_names = tuple(metric)
        else:
            gated_names = tuple(
                key
                for key in loaded_baseline.metrics
                if key == "mrr" or key.startswith("recall@") or key.startswith("precision@")
            )
        tolerances_map = {name: tolerance for name in gated_names}

        cmp_result = compare_baseline(
            loaded_baseline,
            report.to_current_run(),
            gated_metrics=metric,
            tolerances=tolerances_map,
        )
        typer.echo(_format_comparison_table(cmp_result))
        if not cmp_result.passed:
            raise typer.Exit(code=1)


__all__ = ["baseline_app", "evaluate_command", "test_command"]
