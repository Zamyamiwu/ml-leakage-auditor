"""Typer CLI entrypoint for ml-leakage-auditor (ml-audit)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from ml_leakage_auditor.evaluator import evaluate_baselines
from ml_leakage_auditor.explainer import (
    ExplainerError,
    build_audit_summary,
    generate_explanation,
)
from ml_leakage_auditor.leakage import audit_leakage
from ml_leakage_auditor.profiler import profile_csv
from ml_leakage_auditor.report import build_audit_report, render_markdown_report

app = typer.Typer(
    name="ml-audit",
    help=(
        "Audit a tabular CSV dataset for data-quality issues and leakage, "
        "run leak-free Random Forest & XGBoost CV baselines, and write a Markdown report."
    ),
    add_completion=False,
)


@app.command()
def audit(
    csv_path: Annotated[
        Path,
        typer.Argument(
            help="Path to the input tabular CSV dataset.",
        ),
    ],
    target: Annotated[
        str,
        typer.Option(
            "--target",
            "-t",
            help="Name of the target column to audit.",
        ),
    ],
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            "-o",
            help="Output path for the generated Markdown report.",
        ),
    ] = Path("audit_report.md"),
    explain: Annotated[
        bool,
        typer.Option(
            "--explain",
            help=(
                "Send the aggregated audit summary to an OpenAI-compatible LLM "
                "and print a plain-English executive summary."
            ),
        ),
    ] = False,
) -> None:
    """Run profiling, leakage checks, leak-free CV baselines, and write Markdown report."""
    try:
        df, profile = profile_csv(csv_path, target_col=target)
        leakage = audit_leakage(df, profile)
        evaluation = evaluate_baselines(df, profile)
        report = build_audit_report(profile, leakage, evaluation)
        markdown = render_markdown_report(report)

        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown, encoding="utf-8")
    except (ValueError, FileNotFoundError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Audit complete | Overall Status: {report.overall_severity} | "
        f"Task: {profile.task_type} | Report: {out}"
    )

    if explain:
        audit_summary = build_audit_summary(report)
        try:
            explanation = generate_explanation(audit_summary)
        except ExplainerError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc

        typer.echo("")
        typer.echo("## Executive Summary (LLM)")
        typer.echo(explanation)


if __name__ == "__main__":
    app()
