"""End-to-end CLI tests for ml-audit (cli.py) using Typer's CliRunner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ml_leakage_auditor.cli import app

runner = CliRunner()


@pytest.fixture
def clean_cli_binary_csv(tmp_path: Path) -> Path:
    """Well-separated binary classification CSV with zero quality/leakage flags."""
    rng = np.random.default_rng(42)
    n = 100
    target = rng.permutation(np.array([0] * 50 + [1] * 50, dtype="int64"))
    df = pd.DataFrame(
        {
            "num_a": rng.normal(0.0, 1.0, size=n),
            "num_b": rng.uniform(10.0, 50.0, size=n),
            "num_c": rng.normal(-3.0, 2.0, size=n),
            "num_d": rng.uniform(-20.0, 20.0, size=n),
            "num_e": rng.normal(10.0, 5.0, size=n),
            "num_f": rng.uniform(0.0, 100.0, size=n),
            "cat_a": rng.choice(["low", "med", "high"], size=n),
            "target": target,
        }
    )
    csv_path = tmp_path / "clean_cli_binary.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def test_cli_happy_path_binary_classification(
    clean_cli_binary_csv: Path,
    tmp_path: Path,
) -> None:
    """Happy-path binary classification writes a complete PASS Markdown report."""
    out_path = tmp_path / "reports" / "binary_audit.md"

    result = runner.invoke(
        app,
        [str(clean_cli_binary_csv), "--target", "target", "--out", str(out_path)],
    )

    assert result.exit_code == 0, result.output
    assert out_path.exists()
    assert "PASS" in result.stdout
    assert str(out_path) in result.stdout

    md = out_path.read_text(encoding="utf-8")
    assert "# ML Leakage Audit Report" in md
    assert "**Overall Verdict:** **PASS**" in md
    assert "| Check | Status | Details |" in md
    assert "| Model | ROC-AUC | PR-AUC | Macro-F1 |" in md
    assert "`RandomForestClassifier`" in md
    assert "`XGBClassifier`" in md


def test_cli_happy_path_regression(
    clean_regression_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Happy-path regression detects task type and writes RF/XGBoost regression CV metrics."""
    csv_path = tmp_path / "clean_regression.csv"
    clean_regression_df.to_csv(csv_path, index=False)
    out_path = tmp_path / "reg_audit.md"

    result = runner.invoke(
        app,
        [str(csv_path), "--target", "target", "--out", str(out_path)],
    )

    assert result.exit_code == 0, result.output
    assert out_path.exists()
    assert "regression" in result.stdout

    md = out_path.read_text(encoding="utf-8")
    assert "`regression`" in md
    assert "`KFold`" in md
    assert "| Model | RMSE | MAE | R² |" in md
    assert "`RandomForestRegressor`" in md
    assert "`XGBRegressor`" in md


def test_cli_default_output_filename(
    clean_cli_binary_csv: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitting --out defaults to writing audit_report.md in the current directory."""
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        app,
        [str(clean_cli_binary_csv), "--target", "target"],
    )

    default_out = tmp_path / "audit_report.md"
    assert result.exit_code == 0, result.output
    assert default_out.exists()
    assert "audit_report.md" in result.stdout


def test_cli_synthetic_leaky_csv_reports_critical(
    synthetic_leaky_binary_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Synthetic leaky CSV exits 0 and writes a CRITICAL audit report."""
    csv_path = tmp_path / "synthetic_leaky.csv"
    synthetic_leaky_binary_df.to_csv(csv_path, index=False)
    out_path = tmp_path / "leaky_report.md"

    result = runner.invoke(
        app,
        [str(csv_path), "--target", "target", "--out", str(out_path)],
    )

    assert result.exit_code == 0, result.output
    assert out_path.exists()
    assert "CRITICAL" in result.stdout

    md = out_path.read_text(encoding="utf-8")
    assert "**Overall Verdict:** **CRITICAL**" in md
    assert "| `leaky_target_copy` |" in md
    assert "| Exact Duplicate Rows | 30 | 15.00% | **CRITICAL** |" in md
    assert "### Preprocessing Leakage Contrast Demo" in md
    assert "## Leak-Free 5-Fold CV Baselines" in md


def test_cli_missing_target_column_exits_nonzero(
    clean_cli_binary_csv: Path,
    tmp_path: Path,
) -> None:
    """Missing target column fails fast with non-zero exit and clear error message."""
    out_path = tmp_path / "should_not_exist.md"

    result = runner.invoke(
        app,
        [str(clean_cli_binary_csv), "--target", "missing_col", "--out", str(out_path)],
    )

    assert result.exit_code == 1
    assert not out_path.exists()
    assert "missing_col" in result.output
    assert "Error:" in result.output


def test_cli_nonexistent_csv_exits_nonzero(tmp_path: Path) -> None:
    """Nonexistent CSV path fails fast with non-zero exit and clear error message."""
    missing_csv = tmp_path / "does_not_exist.csv"
    out_path = tmp_path / "should_not_exist.md"

    result = runner.invoke(
        app,
        [str(missing_csv), "--target", "target", "--out", str(out_path)],
    )

    assert result.exit_code == 1
    assert not out_path.exists()
    assert "not found" in result.output.lower()
    assert "Error:" in result.output


def test_cli_invalid_multiclass_target_exits_nonzero(tmp_path: Path) -> None:
    """Out-of-scope multiclass target fails fast with non-zero exit."""
    csv_path = tmp_path / "multiclass.csv"
    pd.DataFrame(
        {
            "x": list(range(30)),
            "label": ["a", "b", "c"] * 10,
        }
    ).to_csv(csv_path, index=False)
    out_path = tmp_path / "should_not_exist.md"

    result = runner.invoke(
        app,
        [str(csv_path), "--target", "label", "--out", str(out_path)],
    )

    assert result.exit_code == 1
    assert not out_path.exists()
    assert "multiclass" in result.output.lower()
