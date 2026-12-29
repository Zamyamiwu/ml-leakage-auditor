"""Unit tests for severity rollup and Markdown report generation (report.py)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ml_leakage_auditor.evaluator import evaluate_baselines
from ml_leakage_auditor.leakage import audit_leakage
from ml_leakage_auditor.profiler import profile_dataframe
from ml_leakage_auditor.report import (
    build_audit_report,
    render_markdown_report,
    rollup_severity,
)
from ml_leakage_auditor.schemas import (
    FeatureLeakage,
    Severity,
)

EXPECTED_CHECKS = [
    "Missingness",
    "Constant / ID Columns",
    "Target Imbalance",
    "Exact & Near Duplicates",
    "Single-Feature Target Leakage",
    "Baseline CV Evaluation",
]


@pytest.fixture
def clean_audit_binary_df() -> pd.DataFrame:
    """Well-separated 6-numeric + 1-categorical binary dataset with zero quality/leakage issues."""
    rng = np.random.default_rng(42)
    n = 100
    target = rng.permutation(np.array([0] * 50 + [1] * 50, dtype="int64"))
    return pd.DataFrame(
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


@pytest.fixture
def warning_only_quality_df(edge_case_quality_df: pd.DataFrame) -> pd.DataFrame:
    """Dataset with profiler WARNING flags and well-separated numeric features (zero leakage)."""
    rng = np.random.default_rng(42)
    n = len(edge_case_quality_df)
    df = edge_case_quality_df.copy()
    for idx in range(5):
        df[f"sep_num_{idx}"] = rng.normal(float(idx), 1.0, size=n)
    return df


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        ((), "PASS"),
        (("PASS",), "PASS"),
        (("PASS", "PASS"), "PASS"),
        (("PASS", "WARNING"), "WARNING"),
        (("WARNING", "PASS"), "WARNING"),
        (("WARNING", "WARNING"), "WARNING"),
        (("PASS", "CRITICAL"), "CRITICAL"),
        (("WARNING", "CRITICAL"), "CRITICAL"),
        (("CRITICAL", "WARNING", "PASS"), "CRITICAL"),
    ],
)
def test_rollup_severity_ordering(
    inputs: tuple[Severity, ...],
    expected: Severity,
) -> None:
    """Strict severity ordering PASS < WARNING < CRITICAL holds for all inputs."""
    assert rollup_severity(*inputs) == expected


def test_build_audit_report_clean_binary(
    clean_audit_binary_df: pd.DataFrame,
) -> None:
    """Clean binary classification dataset rolls up to PASS across all 6 checks."""
    profile = profile_dataframe(
        clean_audit_binary_df, target_col="target", dataset_path="data/clean_binary.csv"
    )
    leakage = audit_leakage(clean_audit_binary_df, profile)
    evaluation = evaluate_baselines(clean_audit_binary_df, profile)

    report = build_audit_report(profile, leakage, evaluation)

    assert report.overall_severity == "PASS"
    assert [finding.check for finding in report.findings] == EXPECTED_CHECKS
    assert all(finding.severity == "PASS" for finding in report.findings)


def test_build_audit_report_warning_capped_quality_flags(
    warning_only_quality_df: pd.DataFrame,
) -> None:
    """Data-quality issues (high missingness, constant/IDs, severe imbalance) roll up to WARNING."""
    profile = profile_dataframe(
        warning_only_quality_df, target_col="target", dataset_path="data/quality.csv"
    )
    leakage = audit_leakage(warning_only_quality_df, profile)
    evaluation = evaluate_baselines(warning_only_quality_df, profile)

    report = build_audit_report(profile, leakage, evaluation)
    by_check = {finding.check: finding for finding in report.findings}

    assert report.overall_severity == "WARNING"
    assert by_check["Missingness"].severity == "WARNING"
    assert "high_missing" in by_check["Missingness"].summary
    assert by_check["Constant / ID Columns"].severity == "WARNING"
    assert "const_col" in by_check["Constant / ID Columns"].summary
    assert "str_id_col" in by_check["Constant / ID Columns"].summary
    assert by_check["Target Imbalance"].severity == "WARNING"
    assert "Severe" in by_check["Target Imbalance"].summary
    assert by_check["Exact & Near Duplicates"].severity == "PASS"
    assert by_check["Single-Feature Target Leakage"].severity == "PASS"
    assert by_check["Baseline CV Evaluation"].severity == "PASS"


def test_build_audit_report_synthetic_leaky_critical(
    synthetic_leaky_binary_df: pd.DataFrame,
) -> None:
    """Mandatory synthetic leaky dataset rolls up to overall_severity == CRITICAL."""
    profile = profile_dataframe(
        synthetic_leaky_binary_df,
        target_col="target",
        dataset_path="data/synthetic_leaky.csv",
    )
    leakage = audit_leakage(synthetic_leaky_binary_df, profile)
    evaluation = evaluate_baselines(synthetic_leaky_binary_df, profile)

    report = build_audit_report(profile, leakage, evaluation)
    by_check = {finding.check: finding for finding in report.findings}

    assert report.overall_severity == "CRITICAL"
    assert by_check["Exact & Near Duplicates"].severity == "CRITICAL"
    assert by_check["Single-Feature Target Leakage"].severity == "CRITICAL"
    assert "leaky_target_copy" in by_check["Single-Feature Target Leakage"].summary


def test_build_audit_report_stage_severity_rollup_override(
    clean_audit_binary_df: pd.DataFrame,
) -> None:
    """Overall severity respects worst stage severity even on synthetic stage overrides."""
    profile = profile_dataframe(clean_audit_binary_df, target_col="target")
    leakage = audit_leakage(clean_audit_binary_df, profile)
    evaluation = evaluate_baselines(clean_audit_binary_df, profile)

    warn_report = build_audit_report(
        replace(profile, severity="WARNING"),
        leakage,
        evaluation,
    )
    assert warn_report.overall_severity == "WARNING"

    crit_report = build_audit_report(
        replace(profile, severity="WARNING"),
        replace(leakage, severity="CRITICAL"),
        evaluation,
    )
    assert crit_report.overall_severity == "CRITICAL"


def test_render_markdown_clean_vs_leaky_binary(
    clean_audit_binary_df: pd.DataFrame,
    synthetic_leaky_binary_df: pd.DataFrame,
) -> None:
    """Clean and leaky datasets render required headings, tables, and distinct leakage content."""
    clean_profile = profile_dataframe(
        clean_audit_binary_df, target_col="target", dataset_path="clean.csv"
    )
    clean_report = build_audit_report(
        clean_profile,
        audit_leakage(clean_audit_binary_df, clean_profile),
        evaluate_baselines(clean_audit_binary_df, clean_profile),
    )
    clean_md = render_markdown_report(clean_report)
    assert clean_md == render_markdown_report(clean_report)

    # Required top-level header & metadata
    assert "# ML Leakage Audit Report" in clean_md
    assert "**Overall Verdict:** **PASS**" in clean_md
    assert "`clean.csv`" in clean_md
    assert "100 rows x 8 columns" in clean_md
    assert "`target`" in clean_md
    assert "`binary_classification`" in clean_md

    # Audit Summary table structure & all 6 rows
    assert "## Audit Summary" in clean_md
    assert "| Check | Status | Details |" in clean_md
    for check in EXPECTED_CHECKS:
        assert f"| {check} |" in clean_md

    # Detailed sections
    assert "## Column Profile" in clean_md
    assert "| Column | Dtype | Missing % | Unique | Unique Ratio | Top Value % | Flags |" in clean_md
    assert "## Leakage Audit" in clean_md
    assert "### Exact & Near Duplicates" in clean_md
    assert "### Single-Feature Target Leakage" in clean_md
    assert "No features flagged for single-feature target leakage" in clean_md
    assert "### Preprocessing Leakage Contrast Demo" in clean_md
    assert "| Metric | Leaky (Pre-Split) | Clean (Train-Only Pipeline) | Delta (Leaky - Clean) |" in clean_md
    assert "## Leak-Free 5-Fold CV Baselines" in clean_md
    assert "| Model | ROC-AUC | PR-AUC | Macro-F1 |" in clean_md
    assert "`RandomForestClassifier`" in clean_md
    assert "`XGBClassifier`" in clean_md
    assert "±" in clean_md

    # Leaky report comparison
    leaky_profile = profile_dataframe(
        synthetic_leaky_binary_df, target_col="target", dataset_path="leaky.csv"
    )
    leaky_report = build_audit_report(
        leaky_profile,
        audit_leakage(synthetic_leaky_binary_df, leaky_profile),
        evaluate_baselines(synthetic_leaky_binary_df, leaky_profile),
    )
    leaky_md = render_markdown_report(leaky_report)

    assert "**Overall Verdict:** **CRITICAL**" in leaky_md
    assert "| Feature | Primary Metric | Score | Secondary Metric | Secondary Score | Status | Reason |" in leaky_md
    assert "| `leaky_target_copy` |" in leaky_md
    assert "| Exact Duplicate Rows | 30 | 15.00% | **CRITICAL** |" in leaky_md
    assert "No features flagged for single-feature target leakage" not in leaky_md


def test_render_markdown_regression_and_no_contrast(
    clean_regression_df: pd.DataFrame,
) -> None:
    """Regression report renders RMSE/MAE/R², N/A imbalance, and handles skipped contrast demo."""
    profile = profile_dataframe(
        clean_regression_df, target_col="target", dataset_path="reg.csv"
    )
    leakage = audit_leakage(clean_regression_df, profile)
    evaluation = evaluate_baselines(clean_regression_df, profile)

    report = build_audit_report(
        profile,
        replace(leakage, preprocessing_contrast=None),
        evaluation,
    )
    md = render_markdown_report(report)

    assert "`regression`" in md
    assert "Not applicable (regression task)." in md
    assert "Preprocessing contrast demo skipped" in md
    assert "| Model | RMSE | MAE | R² |" in md
    assert "`RandomForestRegressor`" in md
    assert "`XGBRegressor`" in md


def test_render_markdown_quality_flags_and_warning_feature(
    warning_only_quality_df: pd.DataFrame,
) -> None:
    """Column profile flags and WARNING single-feature rows render cleanly."""
    profile = profile_dataframe(warning_only_quality_df, target_col="target")
    leakage = audit_leakage(warning_only_quality_df, profile)
    synthetic_warn = FeatureLeakage(
        feature="mod_missing",
        metric_name="roc_auc",
        score=0.88,
        secondary_metric_name=None,
        secondary_score=None,
        severity="WARNING",
        reason="Warning leakage signal (ROC-AUC=0.880 >= 0.85).",
    )
    leakage_with_warn = replace(
        leakage,
        feature_leakages=[synthetic_warn, *leakage.feature_leakages],
        severity="WARNING",
    )
    evaluation = evaluate_baselines(warning_only_quality_df, profile)

    report = build_audit_report(profile, leakage_with_warn, evaluation)
    md = render_markdown_report(report)

    assert "**Overall Verdict:** **WARNING**" in md
    assert "High Missing" in md
    assert "Near-Constant" in md
    assert "Likely ID" in md
    assert "| `mod_missing` | `roc_auc` | 0.8800 | - | - | **WARNING** |" in md
