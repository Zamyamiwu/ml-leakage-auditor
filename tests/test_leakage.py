"""Unit tests for duplicate checks, single-feature target leakage, and preproc contrast."""

import numpy as np
import pandas as pd
import pytest

from ml_leakage_auditor.leakage import (
    audit_leakage,
    detect_exact_duplicates,
    detect_feature_leakage,
    detect_near_duplicates,
    duplicate_severity,
    run_preprocessing_contrast_demo,
)
from ml_leakage_auditor.profiler import profile_dataframe


@pytest.fixture
def clean_leakage_binary_df() -> pd.DataFrame:
    """Well-separated 6-numeric + 1-categorical binary dataset with zero leakage."""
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
def clean_leakage_regression_df() -> pd.DataFrame:
    """Well-separated 6-numeric + 1-categorical regression dataset with zero leakage."""
    rng = np.random.default_rng(42)
    n = 100
    num_a = rng.normal(0.0, 1.0, size=n)
    num_b = rng.normal(0.0, 1.0, size=n)
    num_c = rng.normal(0.0, 1.0, size=n)
    num_d = rng.normal(0.0, 1.0, size=n)
    num_e = rng.normal(0.0, 1.0, size=n)
    num_f = rng.normal(0.0, 1.0, size=n)
    cat_a = rng.choice(["north", "south", "east", "west"], size=n)
    target = (
        1.0 * num_a
        - 1.0 * num_b
        + 1.0 * num_c
        - 1.0 * num_d
        + rng.normal(0.0, 1.0, size=n)
    )
    return pd.DataFrame(
        {
            "num_a": num_a,
            "num_b": num_b,
            "num_c": num_c,
            "num_d": num_d,
            "num_e": num_e,
            "num_f": num_f,
            "cat_a": cat_a,
            "target": target,
        }
    )


def test_clean_binary_dataset_passes_leakage_audit(
    clean_leakage_binary_df: pd.DataFrame,
) -> None:
    profile = profile_dataframe(clean_leakage_binary_df, target_col="target")
    result = audit_leakage(clean_leakage_binary_df, profile)

    assert result.exact_duplicate_rows == 0
    assert result.exact_duplicate_pct == pytest.approx(0.0)
    assert result.near_duplicate_pairs == 0
    assert result.near_duplicate_rows == 0
    assert result.near_duplicate_pct == pytest.approx(0.0)
    assert "all 100 deduplicated rows" in result.near_duplicate_method
    assert len(result.feature_leakages) == 7
    assert all(fl.severity == "PASS" for fl in result.feature_leakages)
    assert result.preprocessing_contrast is not None
    assert result.preprocessing_contrast.metric_name == "ROC-AUC"
    assert result.severity == "PASS"


def test_clean_regression_dataset_passes_leakage_audit(
    clean_leakage_regression_df: pd.DataFrame,
) -> None:
    profile = profile_dataframe(clean_leakage_regression_df, target_col="target")
    result = audit_leakage(clean_leakage_regression_df, profile)

    assert result.exact_duplicate_rows == 0
    assert result.near_duplicate_pairs == 0
    assert len(result.feature_leakages) == 7
    assert all(fl.severity == "PASS" for fl in result.feature_leakages)
    assert result.preprocessing_contrast is not None
    assert result.preprocessing_contrast.metric_name == "RMSE"
    assert result.severity == "PASS"


def test_exact_duplicates_detected_despite_unique_auto_increment_ids(
    clean_leakage_binary_df: pd.DataFrame,
) -> None:
    # Add 10 exact duplicate feature rows (out of 110 -> ~9.09% >= 5.0% CRITICAL)
    # and assign globally unique auto-incrementing IDs to every row.
    dups = clean_leakage_binary_df.iloc[:10].copy()
    # Flip target on duplicate rows to also verify target_col is excluded
    dups["target"] = 1 - dups["target"]
    df = pd.concat([clean_leakage_binary_df, dups], ignore_index=True)
    df.insert(0, "record_id", np.arange(1, len(df) + 1, dtype="int64"))

    profile = profile_dataframe(df, target_col="target")
    assert "record_id" in profile.likely_id_cols

    result = audit_leakage(df, profile)
    assert result.exact_duplicate_rows == 10
    assert result.exact_duplicate_pct == pytest.approx(10 / 110 * 100.0)
    assert duplicate_severity(result.exact_duplicate_pct) == "CRITICAL"
    assert result.severity == "CRITICAL"
    # Exact duplicates must be dropped before near-duplicate search
    assert result.near_duplicate_pairs == 0
    # Likely ID column must not appear in feature leakages
    assert "record_id" not in {fl.feature for fl in result.feature_leakages}


@pytest.mark.parametrize(
    ("n_dups", "expected_severity"),
    [
        (0, "PASS"),  # 0.0%
        (2, "WARNING"),  # 2 / 102 = 1.96% (>= 1.0%, < 5.0%)
        (6, "CRITICAL"),  # 6 / 106 = 5.66% (>= 5.0%)
    ],
)
def test_exact_duplicate_severity_thresholds(
    clean_leakage_binary_df: pd.DataFrame,
    n_dups: int,
    expected_severity: str,
) -> None:
    df = (
        pd.concat(
            [clean_leakage_binary_df, clean_leakage_binary_df.iloc[:n_dups].copy()],
            ignore_index=True,
        )
        if n_dups > 0
        else clean_leakage_binary_df.copy()
    )
    profile = profile_dataframe(df, target_col="target")
    result = audit_leakage(df, profile)

    assert result.exact_duplicate_rows == n_dups
    assert duplicate_severity(result.exact_duplicate_pct) == expected_severity
    assert result.severity == expected_severity


@pytest.mark.parametrize(
    ("n_jittered", "expected_severity"),
    [
        (1, "WARNING"),  # 2 / 101 = 1.98% (>= 1.0%, < 5.0%)
        (4, "CRITICAL"),  # 8 / 104 = 7.69% (>= 5.0%)
    ],
)
def test_near_duplicate_jittered_rows_and_thresholds(
    clean_leakage_binary_df: pd.DataFrame,
    n_jittered: int,
    expected_severity: str,
) -> None:
    rng = np.random.default_rng(42)
    jittered = clean_leakage_binary_df.iloc[:n_jittered].copy()
    for col in ("num_a", "num_b", "num_c", "num_d", "num_e", "num_f"):
        jittered[col] = jittered[col] + rng.normal(0.0, 1e-3, size=n_jittered)
    df = pd.concat([clean_leakage_binary_df, jittered], ignore_index=True)

    profile = profile_dataframe(df, target_col="target")
    result = audit_leakage(df, profile)

    assert result.exact_duplicate_rows == 0
    assert result.near_duplicate_pairs == n_jittered
    assert result.near_duplicate_rows == 2 * n_jittered
    assert result.near_duplicate_pct == pytest.approx(2 * n_jittered / len(df) * 100.0)
    assert duplicate_severity(result.near_duplicate_pct) == expected_severity
    assert result.severity == expected_severity


def test_near_duplicate_large_dataset_deterministic_sampling_guard() -> None:
    rng = np.random.default_rng(42)
    n = 5100
    df = pd.DataFrame(
        {
            "f1": rng.normal(0.0, 10.0, size=n),
            "f2": rng.normal(0.0, 10.0, size=n),
            "f3": rng.normal(0.0, 10.0, size=n),
            "f4": rng.normal(0.0, 10.0, size=n),
            "cat_low": rng.choice(["a", "b", "c", "d"], size=n),
            "cat_high": rng.choice([f"grp_{i}" for i in range(30)], size=n),
            "target": rng.integers(0, 2, size=n),
        }
    )
    profile = profile_dataframe(df, target_col="target")

    first = detect_near_duplicates(df, profile, random_state=42)
    second = detect_near_duplicates(df, profile, random_state=42)

    assert first == second
    pairs, rows, pct, method = first
    assert "5000/5100" in method
    assert "random_state=42" in method
    assert "0.05*sqrt(8)" in method  # 4 numeric + 4 one-hot (cat_high >20 excluded)
    assert pairs >= 0
    assert rows >= 0
    assert 0.0 <= pct <= 100.0


def test_regression_numeric_correlation_warning_and_critical_boundaries() -> None:
    rng = np.random.default_rng(42)
    n = 200
    y = rng.normal(0.0, 1.0, size=n)
    noise = rng.normal(0.0, 1.0, size=n)
    # Orthogonalize noise against y for exact Pearson r control
    noise = noise - (np.dot(noise, y) / np.dot(y, y)) * y
    y_unit = (y - y.mean()) / y.std()
    n_unit = (noise - noise.mean()) / noise.std()

    def make_corr(r: float) -> np.ndarray:
        return r * y_unit + np.sqrt(1.0 - r * r) * n_unit

    # Nonlinear monotonic feature: high Spearman (>= 0.99), lower Pearson (< 0.85)
    nonlinear_mono = np.exp(3.0 * y_unit)

    df = pd.DataFrame(
        {
            "safe_num": make_corr(0.50),
            "warn_num": make_corr(0.90),  # 0.85 <= 0.90 < 0.95 -> WARNING
            "crit_num": make_corr(0.97),  # >= 0.95 -> CRITICAL
            "spearman_crit": nonlinear_mono,
            "target": y,
        }
    )
    # Introduce some NaNs to ensure non-null pair handling works cleanly
    df.loc[:5, "warn_num"] = np.nan

    profile = profile_dataframe(df, target_col="target")
    findings = {fl.feature: fl for fl in detect_feature_leakage(df, profile)}

    assert findings["safe_num"].severity == "PASS"
    assert findings["safe_num"].score < 0.85
    assert findings["safe_num"].secondary_score is not None

    assert findings["warn_num"].severity == "WARNING"
    assert 0.85 <= findings["warn_num"].score < 0.95
    assert findings["warn_num"].secondary_metric_name in {
        "abs_pearson_r",
        "abs_spearman_rho",
    }

    assert findings["crit_num"].severity == "CRITICAL"
    assert findings["crit_num"].score >= 0.95

    assert findings["spearman_crit"].severity == "CRITICAL"
    assert findings["spearman_crit"].metric_name == "abs_spearman_rho"
    assert findings["spearman_crit"].score >= 0.99
    assert findings["spearman_crit"].secondary_metric_name == "abs_pearson_r"
    assert findings["spearman_crit"].secondary_score is not None
    assert findings["spearman_crit"].secondary_score < findings["spearman_crit"].score


def test_regression_categorical_single_feature_cv_leakage() -> None:
    rng = np.random.default_rng(42)
    n = 200
    bucket = rng.choice(["tier_low", "tier_mid", "tier_high"], size=n)
    bucket_values = {"tier_low": 10.0, "tier_mid": 50.0, "tier_high": 90.0}
    target = np.array([bucket_values[b] for b in bucket]) + rng.normal(0.0, 1.0, size=n)

    # Also build a moderately leaky categorical (~0.88 CV R^2 -> WARNING)
    warn_target_base = np.array([bucket_values[b] for b in bucket])
    # Pure noise categorical
    clean_cat = rng.choice(["alpha", "beta", "gamma"], size=n)

    df = pd.DataFrame(
        {
            "leaky_cat": bucket,
            "clean_cat": clean_cat,
            "target": target,
        }
    )
    # Include missing values in raw string categorical column
    df.loc[0, "leaky_cat"] = np.nan

    profile = profile_dataframe(df, target_col="target")
    findings = {fl.feature: fl for fl in detect_feature_leakage(df, profile)}

    assert findings["leaky_cat"].metric_name == "cv_r2"
    assert findings["leaky_cat"].score >= 0.95
    assert findings["leaky_cat"].severity == "CRITICAL"
    assert findings["clean_cat"].severity == "PASS"

    # Separate regression dataset tuned for WARNING categorical CV R^2 (~0.88)
    df_warn = pd.DataFrame(
        {
            "warn_cat": bucket,
            "target": warn_target_base + rng.normal(0.0, 11.5, size=n),
        }
    )
    profile_warn = profile_dataframe(df_warn, target_col="target")
    warn_finding = detect_feature_leakage(df_warn, profile_warn)[0]
    assert 0.85 <= warn_finding.score < 0.95
    assert warn_finding.severity == "WARNING"


def test_classification_numeric_auc_and_nmi_boundaries() -> None:
    rng = np.random.default_rng(42)
    n = 300
    y = rng.permutation(np.array([0] * 150 + [1] * 150, dtype="int64"))

    # Clean noise feature
    safe_feat = rng.normal(0.0, 1.0, size=n)

    # Warning feature: ROC-AUC in [0.85, 0.95), NMI < 0.75
    warn_feat = y + rng.normal(0.0, 0.58, size=n)

    # Inverted critical feature: -y + small noise -> tests max(auc, 1 - auc) >= 0.95
    inverted_crit = -y + rng.normal(0.0, 0.05, size=n)

    # Symmetric non-monotonic feature: ROC-AUC ~ 0.50, but NMI in [0.50, 0.75) -> WARNING via NMI
    signs = rng.choice([-1.0, 1.0], size=n)
    flip_mask = rng.random(size=n) < 0.08
    y_noisy = np.where(flip_mask, 1 - y, y)
    nmi_warn_feat = np.where(
        y_noisy == 1,
        rng.normal(0.0, 0.1, size=n),
        signs * 10.0 + rng.normal(0.0, 0.1, size=n),
    )

    # Symmetric non-monotonic feature: ROC-AUC ~ 0.50, but NMI >= 0.75 -> CRITICAL via NMI
    nmi_crit_feat = np.where(
        y == 1,
        rng.normal(0.0, 0.1, size=n),
        signs * 10.0 + rng.normal(0.0, 0.1, size=n),
    )

    df = pd.DataFrame(
        {
            "safe_feat": safe_feat,
            "warn_feat": warn_feat,
            "inverted_crit": inverted_crit,
            "nmi_warn_feat": nmi_warn_feat,
            "nmi_crit_feat": nmi_crit_feat,
            "target": y,
        }
    )

    profile = profile_dataframe(df, target_col="target")
    findings = {fl.feature: fl for fl in detect_feature_leakage(df, profile)}

    assert findings["safe_feat"].severity == "PASS"
    assert findings["safe_feat"].score < 0.85
    assert findings["safe_feat"].secondary_score is not None
    assert 0.0 <= findings["safe_feat"].secondary_score < 0.50

    assert findings["warn_feat"].severity == "WARNING"
    assert 0.85 <= findings["warn_feat"].score < 0.95

    assert findings["inverted_crit"].severity == "CRITICAL"
    assert findings["inverted_crit"].score >= 0.95
    assert findings["inverted_crit"].secondary_score is not None
    assert findings["inverted_crit"].secondary_score >= 0.75

    # Symmetric non-monotonic features trigger WARNING / CRITICAL purely via Normalized MI
    assert findings["nmi_warn_feat"].score < 0.65
    assert findings["nmi_warn_feat"].secondary_score is not None
    assert 0.50 <= findings["nmi_warn_feat"].secondary_score < 0.75
    assert findings["nmi_warn_feat"].severity == "WARNING"

    assert findings["nmi_crit_feat"].score < 0.65
    assert findings["nmi_crit_feat"].secondary_score is not None
    assert findings["nmi_crit_feat"].secondary_score >= 0.75
    assert findings["nmi_crit_feat"].severity == "CRITICAL"


def test_classification_raw_string_categorical_leakage_via_pipeline_cv(
    string_binary_df: pd.DataFrame,
) -> None:
    df = string_binary_df.copy()
    # Raw string categorical feature directly mirroring string target ("yes"/"no")
    df["raw_leaky_str"] = np.where(df["label"] == "yes", "approved_flag", "denied_flag")
    df.loc[0, "raw_leaky_str"] = np.nan  # Ensure imputer inside Pipeline handles NaN
    # Boolean categorical feature to verify bool -> object handling
    df["bool_feat"] = [True, False] * (len(df) // 2)

    profile = profile_dataframe(df, target_col="label")
    result = audit_leakage(df, profile)
    findings = {fl.feature: fl for fl in result.feature_leakages}

    assert findings["raw_leaky_str"].metric_name == "cv_roc_auc"
    assert findings["raw_leaky_str"].score >= 0.95
    assert findings["raw_leaky_str"].secondary_metric_name == "normalized_mi"
    assert findings["raw_leaky_str"].secondary_score is not None
    assert findings["raw_leaky_str"].secondary_score >= 0.75
    assert findings["raw_leaky_str"].severity == "CRITICAL"
    assert findings["feature_cat"].severity == "PASS"
    assert findings["bool_feat"].severity == "PASS"
    assert result.severity == "CRITICAL"


def test_preprocessing_contrast_demo_classification_and_regression(
    clean_binary_df: pd.DataFrame,
    clean_regression_df: pd.DataFrame,
) -> None:
    # Binary classification with missing values -> returns ROC-AUC contrast
    df_clf = clean_binary_df.copy()
    df_clf.loc[:15, "num_a"] = np.nan
    profile_clf = profile_dataframe(df_clf, target_col="target")
    contrast_clf = run_preprocessing_contrast_demo(df_clf, profile_clf, random_state=42)

    assert contrast_clf is not None
    assert contrast_clf.metric_name == "ROC-AUC"
    assert 0.0 <= contrast_clf.leaky_score <= 1.0
    assert 0.0 <= contrast_clf.clean_score <= 1.0
    assert contrast_clf.delta == pytest.approx(
        contrast_clf.leaky_score - contrast_clf.clean_score
    )
    assert "80/20" in contrast_clf.notes

    # Regression with missing values -> returns RMSE contrast
    df_reg = clean_regression_df.copy()
    df_reg.loc[:15, "num_a"] = np.nan
    profile_reg = profile_dataframe(df_reg, target_col="target")
    contrast_reg = run_preprocessing_contrast_demo(df_reg, profile_reg, random_state=42)

    assert contrast_reg is not None
    assert contrast_reg.metric_name == "RMSE"
    assert contrast_reg.leaky_score >= 0.0
    assert contrast_reg.clean_score >= 0.0
    assert contrast_reg.delta == pytest.approx(
        contrast_reg.leaky_score - contrast_reg.clean_score
    )

    # Categorical-only dataset -> preprocessing contrast returns None
    df_cat_only = clean_binary_df[["cat_a", "target"]].copy()
    profile_cat = profile_dataframe(df_cat_only, target_col="target")
    assert run_preprocessing_contrast_demo(df_cat_only, profile_cat) is None


def test_edge_cases_constant_all_null_and_empty_features(
    clean_binary_df: pd.DataFrame,
) -> None:
    df = clean_binary_df.copy()
    df["const_num"] = 42.0
    df["all_null_num"] = np.nan
    df["const_cat"] = "only_val"
    df["all_null_cat"] = pd.Series([pd.NA] * len(df), dtype="string")

    profile = profile_dataframe(df, target_col="target")
    result = audit_leakage(df, profile)
    findings = {fl.feature: fl for fl in result.feature_leakages}

    for col in ("const_num", "all_null_num", "const_cat", "all_null_cat"):
        assert findings[col].severity == "PASS"
        assert not np.isnan(findings[col].score)
        assert findings[col].secondary_score == pytest.approx(0.0)

    assert detect_exact_duplicates(df, []) == (0, 0.0)

    with pytest.raises(ValueError, match="not found"):
        audit_leakage(df.drop(columns=["target"]), profile)


def test_mandatory_synthetic_leaky_dataset(
    synthetic_leaky_binary_df: pd.DataFrame,
) -> None:
    """Mandatory Synthetic Leaky Dataset Test (PLAN.md Section 5).

    200 rows, seed 42, noisy target copy (y + rng.normal(0, 0.05)),
    15% exact duplicated rows, and jittered near-duplicates.
    """
    assert len(synthetic_leaky_binary_df) == 200

    profile = profile_dataframe(synthetic_leaky_binary_df, target_col="target")
    result = audit_leakage(synthetic_leaky_binary_df, profile)
    repeat = audit_leakage(synthetic_leaky_binary_df, profile)

    # Strict determinism
    assert result == repeat

    # Overall leakage severity must be CRITICAL
    assert result.severity == "CRITICAL"

    # Exact duplicates: 15% (30/200) -> CRITICAL
    assert result.exact_duplicate_rows == 30
    assert result.exact_duplicate_pct == pytest.approx(15.0)
    assert duplicate_severity(result.exact_duplicate_pct) == "CRITICAL"

    # Near duplicates on deduplicated rows -> CRITICAL (exact 16 injected pairs / 32 rows)
    assert result.near_duplicate_pairs == 16
    assert result.near_duplicate_rows == 32
    assert result.near_duplicate_pct == pytest.approx(32 / 170 * 100.0)
    assert duplicate_severity(result.near_duplicate_pct) == "CRITICAL"

    # Noisy target copy feature -> CRITICAL with ROC-AUC >= 0.95
    findings = {fl.feature: fl for fl in result.feature_leakages}
    leaky_finding = findings["leaky_target_copy"]
    assert leaky_finding.severity == "CRITICAL"
    assert leaky_finding.score >= 0.95
    assert leaky_finding.secondary_score is not None
    assert leaky_finding.secondary_score >= 0.75

    # Clean features must remain PASS
    for clean_col in ("num_a", "num_b", "num_c", "num_d", "cat_a"):
        assert findings[clean_col].severity == "PASS"

    # Preprocessing contrast demo must return both leaky and clean scores
    assert result.preprocessing_contrast is not None
    assert result.preprocessing_contrast.metric_name == "ROC-AUC"
    assert result.preprocessing_contrast.delta == pytest.approx(
        result.preprocessing_contrast.leaky_score
        - result.preprocessing_contrast.clean_score
    )
