"""Unit tests for leak-free cross-validation baseline evaluation."""

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold, StratifiedKFold

from ml_leakage_auditor.evaluator import (
    build_preprocessor,
    evaluate_baselines,
)
from ml_leakage_auditor.profiler import profile_dataframe
from ml_leakage_auditor.schemas import EvalResult


def test_binary_classification_metrics_and_ranges(
    clean_binary_df: pd.DataFrame,
) -> None:
    profile = profile_dataframe(clean_binary_df, target_col="target")
    result = evaluate_baselines(clean_binary_df, profile)

    assert isinstance(result, EvalResult)
    assert result.task_type == "binary_classification"
    assert result.cv_strategy == "StratifiedKFold"
    assert result.n_splits == 5
    assert result.random_state == 42
    assert result.excluded_cols == []
    assert result.severity == "PASS"

    model_names = [m.model_name for m in result.models]
    assert model_names == ["RandomForestClassifier", "XGBClassifier"]

    for model_eval in result.models:
        assert model_eval.n_splits == 5
        metric_map = {m.name: m for m in model_eval.metrics}
        assert list(metric_map.keys()) == ["ROC-AUC", "PR-AUC", "Macro-F1"]

        for name in ("ROC-AUC", "PR-AUC", "Macro-F1"):
            summary = metric_map[name]
            assert math.isfinite(summary.mean)
            assert math.isfinite(summary.std)
            assert 0.0 <= summary.mean <= 1.0
            assert summary.std >= 0.0


def test_binary_classification_with_string_labels(
    string_binary_df: pd.DataFrame,
) -> None:
    profile = profile_dataframe(string_binary_df, target_col="label")
    result = evaluate_baselines(string_binary_df, profile)

    assert result.task_type == "binary_classification"
    assert len(result.models) == 2
    for model_eval in result.models:
        assert [m.name for m in model_eval.metrics] == [
            "ROC-AUC",
            "PR-AUC",
            "Macro-F1",
        ]
        for metric in model_eval.metrics:
            assert 0.0 <= metric.mean <= 1.0


def test_regression_metrics_and_positive_error_ranges(
    clean_regression_df: pd.DataFrame,
) -> None:
    profile = profile_dataframe(clean_regression_df, target_col="target")
    result = evaluate_baselines(clean_regression_df, profile)

    assert isinstance(result, EvalResult)
    assert result.task_type == "regression"
    assert result.cv_strategy == "KFold"
    assert result.n_splits == 5
    assert result.random_state == 42
    assert result.excluded_cols == []
    assert result.severity == "PASS"

    model_names = [m.model_name for m in result.models]
    assert model_names == ["RandomForestRegressor", "XGBRegressor"]

    for model_eval in result.models:
        assert model_eval.n_splits == 5
        metric_map = {m.name: m for m in model_eval.metrics}
        assert list(metric_map.keys()) == ["RMSE", "MAE", "R²"]

        rmse = metric_map["RMSE"]
        mae = metric_map["MAE"]
        r2 = metric_map["R²"]

        assert math.isfinite(rmse.mean) and rmse.mean > 0.0
        assert math.isfinite(rmse.std) and rmse.std >= 0.0
        assert math.isfinite(mae.mean) and mae.mean > 0.0
        assert math.isfinite(mae.std) and mae.std >= 0.0
        assert rmse.mean >= mae.mean - 1e-12
        # Clean synthetic regression has strong linear signal: R² should be clearly positive
        assert math.isfinite(r2.mean) and 0.5 < r2.mean <= 1.0
        assert math.isfinite(r2.std) and r2.std >= 0.0


def test_mixed_types_missing_values_and_unseen_validation_category_classification() -> (
    None
):
    rng = np.random.default_rng(42)
    n = 100
    target = rng.permutation(np.array([0] * 50 + [1] * 50, dtype="int64"))
    num_signal = target * 1.5 + rng.normal(0.0, 1.0, size=n)
    num_signal[:12] = np.nan

    cat_vals = list(rng.choice(["alpha", "beta", "gamma"], size=n))
    cat_vals[3] = None
    cat_vals[17] = None
    # Single occurrence guarantees one validation fold sees an unseen category
    cat_vals[42] = "unseen_val_only_category"

    df = pd.DataFrame(
        {
            "num_signal": num_signal,
            "num_aux": rng.uniform(-5.0, 5.0, size=n),
            "cat_col": cat_vals,
            "bool_col": rng.choice([True, False], size=n),
            "target": target,
        }
    )

    # Confirm the unseen category genuinely appears only in a validation fold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    saw_unseen_only_in_val = False
    for train_idx, val_idx in skf.split(df, target):
        train_cats = set(df.iloc[train_idx]["cat_col"].dropna())
        val_cats = set(df.iloc[val_idx]["cat_col"].dropna())
        if (
            "unseen_val_only_category" in val_cats
            and "unseen_val_only_category" not in train_cats
        ):
            saw_unseen_only_in_val = True
    assert saw_unseen_only_in_val

    profile = profile_dataframe(df, target_col="target")
    result = evaluate_baselines(df, profile)

    assert len(result.models) == 2
    for model_eval in result.models:
        for metric in model_eval.metrics:
            assert math.isfinite(metric.mean)
            assert math.isfinite(metric.std)
            assert 0.0 <= metric.mean <= 1.0


def test_mixed_types_missing_values_and_unseen_validation_category_regression() -> None:
    rng = np.random.default_rng(42)
    n = 100
    x1 = rng.normal(0.0, 2.0, size=n)
    x1_missing = x1.copy()
    x1_missing[:10] = np.nan

    cat_vals = list(rng.choice(["red", "green", "blue"], size=n))
    cat_vals[5] = None
    cat_vals[25] = "singleton_val_only"

    target = 3.0 * x1 + rng.normal(0.0, 0.5, size=n)
    df = pd.DataFrame(
        {
            "x1": x1_missing,
            "cat_color": cat_vals,
            "target": target,
        }
    )

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    saw_unseen_only_in_val = False
    for train_idx, val_idx in kf.split(df):
        train_cats = set(df.iloc[train_idx]["cat_color"].dropna())
        val_cats = set(df.iloc[val_idx]["cat_color"].dropna())
        if "singleton_val_only" in val_cats and "singleton_val_only" not in train_cats:
            saw_unseen_only_in_val = True
    assert saw_unseen_only_in_val

    profile = profile_dataframe(df, target_col="target")
    result = evaluate_baselines(df, profile)

    assert result.task_type == "regression"
    for model_eval in result.models:
        metric_map = {m.name: m for m in model_eval.metrics}
        assert metric_map["RMSE"].mean > 0.0
        assert metric_map["MAE"].mean > 0.0
        assert math.isfinite(metric_map["R²"].mean)


def test_excludes_likely_id_and_constant_columns(
    edge_case_quality_df: pd.DataFrame,
) -> None:
    profile = profile_dataframe(edge_case_quality_df, target_col="target")
    result = evaluate_baselines(edge_case_quality_df, profile)

    expected_excluded = {
        "const_col",
        "all_null_col",
        "str_id_col",
        "int_id_col",
        "customer_id",
    }
    assert set(result.excluded_cols) == expected_excluded
    # No duplicates in excluded_cols
    assert len(result.excluded_cols) == len(set(result.excluded_cols))
    # Preserves column order from DataFrame
    assert result.excluded_cols == [
        col for col in edge_case_quality_df.columns if col in expected_excluded
    ]
    assert len(result.models) == 2
    for model_eval in result.models:
        for metric in model_eval.metrics:
            assert math.isfinite(metric.mean)
            assert math.isfinite(metric.std)


def test_excluded_id_column_cannot_leak_into_baseline_score() -> None:
    """An ID column that perfectly encodes the target must be excluded from evaluation."""
    rng = np.random.default_rng(42)
    n = 100
    target = rng.permutation(np.array([0] * 50 + [1] * 50, dtype="int64"))
    # Encode target directly inside a likely ID column
    leaky_id = [f"{t}_rec_{i:04d}" for i, t in enumerate(target)]
    df = pd.DataFrame(
        {
            "record_id": leaky_id,
            "const_flag": [1] * n,
            "noise_num": rng.normal(0.0, 1.0, size=n),
            "target": target,
        }
    )

    profile = profile_dataframe(df, target_col="target")
    assert "record_id" in profile.likely_id_cols
    assert "const_flag" in profile.constant_cols

    result = evaluate_baselines(df, profile)
    assert result.excluded_cols == ["record_id", "const_flag"]
    for model_eval in result.models:
        roc_auc = next(m.mean for m in model_eval.metrics if m.name == "ROC-AUC")
        # Pure noise feature should stay well below leakage levels
        assert roc_auc < 0.75


def test_fail_fast_when_zero_usable_features_remain() -> None:
    n = 40
    df = pd.DataFrame(
        {
            "user_id": np.arange(n, dtype="int64"),
            "const_num": [7] * n,
            "all_null": [np.nan] * n,
            "target": [0, 1] * (n // 2),
        }
    )
    profile = profile_dataframe(df, target_col="target")

    with pytest.raises(ValueError, match="No usable feature columns remain"):
        evaluate_baselines(df, profile)


def test_fail_fast_on_missing_target_or_invalid_splits(
    clean_binary_df: pd.DataFrame,
) -> None:
    profile = profile_dataframe(clean_binary_df, target_col="target")

    with pytest.raises(ValueError, match="not found"):
        evaluate_baselines(clean_binary_df.drop(columns=["target"]), profile)

    with pytest.raises(ValueError, match="at least 2"):
        evaluate_baselines(clean_binary_df, profile, n_splits=1)

    with pytest.raises(ValueError, match="zero numeric and zero categorical"):
        build_preprocessor([], [])


def test_numeric_only_and_categorical_only_datasets() -> None:
    rng = np.random.default_rng(42)
    n = 60
    target = rng.permutation(np.array([0] * 30 + [1] * 30, dtype="int64"))

    num_only_df = pd.DataFrame(
        {
            "f1": rng.normal(0.0, 1.0, size=n),
            "f2": rng.uniform(0.0, 10.0, size=n),
            "target": target,
        }
    )
    num_profile = profile_dataframe(num_only_df, target_col="target")
    num_res = evaluate_baselines(num_only_df, num_profile)
    assert len(num_res.models) == 2

    cat_only_df = pd.DataFrame(
        {
            "c1": rng.choice(["a", "b", "c"], size=n),
            "c2": rng.choice(["x", "y"], size=n),
            "target": target,
        }
    )
    cat_profile = profile_dataframe(cat_only_df, target_col="target")
    cat_res = evaluate_baselines(cat_only_df, cat_profile)
    assert len(cat_res.models) == 2


def test_strict_determinism_binary_and_regression(
    clean_binary_df: pd.DataFrame,
    clean_regression_df: pd.DataFrame,
) -> None:
    clf_profile = profile_dataframe(clean_binary_df, target_col="target")
    clf_run_1 = evaluate_baselines(clean_binary_df, clf_profile)
    clf_run_2 = evaluate_baselines(clean_binary_df, clf_profile)
    assert clf_run_1 == clf_run_2

    reg_profile = profile_dataframe(clean_regression_df, target_col="target")
    reg_run_1 = evaluate_baselines(clean_regression_df, reg_profile)
    reg_run_2 = evaluate_baselines(clean_regression_df, reg_profile)
    assert reg_run_1 == reg_run_2
