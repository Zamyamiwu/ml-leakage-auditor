"""Unit tests for schemas, package version, and dataset/target profiling."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_leakage_auditor import __version__
from ml_leakage_auditor.profiler import (
    detect_task_type,
    encode_binary_target,
    load_csv,
    profile_csv,
    profile_dataframe,
)


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_clean_binary_profile_passes(clean_binary_df: pd.DataFrame) -> None:
    result = profile_dataframe(clean_binary_df, target_col="target")

    assert result.n_rows == 100
    assert result.n_cols == 4
    assert result.target_col == "target"
    assert result.task_type == "binary_classification"
    assert result.numeric_cols == ["num_a", "num_b"]
    assert result.categorical_cols == ["cat_a"]
    assert len(result.column_profiles) == 4
    assert result.high_missing_cols == []
    assert result.constant_cols == []
    assert result.near_constant_cols == []
    assert result.likely_id_cols == []
    assert result.class_counts == [("0", 50), ("1", 50)]
    assert result.imbalance_ratio == pytest.approx(1.0)
    assert result.severity == "PASS"


def test_clean_regression_profile_passes(clean_regression_df: pd.DataFrame) -> None:
    result = profile_dataframe(clean_regression_df, target_col="target")

    assert result.n_rows == 100
    assert result.n_cols == 4
    assert result.task_type == "regression"
    assert result.numeric_cols == ["num_a", "num_b"]
    assert result.categorical_cols == ["cat_a"]
    assert result.class_counts is None
    assert result.imbalance_ratio is None
    assert result.high_missing_cols == []
    assert result.constant_cols == []
    assert result.near_constant_cols == []
    assert result.likely_id_cols == []
    assert result.severity == "PASS"


def test_task_auto_detection_and_deterministic_binary_mapping(
    string_binary_df: pd.DataFrame,
) -> None:
    profile = profile_dataframe(string_binary_df, target_col="label")
    assert profile.task_type == "binary_classification"
    assert profile.class_counts == [("no", 30), ("yes", 30)]

    encoded, mapping = encode_binary_target(string_binary_df["label"])
    assert mapping == {"no": 0, "yes": 1}
    assert set(encoded.unique()) == {0, 1}
    assert (encoded == 0).sum() == 30
    assert (encoded == 1).sum() == 30

    # Boolean 2-class target -> binary_classification, False -> 0, True -> 1
    bool_target = pd.Series([True, False] * 10, name="flag")
    assert detect_task_type(bool_target) == "binary_classification"
    bool_encoded, bool_map = encode_binary_target(bool_target)
    assert bool_map == {False: 0, True: 1}
    assert list(bool_encoded[:2]) == [1, 0]

    # Numeric 2-class target -> binary_classification, sorted order
    num_binary = pd.Series([20, 10] * 10, name="score")
    assert detect_task_type(num_binary) == "binary_classification"
    _, num_map = encode_binary_target(num_binary)
    assert num_map == {10: 0, 20: 1}

    # Numeric integer target with > 2 unique values -> regression
    int_reg = pd.Series(list(range(20)), name="count")
    assert detect_task_type(int_reg) == "regression"
    with pytest.raises(ValueError, match="Cannot binary-encode"):
        encode_binary_target(int_reg)


@pytest.mark.parametrize(
    ("missing_count", "expected_severity", "in_high_missing"),
    [
        (4, "PASS", False),  # 4.0% < 5.0%
        (5, "WARNING", False),  # 5.0% == warning threshold
        (29, "WARNING", False),  # 29.0% < 30.0%
        (30, "WARNING", True),  # 30.0% == high-missing threshold, capped at WARNING
        (90, "WARNING", True),  # 90.0% still capped at WARNING (never CRITICAL)
    ],
)
def test_missingness_thresholds_and_warning_cap(
    clean_binary_df: pd.DataFrame,
    missing_count: int,
    expected_severity: str,
    in_high_missing: bool,
) -> None:
    df = clean_binary_df.copy()
    df.loc[: missing_count - 1, "num_a"] = np.nan

    result = profile_dataframe(df, target_col="target")
    col_map = {cp.name: cp for cp in result.column_profiles}

    assert col_map["num_a"].missing_pct == pytest.approx(float(missing_count))
    assert result.severity == expected_severity
    assert result.severity != "CRITICAL"
    assert ("num_a" in result.high_missing_cols) is in_high_missing


def test_constant_and_near_constant_thresholds(clean_binary_df: pd.DataFrame) -> None:
    # Constant single value (n_unique == 1)
    df_const = clean_binary_df.copy()
    df_const["const_feature"] = 7
    res_const = profile_dataframe(df_const, target_col="target")
    assert res_const.constant_cols == ["const_feature"]
    assert res_const.near_constant_cols == []
    assert res_const.severity == "WARNING"

    # All-null column (n_unique == 0)
    df_null = clean_binary_df.copy()
    df_null["empty_feature"] = np.nan
    res_null = profile_dataframe(df_null, target_col="target")
    assert res_null.constant_cols == ["empty_feature"]
    assert res_null.high_missing_cols == ["empty_feature"]
    assert res_null.near_constant_cols == []
    assert res_null.severity == "WARNING"

    # Near-constant at exact 0.98 boundary (98/100)
    df_near = clean_binary_df.copy()
    df_near["near_const"] = ["A"] * 98 + ["B"] * 2
    res_near = profile_dataframe(df_near, target_col="target")
    assert res_near.near_constant_cols == ["near_const"]
    assert res_near.constant_cols == []
    assert res_near.severity == "WARNING"

    # Below 0.98 boundary (97/100) -> PASS
    df_below = clean_binary_df.copy()
    df_below["almost_const"] = ["A"] * 97 + ["B"] * 3
    res_below = profile_dataframe(df_below, target_col="target")
    assert res_below.near_constant_cols == []
    assert res_below.severity == "PASS"

    # Single non-null string value among NaNs -> constant, NOT likely ID
    df_single = clean_binary_df.copy()
    vals: list[object] = [np.nan] * 99 + ["only_one"]
    df_single["sparse_text"] = vals
    res_single = profile_dataframe(df_single, target_col="target")
    assert "sparse_text" in res_single.constant_cols
    assert "sparse_text" not in res_single.likely_id_cols


def test_likely_id_detection_and_continuous_float_exclusion(
    clean_binary_df: pd.DataFrame,
) -> None:
    df = clean_binary_df.copy()
    n = len(df)
    rng = np.random.default_rng(42)

    # High-cardinality string, categorical, and int (>= 20 uniques) -> flagged
    df["str_token"] = [f"tok_{i}" for i in range(n)]
    df["cat_token"] = pd.Categorical([f"cat_{i}" for i in range(n)])
    df["seq_num"] = np.arange(n, dtype="int64")

    # Continuous float with unique_ratio == 1.0 -> NOT flagged
    df["measurement"] = rng.normal(0.0, 100.0, size=n)

    # Name-matched ID columns (case-insensitive) -> flagged even with low uniqueness
    df["id"] = [1, 2] * (n // 2)
    df["Customer_ID"] = [1, 2] * (n // 2)
    df["UUID"] = ["u1", "u2"] * (n // 2)
    df["guid"] = ["g1", "g2"] * (n // 2)

    # Non-ID names containing "id" substring -> NOT flagged
    df["valid"] = [0, 1] * (n // 2)
    df["width"] = rng.uniform(1.0, 10.0, size=n)
    df["id_score"] = rng.uniform(0.0, 1.0, size=n)

    # Exact 0.95 vs 0.94 unique_ratio boundary on string columns
    df["str_95"] = [f"v_{i}" for i in range(95)] + ["v_0"] * 5  # 0.95 -> flagged
    df["str_94"] = [f"v_{i}" for i in range(94)] + ["v_0"] * 6  # 0.94 -> not flagged

    result = profile_dataframe(df, target_col="target")

    expected_ids = {
        "str_token",
        "cat_token",
        "seq_num",
        "id",
        "Customer_ID",
        "UUID",
        "guid",
        "str_95",
    }
    assert set(result.likely_id_cols) == expected_ids
    assert "measurement" not in result.likely_id_cols
    assert "valid" not in result.likely_id_cols
    assert "width" not in result.likely_id_cols
    assert "id_score" not in result.likely_id_cols
    assert "str_94" not in result.likely_id_cols
    assert result.severity == "WARNING"


def test_integer_column_with_fewer_than_20_uniques_not_flagged_as_id() -> None:
    df = pd.DataFrame(
        {
            "small_int": np.arange(15, dtype="int64"),  # unique_ratio=1.0, n_unique=15 < 20
            "target": [0] * 8 + [1] * 7,
        }
    )
    result = profile_dataframe(df, target_col="target")
    assert result.likely_id_cols == []
    assert result.severity == "PASS"


def test_integer_regression_target_not_flagged_as_id() -> None:
    df = pd.DataFrame(
        {
            "feat": np.linspace(0.0, 1.0, 50),
            "price": np.arange(100, 150, dtype="int64"),
        }
    )
    result = profile_dataframe(df, target_col="price")
    assert result.task_type == "regression"
    assert result.likely_id_cols == []
    assert result.severity == "PASS"


@pytest.mark.parametrize(
    ("majority_n", "minority_n", "expected_ratio", "expected_severity"),
    [
        (75, 25, 3.0, "PASS"),  # < 4.0
        (80, 20, 4.0, "WARNING"),  # == 4.0 threshold
        (110, 10, 11.0, "WARNING"),  # >= 10.0 severe, still capped at WARNING
    ],
)
def test_target_imbalance_thresholds_and_warning_cap(
    majority_n: int,
    minority_n: int,
    expected_ratio: float,
    expected_severity: str,
) -> None:
    rng = np.random.default_rng(42)
    n = majority_n + minority_n
    df = pd.DataFrame(
        {
            "num_a": rng.normal(0.0, 1.0, size=n),
            "target": [0] * majority_n + [1] * minority_n,
        }
    )

    result = profile_dataframe(df, target_col="target")
    assert result.imbalance_ratio == pytest.approx(expected_ratio)
    assert result.severity == expected_severity
    assert result.severity != "CRITICAL"


def test_edge_case_quality_fixture_rolls_up_to_warning(
    edge_case_quality_df: pd.DataFrame,
) -> None:
    result = profile_dataframe(edge_case_quality_df, target_col="target")

    assert result.task_type == "binary_classification"
    assert set(result.high_missing_cols) == {"high_missing", "all_null_col"}
    assert set(result.constant_cols) == {"const_col", "all_null_col"}
    assert result.near_constant_cols == ["near_const_col"]
    assert set(result.likely_id_cols) == {"str_id_col", "int_id_col", "customer_id"}
    assert "continuous_float" not in result.likely_id_cols
    assert result.imbalance_ratio == pytest.approx(92 / 8)
    assert result.severity == "WARNING"


def test_load_and_profile_csv_happy_path(clean_binary_csv: Path) -> None:
    df, profile = profile_csv(clean_binary_csv, target_col="target")
    assert len(df) == 100
    assert profile.dataset_path == str(clean_binary_csv)
    assert profile.severity == "PASS"


def test_fail_fast_csv_errors(tmp_path: Path) -> None:
    # Missing CSV file
    with pytest.raises(ValueError, match="CSV file not found"):
        load_csv(tmp_path / "does_not_exist.csv")

    # Directory instead of file
    with pytest.raises(ValueError, match="not a file"):
        load_csv(tmp_path)

    # Empty / unreadable CSV file
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to read CSV"):
        load_csv(empty_csv)


def test_fail_fast_validation_errors(clean_binary_df: pd.DataFrame) -> None:
    # < 10 rows
    with pytest.raises(ValueError, match="at least 10 rows"):
        profile_dataframe(clean_binary_df.iloc[:9].copy(), target_col="target")

    # Missing target column
    with pytest.raises(ValueError, match="not found"):
        profile_dataframe(clean_binary_df, target_col="nonexistent")

    # NaN in target column
    df_nan_target = clean_binary_df.copy()
    df_nan_target.loc[0, "target"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        profile_dataframe(df_nan_target, target_col="target")

    # < 2 unique target values
    df_const_target = clean_binary_df.copy()
    df_const_target["target"] = 1
    with pytest.raises(ValueError, match="at least 2 unique values"):
        profile_dataframe(df_const_target, target_col="target")

    # Non-numeric target with > 2 unique values (multiclass string)
    df_multiclass = clean_binary_df.copy()
    df_multiclass["target"] = ["cat", "dog", "bird", "fish"] * 25
    with pytest.raises(ValueError, match="multiclass"):
        profile_dataframe(df_multiclass, target_col="target")

    # Non-numeric categorical target with > 2 unique values
    df_multiclass_cat = clean_binary_df.copy()
    df_multiclass_cat["target"] = pd.Categorical(["c1", "c2", "c3", "c4"] * 25)
    with pytest.raises(ValueError, match="multiclass"):
        profile_dataframe(df_multiclass_cat, target_col="target")

    # Minority class with < 5 rows (cannot stratify 5 folds)
    df_tiny_minority = clean_binary_df.copy()
    df_tiny_minority["target"] = [0] * 96 + [1] * 4
    with pytest.raises(ValueError, match="at least 5 rows"):
        profile_dataframe(df_tiny_minority, target_col="target")
