"""Deterministic (seed=42) pytest fixtures for ml-leakage-auditor."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def clean_binary_df() -> pd.DataFrame:
    """Clean, balanced binary classification dataset with no data-quality warnings."""
    rng = np.random.default_rng(42)
    n = 100
    target = rng.permutation(np.array([0] * 50 + [1] * 50, dtype="int64"))
    return pd.DataFrame(
        {
            "num_a": rng.normal(0.0, 1.0, size=n),
            "num_b": rng.uniform(10.0, 50.0, size=n),
            "cat_a": rng.choice(["low", "med", "high"], size=n),
            "target": target,
        }
    )


@pytest.fixture
def clean_regression_df() -> pd.DataFrame:
    """Clean continuous regression dataset with no data-quality warnings."""
    rng = np.random.default_rng(42)
    n = 100
    num_a = rng.normal(0.0, 1.0, size=n)
    num_b = rng.uniform(-5.0, 5.0, size=n)
    cat_a = rng.choice(["north", "south", "east", "west"], size=n)
    target = 2.5 * num_a - 1.2 * num_b + rng.normal(0.0, 0.5, size=n)
    return pd.DataFrame(
        {
            "num_a": num_a,
            "num_b": num_b,
            "cat_a": cat_a,
            "target": target,
        }
    )


@pytest.fixture
def string_binary_df() -> pd.DataFrame:
    """Clean binary classification dataset with string labels ('yes'/'no')."""
    rng = np.random.default_rng(42)
    n = 60
    labels = rng.permutation(np.array(["yes"] * 30 + ["no"] * 30))
    return pd.DataFrame(
        {
            "feature_num": rng.normal(5.0, 2.0, size=n),
            "feature_cat": rng.choice(["a", "b", "c"], size=n),
            "label": labels,
        }
    )


@pytest.fixture
def edge_case_quality_df() -> pd.DataFrame:
    """Dataset triggering every profiler WARNING heuristic while staying valid."""
    rng = np.random.default_rng(42)
    n = 100

    mod_missing = rng.normal(0.0, 1.0, size=n)
    mod_missing[:10] = np.nan  # 10.0% missing (>= 5.0%, < 30.0%)

    high_missing = rng.normal(0.0, 1.0, size=n)
    high_missing[:40] = np.nan  # 40.0% missing (>= 30.0%)

    near_const = ["common"] * 99 + ["rare"]  # top_value_pct = 0.99 >= 0.98

    # Severe imbalance: 92 vs 8 -> ratio 11.5 (>= 10.0, minority >= 5)
    target = rng.permutation(np.array([0] * 92 + [1] * 8, dtype="int64"))

    return pd.DataFrame(
        {
            "mod_missing": mod_missing,
            "high_missing": high_missing,
            "const_col": ["same"] * n,
            "all_null_col": [np.nan] * n,
            "near_const_col": near_const,
            "str_id_col": [f"rec_{i:04d}" for i in range(n)],
            "int_id_col": np.arange(1000, 1000 + n, dtype="int64"),
            "customer_id": rng.integers(1, 5, size=n),
            "continuous_float": rng.normal(100.0, 15.0, size=n),
            "target": target,
        }
    )


@pytest.fixture
def synthetic_leaky_binary_df() -> pd.DataFrame:
    """Mandatory deterministic synthetic leaky binary dataset (n=200, seed=42).

    Contains clean numeric/categorical features, a noisy target copy
    (`y + rng.normal(0, 0.05)`), 15% exact duplicated rows (30/200),
    and jittered near-duplicate rows (sigma=1e-3).
    """
    rng = np.random.default_rng(42)
    n_base = 154
    n_near = 16
    n_exact = 30  # 30 / 200 = 15.0% exact duplicated rows

    target_base = rng.permutation(
        np.array([0] * (n_base // 2) + [1] * (n_base - n_base // 2), dtype="int64")
    )
    base_df = pd.DataFrame(
        {
            "num_a": rng.normal(0.0, 1.0, size=n_base),
            "num_b": rng.uniform(10.0, 50.0, size=n_base),
            "num_c": rng.normal(5.0, 2.0, size=n_base),
            "num_d": rng.uniform(-10.0, 10.0, size=n_base),
            "cat_a": rng.choice(["low", "med", "high"], size=n_base),
            "leaky_target_copy": target_base + rng.normal(0.0, 0.05, size=n_base),
            "target": target_base,
        }
    )

    # Create jittered near-duplicates from the first n_near base rows
    near_df = base_df.iloc[:n_near].copy()
    for col in ("num_a", "num_b", "num_c", "num_d", "leaky_target_copy"):
        near_df[col] = near_df[col] + rng.normal(0.0, 1e-3, size=n_near)

    # Create 15% exact duplicate rows (30 of 200) from the first n_exact base rows
    exact_df = base_df.iloc[:n_exact].copy()

    combined = pd.concat([base_df, near_df, exact_df], ignore_index=True)
    return combined


@pytest.fixture
def clean_binary_csv(tmp_path: Path, clean_binary_df: pd.DataFrame) -> Path:
    """Write clean_binary_df to a temporary CSV file."""
    csv_path = tmp_path / "clean_binary.csv"
    clean_binary_df.to_csv(csv_path, index=False)
    return csv_path
