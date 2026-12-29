"""Input loading, fail-fast validation, task detection, and dataset profiling."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ml_leakage_auditor.schemas import ColumnProfile, ProfileResult, Severity, TaskType

MIN_ROWS = 10
MIN_CLASS_COUNT = 5
MISSING_WARNING_PCT = 5.0
HIGH_MISSING_PCT = 30.0
NEAR_CONSTANT_THRESHOLD = 0.98
ID_UNIQUE_RATIO_THRESHOLD = 0.95
ID_INT_MIN_UNIQUE = 20
IMBALANCE_WARNING_RATIO = 4.0
IMBALANCE_SEVERE_RATIO = 10.0

_ID_NAME_PATTERN = re.compile(r"(?i)(^id$|_id$|^uuid$|^guid$)")


def load_csv(dataset_path: str | Path) -> pd.DataFrame:
    """Load a tabular CSV file, raising ValueError on missing or unreadable files."""
    path = Path(dataset_path)
    if not path.exists():
        raise ValueError(f"CSV file not found: {path}")
    if not path.is_file():
        raise ValueError(f"CSV path is not a file: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file '{path}': {exc}") from exc

    if df.shape[1] == 0:
        raise ValueError(f"CSV file '{path}' contains no columns.")
    return df


def _is_numeric_non_bool(series: pd.Series) -> bool:
    """Return True when series has a numeric dtype other than boolean."""
    dtype = series.dtype
    return bool(
        pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
    )


def _is_string_or_categorical(series: pd.Series) -> bool:
    """Return True when series has object, string, or categorical dtype."""
    dtype = series.dtype
    return bool(
        isinstance(dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
    )


def _is_integer_non_bool(series: pd.Series) -> bool:
    """Return True when series has an integer dtype other than boolean."""
    dtype = series.dtype
    return bool(
        pd.api.types.is_integer_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
    )


def _sorted_unique_values(series: pd.Series) -> list[object]:
    """Return non-null unique values in deterministic sorted order."""
    unique_vals = list(pd.unique(series.dropna()))
    try:
        return sorted(unique_vals)
    except TypeError:
        return sorted(unique_vals, key=str)


def detect_task_type(target: pd.Series) -> TaskType:
    """Validate a target series and auto-detect binary classification vs. regression."""
    if target.isna().any():
        raise ValueError(
            f"Target column '{target.name}' contains missing (NaN) values."
        )

    n_unique = int(target.nunique(dropna=True))
    if n_unique < 2:
        raise ValueError(
            f"Target column '{target.name}' must have at least 2 unique values "
            f"(got {n_unique})."
        )

    if n_unique == 2:
        return "binary_classification"

    if _is_numeric_non_bool(target):
        return "regression"

    raise ValueError(
        f"Target column '{target.name}' is non-numeric with {n_unique} unique values; "
        "multiclass classification is out of scope."
    )


def encode_binary_target(target: pd.Series) -> tuple[pd.Series, dict[object, int]]:
    """Deterministically map a 2-class target to {0, 1} in sorted label order."""
    task_type = detect_task_type(target)
    if task_type != "binary_classification":
        raise ValueError(
            f"Cannot binary-encode target '{target.name}' with detected task type "
            f"'{task_type}'."
        )

    ordered_labels = _sorted_unique_values(target)
    mapping = {ordered_labels[0]: 0, ordered_labels[1]: 1}
    encoded = target.map(mapping).astype("int64")
    return encoded, mapping


def _profile_column(series: pd.Series, *, is_target: bool = False) -> ColumnProfile:
    """Compute statistical summary and quality flags for a single column."""
    name = str(series.name)
    missing_pct = float(series.isna().mean() * 100.0)
    non_null = series.dropna()
    n_non_null = len(non_null)
    n_unique = int(non_null.nunique())
    unique_ratio = float(n_unique / n_non_null) if n_non_null > 0 else 0.0
    top_value_pct = (
        float(non_null.value_counts(normalize=True).iloc[0]) if n_non_null > 0 else 0.0
    )

    if is_target:
        is_constant = False
        is_near_constant = False
        is_likely_id = False
    else:
        is_constant = n_unique <= 1
        is_near_constant = n_unique > 1 and top_value_pct >= NEAR_CONSTANT_THRESHOLD

        name_matches_id = bool(_ID_NAME_PATTERN.search(name))
        high_unique_id = (
            n_non_null > 0
            and n_unique > 1
            and unique_ratio >= ID_UNIQUE_RATIO_THRESHOLD
            and (
                _is_string_or_categorical(series)
                or (_is_integer_non_bool(series) and n_unique >= ID_INT_MIN_UNIQUE)
            )
        )
        is_likely_id = name_matches_id or high_unique_id

    return ColumnProfile(
        name=name,
        dtype=str(series.dtype),
        missing_pct=missing_pct,
        n_unique=n_unique,
        unique_ratio=unique_ratio,
        top_value_pct=top_value_pct,
        is_constant=is_constant,
        is_near_constant=is_near_constant,
        is_likely_id=is_likely_id,
    )


def profile_dataframe(
    df: pd.DataFrame,
    target_col: str,
    dataset_path: str = "<in-memory>",
) -> ProfileResult:
    """Validate and profile a DataFrame and its target column.

    All data-quality flags in ProfileResult are capped at WARNING severity.
    """
    n_rows, n_cols = df.shape
    if n_rows < MIN_ROWS:
        raise ValueError(
            f"Dataset must have at least {MIN_ROWS} rows (got {n_rows})."
        )

    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found in dataset columns: "
            f"{list(df.columns)}."
        )

    target = df[target_col]
    task_type = detect_task_type(target)

    class_counts: list[tuple[str, int]] | None = None
    imbalance_ratio: float | None = None
    if task_type == "binary_classification":
        ordered_labels = _sorted_unique_values(target)
        value_counts = target.value_counts()
        class_counts = [(str(label), int(value_counts[label])) for label in ordered_labels]
        counts = [count for _, count in class_counts]
        minority_count = min(counts)
        majority_count = max(counts)
        if minority_count < MIN_CLASS_COUNT:
            raise ValueError(
                f"Minority class in target column '{target_col}' has {minority_count} "
                f"rows; at least {MIN_CLASS_COUNT} rows are required for 5-fold "
                "stratified CV."
            )
        imbalance_ratio = float(majority_count / minority_count)

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    column_profiles: list[ColumnProfile] = []
    high_missing_cols: list[str] = []
    constant_cols: list[str] = []
    near_constant_cols: list[str] = []
    likely_id_cols: list[str] = []

    has_warning = False

    for col in df.columns:
        col_name = str(col)
        series = df[col]
        is_target = col == target_col
        col_profile = _profile_column(series, is_target=is_target)
        column_profiles.append(col_profile)

        if is_target:
            continue

        if _is_numeric_non_bool(series):
            numeric_cols.append(col_name)
        else:
            categorical_cols.append(col_name)

        if col_profile.missing_pct >= MISSING_WARNING_PCT:
            has_warning = True
        if col_profile.missing_pct >= HIGH_MISSING_PCT:
            high_missing_cols.append(col_name)
        if col_profile.is_constant:
            constant_cols.append(col_name)
            has_warning = True
        if col_profile.is_near_constant:
            near_constant_cols.append(col_name)
            has_warning = True
        if col_profile.is_likely_id:
            likely_id_cols.append(col_name)
            has_warning = True

    if imbalance_ratio is not None and imbalance_ratio >= IMBALANCE_WARNING_RATIO:
        has_warning = True

    # Severity policy: profiler data-quality flags are strictly capped at WARNING.
    severity: Severity = "WARNING" if has_warning else "PASS"

    return ProfileResult(
        dataset_path=str(dataset_path),
        n_rows=int(n_rows),
        n_cols=int(n_cols),
        target_col=target_col,
        task_type=task_type,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        column_profiles=column_profiles,
        high_missing_cols=high_missing_cols,
        constant_cols=constant_cols,
        near_constant_cols=near_constant_cols,
        likely_id_cols=likely_id_cols,
        class_counts=class_counts,
        imbalance_ratio=imbalance_ratio,
        severity=severity,
    )


def profile_csv(
    dataset_path: str | Path,
    target_col: str,
) -> tuple[pd.DataFrame, ProfileResult]:
    """Load a CSV file and profile it, returning (dataframe, profile_result)."""
    path = Path(dataset_path)
    df = load_csv(path)
    profile = profile_dataframe(df, target_col=target_col, dataset_path=str(path))
    return df, profile
