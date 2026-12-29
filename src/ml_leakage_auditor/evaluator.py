"""Leak-free cross-validation baseline evaluator (Random Forest & XGBoost)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from ml_leakage_auditor.profiler import encode_binary_target
from ml_leakage_auditor.schemas import (
    EvalResult,
    MetricSummary,
    ModelEvalResult,
    ProfileResult,
    Severity,
)

DEFAULT_RANDOM_STATE = 42
CV_N_SPLITS = 5
N_ESTIMATORS = 100

_CLASSIFICATION_METRICS: tuple[tuple[str, str, bool], ...] = (
    ("ROC-AUC", "roc_auc", False),
    ("PR-AUC", "average_precision", False),
    ("Macro-F1", "f1_macro", False),
)

_REGRESSION_METRICS: tuple[tuple[str, str, bool], ...] = (
    ("RMSE", "neg_root_mean_squared_error", True),
    ("MAE", "neg_mean_absolute_error", True),
    ("R²", "r2", False),
)


def _prepare_categorical_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Normalize string/category/bool columns to object dtype with np.nan for missing."""
    subset = df[cols]
    return subset.astype("object").where(subset.notna(), np.nan)


def _prepare_feature_frame(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> pd.DataFrame:
    """Build a statelessly dtype-normalized feature frame for ColumnTransformer."""
    parts: list[pd.DataFrame] = []
    if numeric_cols:
        parts.append(df[numeric_cols].astype("float64"))
    if categorical_cols:
        parts.append(_prepare_categorical_frame(df, categorical_cols))
    return pd.concat(parts, axis=1)


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for numeric and categorical features."""
    if not numeric_cols and not categorical_cols:
        raise ValueError(
            "Cannot build preprocessor with zero numeric and zero categorical columns."
        )

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(numeric_cols),
            )
        )

    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                list(categorical_cols),
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_baseline_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    estimator: BaseEstimator,
) -> Pipeline:
    """Wrap the leak-free ColumnTransformer and an estimator inside a Pipeline."""
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def evaluate_baselines(
    df: pd.DataFrame,
    profile: ProfileResult,
    *,
    n_splits: int = CV_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> EvalResult:
    """Evaluate leak-free 5-fold CV Random Forest and XGBoost baseline pipelines."""
    if profile.target_col not in df.columns:
        raise ValueError(
            f"Target column '{profile.target_col}' not found in dataset columns."
        )
    if n_splits < 2:
        raise ValueError(f"n_splits must be at least 2 (got {n_splits}).")
    if len(df) < n_splits:
        raise ValueError(
            f"Dataset has {len(df)} rows, which is fewer than n_splits={n_splits}."
        )

    excluded_set = set(profile.likely_id_cols) | set(profile.constant_cols)
    excluded_cols = [
        str(col)
        for col in df.columns
        if col != profile.target_col and col in excluded_set
    ]

    usable_numeric_cols = [
        col
        for col in profile.numeric_cols
        if col in df.columns and col != profile.target_col and col not in excluded_set
    ]
    usable_categorical_cols = [
        col
        for col in profile.categorical_cols
        if col in df.columns and col != profile.target_col and col not in excluded_set
    ]

    if not usable_numeric_cols and not usable_categorical_cols:
        raise ValueError(
            "No usable feature columns remain after excluding likely ID and "
            f"constant columns ({excluded_cols})."
        )

    x_frame = _prepare_feature_frame(
        df, usable_numeric_cols, usable_categorical_cols
    )

    if profile.task_type == "binary_classification":
        y_encoded, _ = encode_binary_target(df[profile.target_col])
        y: np.ndarray = y_encoded.to_numpy(dtype=int)
        cv: StratifiedKFold | KFold = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        )
        cv_strategy = "StratifiedKFold"
        metric_specs = _CLASSIFICATION_METRICS
        estimators: list[tuple[str, BaseEstimator]] = [
            (
                "RandomForestClassifier",
                RandomForestClassifier(
                    n_estimators=N_ESTIMATORS,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
            (
                "XGBClassifier",
                XGBClassifier(
                    n_estimators=N_ESTIMATORS,
                    random_state=random_state,
                    n_jobs=1,
                    eval_metric="logloss",
                ),
            ),
        ]
    else:
        y = df[profile.target_col].to_numpy(dtype=float)
        if np.isnan(y).any():
            raise ValueError(
                f"Target column '{profile.target_col}' contains missing (NaN) values."
            )
        cv = KFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        )
        cv_strategy = "KFold"
        metric_specs = _REGRESSION_METRICS
        estimators = [
            (
                "RandomForestRegressor",
                RandomForestRegressor(
                    n_estimators=N_ESTIMATORS,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
            (
                "XGBRegressor",
                XGBRegressor(
                    n_estimators=N_ESTIMATORS,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]

    scoring = {display_name: scorer for display_name, scorer, _ in metric_specs}
    model_results: list[ModelEvalResult] = []

    for model_name, estimator in estimators:
        pipeline = build_baseline_pipeline(
            usable_numeric_cols,
            usable_categorical_cols,
            estimator,
        )
        cv_output = cross_validate(
            pipeline,
            x_frame,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        metrics: list[MetricSummary] = []
        for display_name, _, negate in metric_specs:
            fold_scores = np.asarray(cv_output[f"test_{display_name}"], dtype=float)
            if negate:
                fold_scores = -fold_scores
            metrics.append(
                MetricSummary(
                    name=display_name,
                    mean=float(np.mean(fold_scores)),
                    std=float(np.std(fold_scores)),
                )
            )
        model_results.append(
            ModelEvalResult(
                model_name=model_name,
                metrics=metrics,
                n_splits=n_splits,
            )
        )

    severity: Severity = "PASS"
    return EvalResult(
        task_type=profile.task_type,
        cv_strategy=cv_strategy,
        n_splits=n_splits,
        random_state=random_state,
        excluded_cols=excluded_cols,
        models=model_results,
        severity=severity,
    )
