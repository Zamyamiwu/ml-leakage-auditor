"""Shared type aliases and dataclass interfaces for ml-leakage-auditor."""

from dataclasses import dataclass
from typing import Literal

TaskType = Literal["binary_classification", "regression"]
Severity = Literal["PASS", "WARNING", "CRITICAL"]


@dataclass
class ColumnProfile:
    """Statistical profile and data-quality flags for a single column."""

    name: str
    dtype: str
    missing_pct: float
    n_unique: int
    unique_ratio: float
    top_value_pct: float
    is_constant: bool
    is_near_constant: bool
    is_likely_id: bool


@dataclass
class FeatureLeakage:
    """Single-feature target leakage audit finding."""

    feature: str
    metric_name: str
    score: float
    secondary_metric_name: str | None
    secondary_score: float | None
    severity: Severity
    reason: str


@dataclass
class PreprocContrastResult:
    """Side-by-side leaky vs. clean preprocessing contrast demo result."""

    metric_name: str
    leaky_score: float
    clean_score: float
    delta: float
    notes: str


@dataclass
class MetricSummary:
    """Cross-validation summary statistics for one evaluation metric."""

    name: str
    mean: float
    std: float


@dataclass
class ModelEvalResult:
    """Cross-validation evaluation metrics for one baseline model."""

    model_name: str
    metrics: list[MetricSummary]
    n_splits: int


@dataclass
class AuditFinding:
    """Summary finding for a top-level audit check."""

    check: str
    severity: Severity
    summary: str


@dataclass
class ProfileResult:
    """Complete dataset and target profiling result."""

    dataset_path: str
    n_rows: int
    n_cols: int
    target_col: str
    task_type: TaskType
    numeric_cols: list[str]
    categorical_cols: list[str]
    column_profiles: list[ColumnProfile]
    high_missing_cols: list[str]
    constant_cols: list[str]
    near_constant_cols: list[str]
    likely_id_cols: list[str]
    class_counts: list[tuple[str, int]] | None
    imbalance_ratio: float | None
    severity: Severity


@dataclass
class LeakageResult:
    """Complete duplicate, feature leakage, and preprocessing contrast audit result."""

    exact_duplicate_rows: int
    exact_duplicate_pct: float
    near_duplicate_pairs: int
    near_duplicate_rows: int
    near_duplicate_pct: float
    near_duplicate_method: str
    feature_leakages: list[FeatureLeakage]
    preprocessing_contrast: PreprocContrastResult | None
    severity: Severity


@dataclass
class EvalResult:
    """Leak-free cross-validation baseline evaluation result."""

    task_type: TaskType
    cv_strategy: str
    n_splits: int
    random_state: int
    excluded_cols: list[str]
    models: list[ModelEvalResult]
    severity: Severity


@dataclass
class AuditReport:
    """Top-level aggregated audit report across all stages."""

    overall_severity: Severity
    findings: list[AuditFinding]
    profile: ProfileResult
    leakage: LeakageResult
    evaluation: EvalResult
