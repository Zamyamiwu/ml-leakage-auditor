"""Exact/near duplicate detection, single-feature target leakage, and preproc contrast demo."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ml_leakage_auditor.profiler import encode_binary_target
from ml_leakage_auditor.schemas import (
    FeatureLeakage,
    LeakageResult,
    PreprocContrastResult,
    ProfileResult,
    Severity,
    TaskType,
)

DEFAULT_RANDOM_STATE = 42

DUPLICATE_WARNING_PCT = 1.0
DUPLICATE_CRITICAL_PCT = 5.0

NEAR_DUP_MAX_ROWS = 5000
NEAR_DUP_MAX_CAT_UNIQUES = 20
NEAR_DUP_RADIUS_SCALE = 0.05

REG_LEAKAGE_WARNING = 0.85
REG_LEAKAGE_CRITICAL = 0.95

CLF_AUC_WARNING = 0.85
CLF_AUC_CRITICAL = 0.95
CLF_NMI_WARNING = 0.50
CLF_NMI_CRITICAL = 0.75

CV_N_SPLITS = 5

_SEVERITY_RANK: dict[Severity, int] = {
    "PASS": 0,
    "WARNING": 1,
    "CRITICAL": 2,
}


def _max_severity(*severities: Severity) -> Severity:
    """Return the highest severity among the provided values."""
    if not severities:
        return "PASS"
    return max(severities, key=lambda sev: _SEVERITY_RANK[sev])


def duplicate_severity(duplicate_pct: float) -> Severity:
    """Map an exact or near duplicate percentage to PASS / WARNING / CRITICAL."""
    if duplicate_pct >= DUPLICATE_CRITICAL_PCT:
        return "CRITICAL"
    if duplicate_pct >= DUPLICATE_WARNING_PCT:
        return "WARNING"
    return "PASS"


def _prepare_categorical_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Normalize string/category/bool columns to object dtype with np.nan for missing."""
    subset = df[cols]
    return subset.astype("object").where(subset.notna(), np.nan)


def _binary_entropy(y_vals: np.ndarray) -> float:
    """Compute Shannon entropy H(y) in nats (matching scikit-learn MI units)."""
    _, counts = np.unique(y_vals, return_counts=True)
    if len(counts) < 2:
        return 0.0
    probs = counts / counts.sum()
    return float(-np.sum(probs * np.log(probs)))


def detect_exact_duplicates(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[int, float]:
    """Count exact duplicate rows on feature columns (excluding target and IDs)."""
    n_rows = len(df)
    if n_rows == 0 or not feature_cols:
        return 0, 0.0

    dup_count = int(df.duplicated(subset=feature_cols, keep="first").sum())
    dup_pct = float(dup_count / n_rows * 100.0)
    return dup_count, dup_pct


def detect_near_duplicates(
    df: pd.DataFrame,
    profile: ProfileResult,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[int, int, float, str]:
    """Detect deterministic near-duplicate rows on deduplicated non-ID features."""
    id_set = set(profile.likely_id_cols)
    feature_cols = [
        col for col in df.columns if col != profile.target_col and col not in id_set
    ]
    if not feature_cols:
        return 0, 0, 0.0, "Skipped (no non-ID feature columns)"

    dedup_df = df[feature_cols].drop_duplicates(keep="first")
    n_dedup = len(dedup_df)
    if n_dedup < 2:
        return 0, 0, 0.0, f"Skipped (only {n_dedup} deduplicated row available)"

    if n_dedup > NEAR_DUP_MAX_ROWS:
        eval_df = dedup_df.sample(n=NEAR_DUP_MAX_ROWS, random_state=random_state)
        sample_desc = (
            f"deterministic sample of {NEAR_DUP_MAX_ROWS}/{n_dedup} "
            f"deduplicated rows (random_state={random_state})"
        )
    else:
        eval_df = dedup_df
        sample_desc = f"all {n_dedup} deduplicated rows"

    usable_num_cols = [
        col
        for col in profile.numeric_cols
        if col not in id_set and col in eval_df.columns and eval_df[col].notna().any()
    ]
    usable_cat_cols = [
        col
        for col in profile.categorical_cols
        if col not in id_set
        and col in eval_df.columns
        and eval_df[col].notna().any()
        and int(eval_df[col].nunique(dropna=True)) <= NEAR_DUP_MAX_CAT_UNIQUES
    ]

    if not usable_num_cols and not usable_cat_cols:
        return (
            0,
            0,
            0.0,
            f"Skipped (no encodable numeric or <=20-cardinality categorical features on {sample_desc})",
        )

    parts: list[pd.DataFrame] = []
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if usable_num_cols:
        parts.append(eval_df[usable_num_cols].astype("float64"))
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                usable_num_cols,
            )
        )

    if usable_cat_cols:
        parts.append(_prepare_categorical_frame(eval_df, usable_cat_cols))
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                sparse_output=False, handle_unknown="ignore"
                            ),
                        ),
                    ]
                ),
                usable_cat_cols,
            )
        )

    eval_input = pd.concat(parts, axis=1)
    preprocessor = ColumnTransformer(transformers=transformers)
    x_encoded = np.asarray(preprocessor.fit_transform(eval_input), dtype=float)

    n_encoded_features = int(x_encoded.shape[1])
    if n_encoded_features == 0:
        return 0, 0, 0.0, f"Skipped (0 encoded features on {sample_desc})"

    radius = NEAR_DUP_RADIUS_SCALE * math.sqrt(n_encoded_features)
    nn = NearestNeighbors(radius=radius, metric="euclidean", algorithm="brute")
    nn.fit(x_encoded)
    neighbor_indices = nn.radius_neighbors(
        x_encoded, radius=radius, return_distance=False
    )

    pair_count = 0
    involved_rows: set[int] = set()
    for i, neighbors in enumerate(neighbor_indices):
        for j in neighbors:
            j_int = int(j)
            if j_int > i:
                pair_count += 1
                involved_rows.add(i)
                involved_rows.add(j_int)

    near_dup_rows = len(involved_rows)
    near_dup_pct = float(near_dup_rows / len(eval_df) * 100.0)
    method = (
        f"NearestNeighbors(metric='euclidean', algorithm='brute', "
        f"radius={radius:.4f} [0.05*sqrt({n_encoded_features})]) on {sample_desc}"
    )
    return pair_count, near_dup_rows, near_dup_pct, method


def _audit_regression_numeric_feature(
    col: str,
    x: pd.Series,
    y: pd.Series,
) -> FeatureLeakage:
    """Evaluate single numeric feature leakage for regression via Pearson & Spearman."""
    x_num = x.astype("float64")
    mask = x_num.notna() & y.notna()
    x_valid = x_num.loc[mask]
    y_valid = y.loc[mask]

    if (
        len(x_valid) < 3
        or int(x_valid.nunique()) < 2
        or int(y_valid.nunique()) < 2
    ):
        return FeatureLeakage(
            feature=col,
            metric_name="abs_pearson_r",
            score=0.0,
            secondary_metric_name="abs_spearman_rho",
            secondary_score=0.0,
            severity="PASS",
            reason="Constant or insufficient non-null values; no correlation signal.",
        )

    raw_pearson = float(x_valid.corr(y_valid, method="pearson"))
    raw_spearman = float(x_valid.corr(y_valid, method="spearman"))
    pearson_abs = 0.0 if math.isnan(raw_pearson) else abs(raw_pearson)
    spearman_abs = 0.0 if math.isnan(raw_spearman) else abs(raw_spearman)

    if pearson_abs >= spearman_abs:
        metric_name = "abs_pearson_r"
        score = pearson_abs
        secondary_metric_name = "abs_spearman_rho"
        secondary_score = spearman_abs
    else:
        metric_name = "abs_spearman_rho"
        score = spearman_abs
        secondary_metric_name = "abs_pearson_r"
        secondary_score = pearson_abs

    if score >= REG_LEAKAGE_CRITICAL:
        severity: Severity = "CRITICAL"
        status_note = f"exceeds critical threshold ({REG_LEAKAGE_CRITICAL:.2f})"
    elif score >= REG_LEAKAGE_WARNING:
        severity = "WARNING"
        status_note = f"exceeds warning threshold ({REG_LEAKAGE_WARNING:.2f})"
    else:
        severity = "PASS"
        status_note = "within safe threshold"

    reason = (
        f"|Pearson r|={pearson_abs:.3f}, |Spearman rho|={spearman_abs:.3f} "
        f"(max={score:.3f}, {status_note})."
    )
    return FeatureLeakage(
        feature=col,
        metric_name=metric_name,
        score=score,
        secondary_metric_name=secondary_metric_name,
        secondary_score=secondary_score,
        severity=severity,
        reason=reason,
    )


def _audit_regression_categorical_feature(
    df: pd.DataFrame,
    col: str,
    y: pd.Series,
    *,
    random_state: int,
) -> FeatureLeakage:
    """Evaluate single categorical feature leakage for regression via 5-fold CV R²."""
    if int(df[col].notna().sum()) == 0 or int(df[col].nunique(dropna=True)) <= 1:
        return FeatureLeakage(
            feature=col,
            metric_name="cv_r2",
            score=0.0,
            secondary_metric_name=None,
            secondary_score=None,
            severity="PASS",
            reason="Constant or all-null categorical feature; no leakage signal.",
        )

    x_col = _prepare_categorical_frame(df, [col])
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
            (
                "model",
                DecisionTreeRegressor(max_depth=3, random_state=random_state),
            ),
        ]
    )
    cv = KFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=random_state)
    scores = cross_val_score(pipe, x_col, y, cv=cv, scoring="r2", n_jobs=1)
    mean_r2 = float(np.mean(scores))
    score = 0.0 if math.isnan(mean_r2) else mean_r2

    if score >= REG_LEAKAGE_CRITICAL:
        severity: Severity = "CRITICAL"
        status_note = f"exceeds critical threshold ({REG_LEAKAGE_CRITICAL:.2f})"
    elif score >= REG_LEAKAGE_WARNING:
        severity = "WARNING"
        status_note = f"exceeds warning threshold ({REG_LEAKAGE_WARNING:.2f})"
    else:
        severity = "PASS"
        status_note = "within safe threshold"

    return FeatureLeakage(
        feature=col,
        metric_name="cv_r2",
        score=score,
        secondary_metric_name=None,
        secondary_score=None,
        severity=severity,
        reason=f"5-fold CV R²={score:.3f} ({status_note}).",
    )


def _classification_leakage_severity(roc_auc: float, nmi: float) -> tuple[Severity, str]:
    """Classify binary-classification single-feature leakage severity and explanation."""
    if roc_auc >= CLF_AUC_CRITICAL or nmi >= CLF_NMI_CRITICAL:
        triggers: list[str] = []
        if roc_auc >= CLF_AUC_CRITICAL:
            triggers.append(f"ROC-AUC={roc_auc:.3f} >= {CLF_AUC_CRITICAL:.2f}")
        if nmi >= CLF_NMI_CRITICAL:
            triggers.append(f"Normalized MI={nmi:.3f} >= {CLF_NMI_CRITICAL:.2f}")
        return "CRITICAL", f"Critical leakage signal ({'; '.join(triggers)})."

    if roc_auc >= CLF_AUC_WARNING or nmi >= CLF_NMI_WARNING:
        triggers = []
        if roc_auc >= CLF_AUC_WARNING:
            triggers.append(f"ROC-AUC={roc_auc:.3f} >= {CLF_AUC_WARNING:.2f}")
        if nmi >= CLF_NMI_WARNING:
            triggers.append(f"Normalized MI={nmi:.3f} >= {CLF_NMI_WARNING:.2f}")
        return "WARNING", f"Warning leakage signal ({'; '.join(triggers)})."

    return (
        "PASS",
        f"ROC-AUC={roc_auc:.3f}, Normalized MI={nmi:.3f} (within safe thresholds).",
    )


def _audit_classification_numeric_feature(
    col: str,
    x: pd.Series,
    y_encoded: pd.Series,
    *,
    random_state: int,
) -> FeatureLeakage:
    """Evaluate single numeric feature leakage for binary classification."""
    x_num = x.astype("float64")
    mask = x_num.notna()
    x_valid = x_num.loc[mask].to_numpy(dtype=float)
    y_valid = y_encoded.loc[mask].to_numpy(dtype=int)

    if (
        len(y_valid) < 2
        or len(np.unique(y_valid)) < 2
        or len(np.unique(x_valid)) < 2
    ):
        roc_auc = 0.5
        nmi = 0.0
    else:
        raw_auc = float(roc_auc_score(y_valid, x_valid))
        roc_auc = max(raw_auc, 1.0 - raw_auc)

        h_y = _binary_entropy(y_valid)
        if len(y_valid) <= 3 or h_y <= 0.0:
            nmi = 0.0
        else:
            mi = float(
                mutual_info_classif(
                    x_valid.reshape(-1, 1),
                    y_valid,
                    discrete_features=False,
                    random_state=random_state,
                )[0]
            )
            nmi = float(np.clip(mi / h_y, 0.0, 1.0))

    severity, reason = _classification_leakage_severity(roc_auc, nmi)
    return FeatureLeakage(
        feature=col,
        metric_name="roc_auc",
        score=roc_auc,
        secondary_metric_name="normalized_mi",
        secondary_score=nmi,
        severity=severity,
        reason=reason,
    )


def _audit_classification_categorical_feature(
    df: pd.DataFrame,
    col: str,
    y_encoded: pd.Series,
    *,
    random_state: int,
) -> FeatureLeakage:
    """Evaluate single categorical feature leakage for binary classification via CV."""
    mask = df[col].notna()
    n_valid = int(mask.sum())
    n_unique = int(df[col].nunique(dropna=True))

    if n_valid == 0 or n_unique <= 1:
        roc_auc = 0.5
        nmi = 0.0
    else:
        x_col = _prepare_categorical_frame(df, [col])
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
                (
                    "model",
                    DecisionTreeClassifier(max_depth=3, random_state=random_state),
                ),
            ]
        )
        cv = StratifiedKFold(
            n_splits=CV_N_SPLITS, shuffle=True, random_state=random_state
        )
        scores = cross_val_score(
            pipe, x_col, y_encoded, cv=cv, scoring="roc_auc", n_jobs=1
        )
        mean_auc = float(np.mean(scores))
        roc_auc = 0.5 if math.isnan(mean_auc) else mean_auc

        y_valid = y_encoded.loc[mask].to_numpy(dtype=int)
        h_y = _binary_entropy(y_valid)
        if n_valid < 2 or h_y <= 0.0:
            nmi = 0.0
        else:
            codes, _ = pd.factorize(df.loc[mask, col])
            mi = float(
                mutual_info_classif(
                    codes.reshape(-1, 1),
                    y_valid,
                    discrete_features=True,
                    random_state=random_state,
                )[0]
            )
            nmi = float(np.clip(mi / h_y, 0.0, 1.0))

    severity, reason = _classification_leakage_severity(roc_auc, nmi)
    return FeatureLeakage(
        feature=col,
        metric_name="cv_roc_auc",
        score=roc_auc,
        secondary_metric_name="normalized_mi",
        secondary_score=nmi,
        severity=severity,
        reason=reason,
    )


def detect_feature_leakage(
    df: pd.DataFrame,
    profile: ProfileResult,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> list[FeatureLeakage]:
    """Audit each non-ID feature individually for single-feature target leakage."""
    id_set = set(profile.likely_id_cols)
    numeric_set = set(profile.numeric_cols)
    eval_cols = [
        col for col in df.columns if col != profile.target_col and col not in id_set
    ]

    findings: list[FeatureLeakage] = []

    if profile.task_type == "regression":
        y_reg = df[profile.target_col].astype("float64")
        for col in eval_cols:
            if col in numeric_set:
                findings.append(
                    _audit_regression_numeric_feature(col, df[col], y_reg)
                )
            else:
                findings.append(
                    _audit_regression_categorical_feature(
                        df, col, y_reg, random_state=random_state
                    )
                )
    else:
        y_clf, _ = encode_binary_target(df[profile.target_col])
        for col in eval_cols:
            if col in numeric_set:
                findings.append(
                    _audit_classification_numeric_feature(
                        col, df[col], y_clf, random_state=random_state
                    )
                )
            else:
                findings.append(
                    _audit_classification_categorical_feature(
                        df, col, y_clf, random_state=random_state
                    )
                )

    findings.sort(
        key=lambda item: (-_SEVERITY_RANK[item.severity], -item.score, item.feature)
    )
    return findings


def _run_isolated_leaky_preproc_demo(
    x_num: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    task_type: TaskType,
    random_state: int,
) -> float:
    """ISOLATED LEAKAGE CONTRAST DEMO ONLY.

    Intentionally fits SimpleImputer + StandardScaler on the full feature matrix
    BEFORE train/test splitting to demonstrate preprocessing leakage. Never reuse
    this pattern in modeling or evaluation pipelines.
    """
    leaky_imputer = SimpleImputer(strategy="mean")
    leaky_scaler = StandardScaler()
    x_all_leaky = leaky_scaler.fit_transform(leaky_imputer.fit_transform(x_num))

    x_train_leaky = x_all_leaky[train_idx]
    x_test_leaky = x_all_leaky[test_idx]

    if task_type == "binary_classification":
        model = LogisticRegression(random_state=random_state, max_iter=1000)
        model.fit(x_train_leaky, y_train)
        y_prob = model.predict_proba(x_test_leaky)[:, 1]
        return float(roc_auc_score(y_test, y_prob))

    model_reg = Ridge(random_state=random_state)
    model_reg.fit(x_train_leaky, y_train)
    y_pred = model_reg.predict(x_test_leaky)
    return float(root_mean_squared_error(y_test, y_pred))


def run_preprocessing_contrast_demo(
    df: pd.DataFrame,
    profile: ProfileResult,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> PreprocContrastResult | None:
    """Compare leaky pre-split preprocessing against a clean train-only Pipeline."""
    id_set = set(profile.likely_id_cols)
    usable_num_cols = [
        col
        for col in profile.numeric_cols
        if col not in id_set and col in df.columns and df[col].notna().any()
    ]
    if not usable_num_cols:
        return None

    x_num = df[usable_num_cols].astype("float64")
    if profile.task_type == "binary_classification":
        y_encoded, _ = encode_binary_target(df[profile.target_col])
        y_arr = y_encoded.to_numpy(dtype=int)
        stratify: np.ndarray | None = y_arr
    else:
        y_arr = df[profile.target_col].to_numpy(dtype=float)
        stratify = None

    indices = np.arange(len(df))
    try:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=0.2,
            random_state=random_state,
            stratify=stratify,
        )
    except ValueError:
        return None

    y_train = y_arr[train_idx]
    y_test = y_arr[test_idx]

    if profile.task_type == "binary_classification" and (
        len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2
    ):
        return None

    leaky_score = _run_isolated_leaky_preproc_demo(
        x_num,
        y_train,
        y_test,
        train_idx,
        test_idx,
        task_type=profile.task_type,
        random_state=random_state,
    )

    if profile.task_type == "binary_classification":
        clean_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(random_state=random_state, max_iter=1000),
                ),
            ]
        )
        clean_pipe.fit(x_num.iloc[train_idx], y_train)
        y_prob = clean_pipe.predict_proba(x_num.iloc[test_idx])[:, 1]
        clean_score = float(roc_auc_score(y_test, y_prob))
        metric_name = "ROC-AUC"
        direction = "higher is better"
    else:
        clean_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler()),
                ("model", Ridge(random_state=random_state)),
            ]
        )
        clean_pipe.fit(x_num.iloc[train_idx], y_train)
        y_pred = clean_pipe.predict(x_num.iloc[test_idx])
        clean_score = float(root_mean_squared_error(y_test, y_pred))
        metric_name = "RMSE"
        direction = "lower is better"

    delta = float(leaky_score - clean_score)
    notes = (
        f"80/20 split (random_state={random_state}) on {len(usable_num_cols)} numeric "
        f"feature(s). Compares pre-split SimpleImputer(mean)+StandardScaler (leaky) "
        f"vs. train-only Pipeline (clean); for {metric_name}, {direction}."
    )
    return PreprocContrastResult(
        metric_name=metric_name,
        leaky_score=leaky_score,
        clean_score=clean_score,
        delta=delta,
        notes=notes,
    )


def audit_leakage(
    df: pd.DataFrame,
    profile: ProfileResult,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> LeakageResult:
    """Run exact/near duplicate checks, single-feature target leakage, and preproc demo."""
    if profile.target_col not in df.columns:
        raise ValueError(
            f"Target column '{profile.target_col}' not found in dataset columns."
        )

    id_set = set(profile.likely_id_cols)
    feature_cols = [
        col for col in df.columns if col != profile.target_col and col not in id_set
    ]

    exact_dup_rows, exact_dup_pct = detect_exact_duplicates(df, feature_cols)
    (
        near_dup_pairs,
        near_dup_rows,
        near_dup_pct,
        near_dup_method,
    ) = detect_near_duplicates(df, profile, random_state=random_state)
    feature_leakages = detect_feature_leakage(
        df, profile, random_state=random_state
    )
    preprocessing_contrast = run_preprocessing_contrast_demo(
        df, profile, random_state=random_state
    )

    overall_severity = _max_severity(
        duplicate_severity(exact_dup_pct),
        duplicate_severity(near_dup_pct),
        *(item.severity for item in feature_leakages),
    )

    return LeakageResult(
        exact_duplicate_rows=exact_dup_rows,
        exact_duplicate_pct=exact_dup_pct,
        near_duplicate_pairs=near_dup_pairs,
        near_duplicate_rows=near_dup_rows,
        near_duplicate_pct=near_dup_pct,
        near_duplicate_method=near_dup_method,
        feature_leakages=feature_leakages,
        preprocessing_contrast=preprocessing_contrast,
        severity=overall_severity,
    )
