# Architectural Plan — `ml-leakage-auditor`

Deterministic CLI (`ml-audit`) that profiles tabular CSVs (binary classification & regression), audits data/target/preprocessing leakage, runs leak-free Random Forest & XGBoost baselines (`random_state=42`), and renders a Markdown report.

---

## 1. Module & File Layout

```text
src/ml_leakage_auditor/
├── __init__.py      # Package metadata (__version__)
├── schemas.py       # Shared type aliases and @dataclass interfaces
├── profiler.py      # Input validation, dataset/target profiling, task detection
├── leakage.py       # Exact/near duplicates, single-feature leakage, preproc contrast demo
├── evaluator.py     # Leak-free ColumnTransformer + Pipeline + 5-fold CV (RF & XGBoost)
├── report.py        # Severity rollup and Markdown report renderer
└── cli.py           # Typer CLI entrypoint (ml-audit)

tests/
├── conftest.py      # Deterministic (seed=42) clean, leaky, and edge-case fixtures
├── test_profiler.py # Profiling heuristics, task detection, fail-fast validation
├── test_leakage.py  # Duplicate/near-dup, feature leakage, contrast demo, synthetic leaky test
├── test_evaluator.py# Leak-free CV pipeline, determinism, classification & regression metrics
├── test_report.py   # Status rollup (Pass/Warning/Critical) and Markdown table structure
└── test_cli.py      # End-to-end CliRunner happy path & invalid-input exit codes
```

---

## 2. Typed Data Interfaces (`@dataclass` in `schemas.py`)

Shared types: `TaskType = Literal["binary_classification", "regression"]` and `Severity = Literal["PASS", "WARNING", "CRITICAL"]`.

- **Supporting records:**
  - `ColumnProfile(name: str, dtype: str, missing_pct: float, n_unique: int, unique_ratio: float, top_value_pct: float, is_constant: bool, is_near_constant: bool, is_likely_id: bool)`
  - `FeatureLeakage(feature: str, metric_name: str, score: float, secondary_metric_name: str | None, secondary_score: float | None, severity: Severity, reason: str)`
  - `PreprocContrastResult(metric_name: str, leaky_score: float, clean_score: float, delta: float, notes: str)`
  - `MetricSummary(name: str, mean: float, std: float)`
  - `ModelEvalResult(model_name: str, metrics: list[MetricSummary], n_splits: int)`
  - `AuditFinding(check: str, severity: Severity, summary: str)`
- **`ProfileResult`:** `dataset_path: str`, `n_rows: int`, `n_cols: int`, `target_col: str`, `task_type: TaskType`, `numeric_cols: list[str]`, `categorical_cols: list[str]`, `column_profiles: list[ColumnProfile]`, `high_missing_cols: list[str]`, `constant_cols: list[str]`, `near_constant_cols: list[str]`, `likely_id_cols: list[str]`, `class_counts: list[tuple[str, int]] | None`, `imbalance_ratio: float | None`, `severity: Severity`.
- **`LeakageResult`:** `exact_duplicate_rows: int`, `exact_duplicate_pct: float`, `near_duplicate_pairs: int`, `near_duplicate_rows: int`, `near_duplicate_pct: float`, `near_duplicate_method: str`, `feature_leakages: list[FeatureLeakage]`, `preprocessing_contrast: PreprocContrastResult | None`, `severity: Severity`.
- **`EvalResult`:** `task_type: TaskType`, `cv_strategy: str`, `n_splits: int`, `random_state: int`, `excluded_cols: list[str]`, `models: list[ModelEvalResult]`, `severity: Severity`.
- **`AuditReport`:** `overall_severity: Severity`, `findings: list[AuditFinding]`, `profile: ProfileResult`, `leakage: LeakageResult`, `evaluation: EvalResult`.

---

## 3. Statistical Heuristics & Thresholds

### 3.1 `profiler.py`
- **Severity policy:** All `profiler.py` data-quality flags (missingness, imbalance, IDs, constant/near-constant) are capped at **WARNING**; **CRITICAL** is reserved strictly for confirmed leakage signals in `leakage.py`.
- **Fail-fast validation:** Raise `ValueError` on missing/unreadable CSV, `< 10` rows, missing `target_col`, any NaN in target, `< 2` unique target values, or non-numeric target with `> 2` unique values (multiclass out of scope).
- **Task auto-detection:** `nunique == 2` → `binary_classification` (deterministically mapped to `{0, 1}` in sorted label order); numeric (non-bool) with `nunique > 2` → `regression`.
- **Missingness %:** `isna().mean() * 100` per column. **Warning:** `>= 5.0%` (high-missingness columns `>= 30.0%` highlighted in `high_missing_cols`, still capped at **Warning**).
- **Constant / near-constant:** Constant if `n_unique <= 1` (non-null) → **Warning**; near-constant if `n_unique > 1` and `top_value_pct >= 0.98` → **Warning**.
- **Likely ID columns:** Flagged (**Warning**) if `unique_ratio >= 0.95` (`n_unique / n_non_null`) AND (`object`/`string`/`category` dtype OR integer dtype with `n_unique >= 20`, excluding continuous floats) OR column name matches `(?i)(^id$|_id$|^uuid$|^guid$)`.
- **Target class imbalance (classification):** `majority_count / minority_count`. **Warning:** `>= 4.0` (severe `>= 10.0` noted in summary, still capped at **Warning**). Fail fast if minority class has `< 5` rows (cannot stratify 5 folds).

### 3.2 `leakage.py`
- **Exact duplicate rows:** Compute on feature columns excluding `target_col` and `likely_id_cols` (`df.duplicated(subset=feature_cols, keep="first").sum()`, `exact_duplicate_pct = count / n_rows * 100`) so auto-incrementing IDs cannot mask duplicate feature rows. **Warning:** `>= 1.0%`; **Critical:** `>= 5.0%`.
- **Near-duplicate rows (deterministic):** Start from feature columns excluding `target_col` and `likely_id_cols`, dropping exact duplicates first. If remaining rows `> 5000`, deterministically sample `5000` rows (`random_state=42`) and record the sampling details in `near_duplicate_method` (`near_duplicate_pct` computed over the evaluated rows). Encode features (`SimpleImputer(median)` + `StandardScaler` on numeric; `SimpleImputer(most_frequent)` + `OneHotEncoder(sparse_output=False)` on categoricals with `<= 20` uniques), run exact `NearestNeighbors(metric="euclidean", algorithm="brute")` with radius `0.05 * sqrt(n_encoded_features)`, and count distinct non-identical pairs `(i < j)` and unique rows involved. **Warning:** `>= 1.0%`; **Critical:** `>= 5.0%`.
- **Single-feature target leakage** (evaluated per feature, excluding `likely_id_cols`):
  - *Regression:* Numeric features use `max(|Pearson r|, |Spearman rho|)` on non-null pairs (both recorded). Categorical features use 5-fold CV `R²` with `Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore")), ("model", DecisionTreeRegressor(max_depth=3, random_state=42))])`. **Warning:** `>= 0.85`; **Critical:** `>= 0.95`.
  - *Binary classification:* Primary = single-feature ROC-AUC (`max(auc, 1 - auc)` directly for numeric; 5-fold Stratified CV ROC-AUC with `Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore")), ("model", DecisionTreeClassifier(max_depth=3, random_state=42))])` for categorical). Secondary = Normalized Mutual Information (`mutual_info_classif(..., random_state=42) / H(y)` in `[0, 1]`).
    - **Warning:** ROC-AUC `>= 0.85` OR Normalized MI `>= 0.50`.
    - **Critical:** ROC-AUC `>= 0.95` OR Normalized MI `>= 0.75`.
- **Preprocessing leakage contrast demo (explicitly isolated):** Uses numeric features on a deterministic 80/20 split (`random_state=42`, stratified for classification) with `LogisticRegression(random_state=42)` (ROC-AUC) or `Ridge(random_state=42)` (RMSE).
  - *Leaky path (demo only):* Fit `SimpleImputer(strategy="mean")` + `StandardScaler()` on full `X` *before* train/test split, then train/evaluate model.
  - *Clean path:* Fit `Pipeline([("imputer", SimpleImputer(strategy="mean")), ("scaler", StandardScaler()), ("model", ...)])` strictly on `X_train`, evaluate on `X_test`.
  - Report `leaky_score`, `clean_score`, and `delta = leaky_score - clean_score`.

### 3.3 `evaluator.py`
- **Leak-free preprocessing (`ColumnTransformer` inside `Pipeline`):** Excludes `likely_id_cols` and `constant_cols` (logged in `excluded_cols`).
  - Numeric: `SimpleImputer(strategy="median")` → `StandardScaler()`
  - Categorical: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- **CV & Models (all `random_state=42`, `n_jobs=1` for strict determinism):**
  - *Binary classification:* 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` with `RandomForestClassifier(n_estimators=100)` and `XGBClassifier(n_estimators=100, eval_metric="logloss")`. Metrics: **ROC-AUC**, **PR-AUC**, **Macro-F1**.
  - *Regression:* 5-fold `KFold(n_splits=5, shuffle=True, random_state=42)` with `RandomForestRegressor(n_estimators=100)` and `XGBRegressor(n_estimators=100)`. Metrics: **RMSE**, **MAE**, **R²**.

---

## 4. CLI & Report Design

- **CLI (`cli.py` via `typer`):** `uv run ml-audit <csv> --target <col> --out <md>` (`--out` defaults to `audit_report.md`). Prints concise overall status and output path; exits non-zero with clear error message on invalid inputs.
- **`pyproject.toml` update:** Replace `[project.scripts]` entry with `ml-audit = "ml_leakage_auditor.cli:app"`.
- **Markdown Report (`report.py`):**
  1. **Header & Overall Verdict:** Dataset path, rows/cols, target, task type, and overall status (`PASS` / `WARNING` / `CRITICAL` = worst check severity).
  2. **Audit Summary Table:** `| Check | Status | Details |` covering Missingness, Constant/ID Columns, Target Imbalance, Exact & Near Duplicates, Single-Feature Target Leakage, and Baseline CV Evaluation.
  3. **Detailed Sections:** (a) Column Profile table, (b) Leakage Audit (duplicate counts, flagged-feature table, preprocessing contrast side-by-side table), (c) Leak-Free 5-Fold CV Baseline table (RF vs. XGBoost `mean ± std`).

---

## 5. Deterministic Test Plan (`pytest`)

All fixtures use `np.random.default_rng(42)` / `random_state=42`. Verification gate: `uv run pytest` and `uv run ruff check .`.

- **`test_profiler.py`:** Missingness/imbalance thresholds capped at `WARNING` (never `CRITICAL`), constant/near-constant flags, ID vs. continuous float distinction, binary/regression auto-detection, and fail-fast `ValueError` cases (missing target, NaN target, multiclass, `< 10` rows).
- **`test_leakage.py`:**
  - Exact duplicates detected on feature columns even with unique auto-incrementing IDs; jittered near-duplicates (`sigma=1e-3`) and `> 5000`-row deterministic sampling metadata.
  - Regression correlation & classification ROC-AUC/NMI Warning vs. Critical boundaries, plus raw-string categorical single-feature leakage via `Pipeline` CV.
  - Preprocessing leakage contrast demo returns both `leaky_score` and `clean_score`.
  - **Mandatory Synthetic Leaky Dataset Test:** Deterministic binary dataset (`n=200`, seed `42`) with clean features, a **noisy target copy** (`y + rng.normal(0, 0.05)`), and **15% exact duplicated rows** (+ near-duplicates). Asserts `LeakageResult.severity == "CRITICAL"`, critical flags on both duplicates and the noisy-target feature (`ROC-AUC >= 0.95`), and `AuditReport.overall_severity == "CRITICAL"`.
- **`test_evaluator.py`:** Mixed numeric/categorical + missing values + unseen test categories handled cleanly inside `Pipeline`; classification & regression metric completeness; bit-for-bit identical CV scores across repeated runs.
- **`test_report.py`:** Severity rollup (`PASS < WARNING < CRITICAL`) and required Markdown headings/tables.
- **`test_cli.py`:** `CliRunner` invocation of `ml-audit` writes valid Markdown report (exit `0`) and fails fast (exit non-zero) on missing target column or nonexistent CSV.
