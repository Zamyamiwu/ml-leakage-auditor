# ml-leakage-auditor
[![CI](https://github.com/Zamyamiwu/ml-leakage-auditor/actions/workflows/ci.yml/badge.svg)](https://github.com/Zamyamiwu/ml-leakage-auditor/actions/workflows/ci.yml)

`ml-leakage-auditor` (`ml-audit`) is a deterministic Python CLI that audits tabular CSV datasets for data-quality issues and statistical leakage, runs leak-free Random Forest and XGBoost cross-validation baselines, and outputs a structured Markdown report.

### Why This Exists

Tabular ML baselines routinely report inflated offline metrics because of three recurring failure modes:

- **Target proxies:** Post-outcome fields or near-copies of the label slip into the feature table and dominate tree splits.
- **Duplicate rows across splits:** Exact or near-duplicate observations leak from training folds into validation folds, turning evaluation into memorization.
- **Pre-split preprocessing:** Fitting imputers or scalers on the full dataset before splitting leaks test-set distribution statistics into training.

On imbalanced classification datasets, raw accuracy hides these failures—a trivial majority-class predictor can post high accuracy while missing the minority class entirely. `ml-audit` therefore evaluates classification baselines with **ROC-AUC**, **PR-AUC**, and **Macro-F1** (and regression with **RMSE**, **MAE**, and **R²**).

---

## Features & Statistical Checks

1. **Profiler (`profiler.py`):** Fail-fast CSV and target validation, automatic task detection (`binary_classification` vs. `regression`), missingness (`>= 5%` warning, `>= 30%` high-missingness highlight), constant/near-constant columns (`>= 98%` top value), likely ID columns, and class imbalance (`>= 4:1` warning, `>= 10:1` severe). All data-quality flags are capped at `WARNING`.
2. **Leakage Detector (`leakage.py`):**
   - Exact duplicates on feature columns (excluding target and likely IDs; `>= 1%` `WARNING`, `>= 5%` `CRITICAL`).
   - Deterministic near-duplicates via exact Euclidean `NearestNeighbors` (`radius = 0.05 * sqrt(d)` on encoded features).
   - Single-feature target leakage: ROC-AUC and Normalized Mutual Information (NMI) for binary classification; `max(|Pearson r|, |Spearman rho|)` and 5-fold CV `R²` for regression.
   - Explicitly isolated **preprocessing leakage contrast demo** comparing pre-split imputation/scaling against a train-only `Pipeline`.
3. **Leak-Free 5-Fold CV Baselines (`evaluator.py`):** `ColumnTransformer` strictly inside `scikit-learn` `Pipeline` (auto-excluding likely ID and constant columns) with 5-fold `StratifiedKFold` (classification) or `KFold` (regression) for `RandomForest` and `XGBoost` (`random_state=42`, `n_jobs=1`).
4. **Markdown Report (`report.py`):** Deterministic report with strict severity rollup (`PASS < WARNING < CRITICAL`), Audit Summary table, per-column profile, flagged leakage details, preprocessing contrast, and `mean ± std` baseline comparison.

---

## Quickstart & CLI Usage

Requires Python `>= 3.14` and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install dependencies
uv sync

# Run an audit and write a Markdown report
uv run ml-audit data.csv --target label --out report.md

# Run the deterministic verification suite and linter
uv run pytest
uv run ruff check .
```

---

## Verified Benchmark Results

### Real Public Dataset — UCI Breast Cancer Wisconsin

- **Shape & Task:** `569` rows x `31` columns, binary classification, `1.68:1` class ratio.
- **Duplicates:** `0` exact, `0` near-duplicates (`PASS`).
- **Single-Feature Audit:** Flagged `5` `CRITICAL` features led by `worst perimeter` (ROC-AUC `0.9755`, NMI `0.7198`) and `worst radius` (ROC-AUC `0.9704`).

> **Engineering note:** Single-feature heuristics measure predictive concentration, not causal provenance, so strongly discriminative biological measurements naturally exceed statistical leakage thresholds. In practice, `CRITICAL` single-feature flags are triage triggers requiring domain review to separate genuine high-signal predictors available at inference time from true post-outcome leakage.

**Leak-Free 5-Fold Stratified CV Baselines:**

| Model | ROC-AUC | PR-AUC | Macro-F1 |
| --- | :---: | :---: | :---: |
| `RandomForestClassifier` | `0.9885 ± 0.0083` | `0.9884 ± 0.0106` | `0.9529 ± 0.0135` |
| `XGBClassifier` | `0.9931 ± 0.0052` | `0.9952 ± 0.0041` | `0.9604 ± 0.0110` |

### Synthetic Leaky Dataset

- **Dataset:** `200` rows x `5` columns with `15%` exact duplicates and a noisy target copy (`leaky_proxy`).
- **Overall Verdict:** `CRITICAL`
- **Detected Leakage:** Caught `30` exact duplicate rows (`15.00%`, `CRITICAL`) and `leaky_proxy` (ROC-AUC `1.0000`, NMI `1.0000`, `CRITICAL`), demonstrating how unflagged leakage inflates the `RandomForestClassifier` 5-fold CV baseline to `1.0000 ± 0.0000`.

---

## Sample Audit Summary Table

Actual Audit Summary rendered by `ml-audit` on the synthetic leaky run:

| Check | Status | Details |
| --- | --- | --- |
| Missingness | **PASS** | No missing values detected in feature columns. |
| Constant / ID Columns | **PASS** | No constant, near-constant, or likely ID columns detected. |
| Target Imbalance | **PASS** | Target classes balanced (1.13:1). Class counts: 0=94, 1=106. |
| Exact & Near Duplicates | **CRITICAL** | Exact duplicates: 30 (15.00%); Near duplicates: 0 row(s) across 0 pair(s) (0.00%). |
| Single-Feature Target Leakage | **CRITICAL** | CRITICAL (1): `leaky_proxy` (out of 4 audited feature(s)). |
| Baseline CV Evaluation | **PASS** | 5-fold StratifiedKFold (random_state=42) completed for RandomForestClassifier, XGBClassifier. No columns excluded. |

---

## Architecture & Verification

```text
src/ml_leakage_auditor/
├── __init__.py      # Package version metadata
├── schemas.py       # Shared TaskType, Severity, and @dataclass contracts
├── profiler.py      # CSV validation, task detection, and column profiling
├── leakage.py       # Duplicates, single-feature leakage, preprocessing contrast demo
├── evaluator.py     # Leak-free ColumnTransformer + Pipeline 5-fold CV (RF & XGBoost)
├── report.py        # Severity rollup and deterministic Markdown renderer
└── cli.py           # Typer CLI entrypoint (ml-audit)

tests/
├── conftest.py      # Seeded (seed=42) clean, leaky, and edge-case fixtures
├── test_profiler.py # Profiling heuristics, task auto-detection, fail-fast errors
├── test_leakage.py  # Duplicate/near-dup, feature leakage, contrast demo, synthetic suite
├── test_evaluator.py# Leak-free CV pipeline, determinism, classification & regression
├── test_report.py   # Severity rollup and Markdown formatting checks
└── test_cli.py      # End-to-end CliRunner happy path and non-zero failure exits
```

The repository is verified by **70 deterministic `pytest` tests** (`seed=42`) covering boundary conditions, fail-fast validation, bit-for-bit CV reproducibility, and mutation-verified synthetic leakage detection.

---

## Known Limitations & Scope

- **v0.1 Scope:** Targets standard IID tabular CSV datasets for **binary classification** and **regression**.
- **Out of Scope:** Time-series/temporal splits, group-aware cross-validation (e.g., `GroupKFold`), and multiclass classification targets are intentionally excluded in v0.1; multiclass targets fail fast with a clear validation error.
