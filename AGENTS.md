# AGENTS.md — ml-leakage-auditor

## Purpose
Deterministic Python CLI (`ml-audit`) that audits tabular CSV datasets for statistical anomalies and data leakage, runs leak-free Random Forest & XGBoost baselines, and outputs a Markdown report.

## Repo Map
- `src/ml_leakage_auditor/profiler.py` — Dataset & target profiling (missingness, dtypes, IDs, imbalance)
- `src/ml_leakage_auditor/leakage.py` — Duplicate checks, single-feature target leakage, preprocessing leakage contrast demo
- `src/ml_leakage_auditor/evaluator.py` — Leak-free `Pipeline` + Stratified K-Fold CV (RF & XGBoost)
- `src/ml_leakage_auditor/report.py` — Markdown report generator (Pass / Warning / Critical)
- `src/ml_leakage_auditor/cli.py` — Typer CLI entrypoint (`ml-audit`)
- `tests/` — Deterministic `pytest` suite (including synthetic leaky dataset tests)

## Verification Commands (MUST run and pass before finishing any task)
- Tests: `uv run pytest`
- Lint: `uv run ruff check .`

## Strict Guardrails
1. **Never commit to `main`.** Work only on feature branches (`feat/...`).
2. **Never fit preprocessors outside `scikit-learn` `Pipeline`/`ColumnTransformer`** (except inside the isolated, explicitly labeled leakage contrast demo).
3. **Always fix random seeds** (`random_state=42`) so CV splits, models, and tests are 100% reproducible.
4. **Every new module or heuristic needs unit tests**—never claim a change works without pasting real `pytest` and `ruff` output.
5. **Scope discipline:** Target standard tabular CSVs (binary classification & regression). Fail fast with clear errors on invalid inputs (e.g., missing target column).
