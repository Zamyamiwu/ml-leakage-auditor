---
name: audit-verify
description: Run all deterministic verification gates for ml-leakage-auditor before committing or opening a PR (ruff lint, full pytest suite including synthetic leakage and mocked explainer privacy tests, and git secrets hygiene).
---

# Audit Verify

Run the following verification gates in order from the repository root (`~/projects/ml-leakage-auditor`). Do **not** modify any files or create untracked log files during verification.

## Verification Steps

1. **Lint Check (`ruff`):**
   Run `uv run ruff check .` — must exit `0` with zero warnings or errors.

2. **Full Test Suite & Coverage Verification (`pytest`):**
   Run `uv run pytest -v` — confirm all tests pass and explicitly verify that both `tests/test_leakage.py` (synthetic leakage & mutation-verified checks) and `tests/test_explainer.py` (mocked LLM API & privacy boundary checks) executed with zero failures or skips.

3. **Secrets Hygiene Check (`git`):**
   Run `git ls-files .env` — must return **empty output** (confirming `.env` is not tracked by Git).

## Failure & Reporting Rules

- Do **not** auto-fix code or write `.log` files to disk.
- Output a concise **Verification Summary** table with `PASS` or `FAIL` for each of the 3 gates (including total test count and runtime).
- If any gate fails, include the exact failing command, file path, line number, and error message so the next step can fix it cleanly.
- End with a clear verdict: **READY TO COMMIT / PR** (only if all 3 gates pass) or **BLOCKED — FIX REQUIRED**.
