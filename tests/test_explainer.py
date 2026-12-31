"""Deterministic unit and CLI integration tests for explainer.py (zero real network calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ml_leakage_auditor.cli import app
from ml_leakage_auditor.evaluator import evaluate_baselines
from ml_leakage_auditor.explainer import (
    DEFAULT_TIMEOUT_SECONDS,
    SYSTEM_PROMPT,
    ExplainerError,
    build_audit_summary,
    generate_explanation,
)
from ml_leakage_auditor.leakage import audit_leakage
from ml_leakage_auditor.profiler import profile_csv
from ml_leakage_auditor.report import build_audit_report

runner = CliRunner()

FAKE_API_KEY = "sk-test-secret-key-do-not-leak-987654"
FAKE_BASE_URL = "https://mock-llm.example.invalid/api/v1/"
FAKE_MODEL = "gemma4:26b-a4b"


@pytest.fixture
def set_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Populate fake LLM environment variables via monkeypatch."""
    monkeypatch.setenv("LLM_API_KEY", FAKE_API_KEY)
    monkeypatch.setenv("LLM_BASE_URL", FAKE_BASE_URL)
    monkeypatch.setenv("LLM_MODEL", FAKE_MODEL)


@pytest.fixture
def sample_summary() -> dict[str, Any]:
    """Minimal aggregated audit summary dict for unit tests."""
    return {
        "overall_severity": "CRITICAL",
        "dataset": {
            "n_rows": 200,
            "n_cols": 7,
            "target_col": "target",
            "task_type": "binary_classification",
        },
        "findings": [
            {
                "check": "Single-Feature Target Leakage",
                "severity": "CRITICAL",
                "summary": "CRITICAL (1): `leaky_target_copy` (out of 6 audited feature(s)).",
            }
        ],
    }


@pytest.fixture
def csv_with_sensitive_rows(tmp_path: Path) -> Path:
    """Deterministic binary CSV containing distinct sentinel raw row values."""
    rng = np.random.default_rng(42)
    n = 60
    target = rng.permutation(np.array([0] * 30 + [1] * 30, dtype="int64"))
    raw_categories = [
        "SECRET_ROW_PII_ALICE_999" if i % 3 == 0 else (
            "SECRET_ROW_PII_BOB_888" if i % 3 == 1 else "SECRET_ROW_PII_CAROL_777"
        )
        for i in range(n)
    ]
    df = pd.DataFrame(
        {
            "num_signal": rng.normal(0.0, 1.0, size=n),
            "num_other": rng.uniform(10.0, 50.0, size=n),
            "sensitive_cat": raw_categories,
            "unique_note": [f"PRIVATE_TOKEN_ROW_{i:04d}" for i in range(n)],
            "leaky_proxy": target + rng.normal(0.0, 0.02, size=n),
            "target": target,
        }
    )
    csv_path = tmp_path / "confidential_subdir" / "sensitive_dataset.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return csv_path


def test_generate_explanation_happy_path(
    set_llm_env: None,
    sample_summary: dict[str, Any],
) -> None:
    """Mocked 200 OK returns parsed explanation and sends expected OpenAI-compatible payload."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "  Audit Verdict: CRITICAL due to leaky_target_copy.  ",
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    result = generate_explanation(sample_summary, transport=transport)

    assert result == "Audit Verdict: CRITICAL due to leaky_target_copy."
    assert captured["method"] == "POST"
    assert captured["url"] == "https://mock-llm.example.invalid/api/v1/chat/completions"
    assert captured["authorization"] == f"Bearer {FAKE_API_KEY}"

    body = captured["body"]
    assert body["model"] == FAKE_MODEL
    assert len(body["messages"]) == 2
    assert body["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert "untrusted" in body["messages"][0]["content"].lower()
    assert body["messages"][1]["role"] == "user"
    assert json.loads(body["messages"][1]["content"]) == sample_summary


def test_generate_explanation_uses_httpx_post_with_timeout(
    set_llm_env: None,
    sample_summary: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default call path invokes httpx.post with timeout=30.0 and returns parsed content."""
    recorded: dict[str, Any] = {}

    def fake_post(
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, Any],
        timeout: float,
    ) -> httpx.Response:
        recorded["url"] = url
        recorded["headers"] = headers
        recorded["json"] = json
        recorded["timeout"] = timeout
        request = httpx.Request("POST", url, headers=headers, json=json)
        return httpx.Response(
            200,
            request=request,
            json={"choices": [{"message": {"content": "Concise summary."}}]},
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    result = generate_explanation(sample_summary)

    assert result == "Concise summary."
    assert recorded["url"] == "https://mock-llm.example.invalid/api/v1/chat/completions"
    assert recorded["headers"]["Authorization"] == f"Bearer {FAKE_API_KEY}"
    assert recorded["timeout"] == DEFAULT_TIMEOUT_SECONDS
    assert recorded["json"]["model"] == FAKE_MODEL


@pytest.mark.parametrize("missing_var", ["LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"])
def test_generate_explanation_missing_config_raises_without_leaking_secrets(
    set_llm_env: None,
    sample_summary: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    missing_var: str,
) -> None:
    """Missing required LLM_* env var raises ExplainerError without exposing secrets."""
    monkeypatch.delenv(missing_var, raising=False)

    with pytest.raises(ExplainerError) as exc_info:
        generate_explanation(sample_summary)

    msg = str(exc_info.value)
    assert missing_var in msg
    assert FAKE_API_KEY not in msg
    assert "Bearer" not in msg


def test_generate_explanation_http_500_raises_without_leaking_secrets(
    set_llm_env: None,
    sample_summary: dict[str, Any],
) -> None:
    """Mocked HTTP 500 raises ExplainerError cleanly and never leaks API key."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            text=f"Internal error echoing {FAKE_API_KEY}",
            request=request,
        )

    transport = httpx.MockTransport(handler)
    with pytest.raises(ExplainerError) as exc_info:
        generate_explanation(sample_summary, transport=transport)

    msg = str(exc_info.value)
    assert "500" in msg
    assert FAKE_API_KEY not in msg
    assert "Authorization" not in msg
    assert "Bearer" not in msg


def test_generate_explanation_timeout_raises_explainer_error(
    set_llm_env: None,
    sample_summary: dict[str, Any],
) -> None:
    """httpx.TimeoutException raises ExplainerError cleanly without leaking secrets."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    transport = httpx.MockTransport(handler)
    with pytest.raises(ExplainerError) as exc_info:
        generate_explanation(sample_summary, transport=transport)

    msg = str(exc_info.value)
    assert "timed out" in msg.lower()
    assert FAKE_API_KEY not in msg
    assert "Bearer" not in msg


@pytest.mark.parametrize(
    "response_kwargs",
    [
        {"text": "not-valid-json{{{"},
        {"json": {"unexpected": "schema"}},
        {"json": {"choices": []}},
        {"json": {"choices": [{"message": {"content": "   "}}]}},
    ],
)
def test_generate_explanation_malformed_response_raises_explainer_error(
    set_llm_env: None,
    sample_summary: dict[str, Any],
    response_kwargs: dict[str, Any],
) -> None:
    """Malformed JSON or missing choices[0].message.content raises ExplainerError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, request=request, **response_kwargs)

    transport = httpx.MockTransport(handler)
    with pytest.raises(ExplainerError):
        generate_explanation(sample_summary, transport=transport)


def test_generate_explanation_rejects_non_dict_input(set_llm_env: None) -> None:
    """Passing a DataFrame or non-dict object fails fast with ExplainerError."""
    df = pd.DataFrame({"a": [1, 2], "target": [0, 1]})
    with pytest.raises(ExplainerError):
        generate_explanation(df)  # type: ignore[arg-type]


def test_privacy_boundary_sends_metadata_only_and_excludes_raw_rows_and_paths(
    set_llm_env: None,
    csv_with_sensitive_rows: Path,
) -> None:
    """Request JSON includes audit metadata and strictly excludes raw row values & file paths."""
    df, profile = profile_csv(csv_with_sensitive_rows, target_col="target")
    leakage = audit_leakage(df, profile)
    evaluation = evaluate_baselines(df, profile)
    report = build_audit_report(profile, leakage, evaluation)
    summary = build_audit_summary(report)

    captured_raw_body: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_raw_body["text"] = request.content.decode("utf-8")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Privacy-safe summary."}}]},
        )

    transport = httpx.MockTransport(handler)
    generate_explanation(summary, transport=transport)

    raw_body = captured_raw_body["text"]
    payload = json.loads(raw_body)
    user_summary = json.loads(payload["messages"][1]["content"])

    # Aggregated audit metadata must be present
    assert user_summary["overall_severity"] == "CRITICAL"
    assert user_summary["dataset"]["n_rows"] == 60
    assert user_summary["dataset"]["target_col"] == "target"
    check_names = {f["check"] for f in user_summary["findings"]}
    assert "Single-Feature Target Leakage" in check_names
    flagged_names = {f["feature"] for f in user_summary["leakage"]["flagged_features"]}
    assert "leaky_proxy" in flagged_names
    assert len(user_summary["evaluation"]["models"]) == 2

    # Raw CSV row values and file paths must NEVER appear in the outgoing payload
    assert "SECRET_ROW_PII_ALICE_999" not in raw_body
    assert "SECRET_ROW_PII_BOB_888" not in raw_body
    assert "SECRET_ROW_PII_CAROL_777" not in raw_body
    assert "PRIVATE_TOKEN_ROW_" not in raw_body
    assert str(csv_with_sensitive_rows) not in raw_body
    assert "confidential_subdir" not in raw_body
    assert "sensitive_dataset.csv" not in raw_body


def test_cli_with_explain_prints_deterministic_audit_and_mocked_summary(
    set_llm_env: None,
    csv_with_sensitive_rows: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI with --explain writes report, prints normal audit first, then prints LLM summary."""
    out_path = tmp_path / "audit_with_explain.md"
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Executive Summary: Remove leaky_proxy before modeling."
                        }
                    }
                ]
            },
        )

    mock_transport = httpx.MockTransport(handler)

    def mocked_post(
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, Any],
        timeout: float,
    ) -> httpx.Response:
        with httpx.Client(transport=mock_transport, timeout=timeout) as client:
            return client.post(url, headers=headers, json=json)

    monkeypatch.setattr(httpx, "post", mocked_post)

    result = runner.invoke(
        app,
        [
            str(csv_with_sensitive_rows),
            "--target",
            "target",
            "--out",
            str(out_path),
            "--explain",
        ],
    )

    assert result.exit_code == 0, result.output
    assert out_path.exists()
    assert len(captured_requests) == 1

    # Normal deterministic audit output appears before the LLM executive summary
    audit_idx = result.stdout.index("Audit complete | Overall Status: CRITICAL")
    summary_idx = result.stdout.index(
        "Executive Summary: Remove leaky_proxy before modeling."
    )
    assert audit_idx < summary_idx

    # Verify raw row values and CSV path were never sent from CLI either
    sent_body = captured_requests[0].content.decode("utf-8")
    assert "SECRET_ROW_PII_ALICE_999" not in sent_body
    assert "PRIVATE_TOKEN_ROW_" not in sent_body
    assert "sensitive_dataset.csv" not in sent_body


def test_cli_without_explain_makes_zero_http_calls(
    csv_with_sensitive_rows: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI without --explain preserves default output and never makes HTTP requests."""
    out_path = tmp_path / "audit_no_explain.md"

    def fail_if_called(*args: Any, **kwargs: Any) -> httpx.Response:
        raise AssertionError("httpx.post must not be called when --explain is omitted")

    monkeypatch.setattr(httpx, "post", fail_if_called)

    result = runner.invoke(
        app,
        [
            str(csv_with_sensitive_rows),
            "--target",
            "target",
            "--out",
            str(out_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert out_path.exists()
    assert "Audit complete | Overall Status: CRITICAL" in result.stdout
    assert "Executive Summary" not in result.stdout


def test_cli_explain_error_prints_clean_stderr_and_exits_nonzero(
    set_llm_env: None,
    csv_with_sensitive_rows: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ExplainerError in CLI prints a clean message to stderr (no traceback) and exits 1."""
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    out_path = tmp_path / "audit_missing_key.md"

    result = runner.invoke(
        app,
        [
            str(csv_with_sensitive_rows),
            "--target",
            "target",
            "--out",
            str(out_path),
            "--explain",
        ],
    )

    assert result.exit_code == 1
    assert out_path.exists()
    assert "Audit complete | Overall Status: CRITICAL" in result.stdout
    assert "Error:" in result.stderr
    assert "LLM_API_KEY" in result.stderr
    assert "Traceback" not in result.output
    assert FAKE_API_KEY not in result.output
