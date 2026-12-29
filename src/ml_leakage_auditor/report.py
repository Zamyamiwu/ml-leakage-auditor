"""Severity rollup and Markdown report generation for ml-leakage-auditor."""

from __future__ import annotations

from ml_leakage_auditor.leakage import duplicate_severity
from ml_leakage_auditor.profiler import (
    HIGH_MISSING_PCT,
    IMBALANCE_SEVERE_RATIO,
    IMBALANCE_WARNING_RATIO,
    MISSING_WARNING_PCT,
)
from ml_leakage_auditor.schemas import (
    AuditFinding,
    AuditReport,
    ColumnProfile,
    EvalResult,
    LeakageResult,
    ProfileResult,
    Severity,
)

_SEVERITY_RANK: dict[Severity, int] = {
    "PASS": 0,
    "WARNING": 1,
    "CRITICAL": 2,
}


def rollup_severity(*severities: Severity) -> Severity:
    """Return the strictest severity under PASS < WARNING < CRITICAL."""
    if not severities:
        return "PASS"
    return max(severities, key=lambda sev: _SEVERITY_RANK[sev])


def _md_escape(text: str) -> str:
    """Escape pipe characters and newlines so values render safely in Markdown tables."""
    return text.replace("|", "\\|").replace("\n", " ")


def _format_col_list(cols: list[str], *, limit: int = 8) -> str:
    """Format a list of column names compactly for summary strings."""
    if len(cols) <= limit:
        return ", ".join(f"`{c}`" for c in cols)
    shown = ", ".join(f"`{c}`" for c in cols[:limit])
    return f"{shown}, and {len(cols) - limit} more"


def _build_missingness_finding(profile: ProfileResult) -> AuditFinding:
    """Build the Missingness audit finding (capped at WARNING)."""
    feature_profiles = [
        col for col in profile.column_profiles if col.name != profile.target_col
    ]
    warn_cols = [
        col for col in feature_profiles if col.missing_pct >= MISSING_WARNING_PCT
    ]
    max_missing = max((col.missing_pct for col in feature_profiles), default=0.0)

    if not warn_cols:
        if max_missing == 0.0:
            summary = "No missing values detected in feature columns."
        else:
            summary = (
                f"All feature columns below {MISSING_WARNING_PCT:.1f}% missingness "
                f"(max {max_missing:.2f}%)."
            )
        return AuditFinding(check="Missingness", severity="PASS", summary=summary)

    warn_names = [col.name for col in warn_cols]
    details = (
        f"{len(warn_cols)} column(s) >= {MISSING_WARNING_PCT:.1f}% missing "
        f"({_format_col_list(warn_names)}; max {max_missing:.2f}%)."
    )
    if profile.high_missing_cols:
        details += (
            f" High missingness (>= {HIGH_MISSING_PCT:.1f}%): "
            f"{_format_col_list(profile.high_missing_cols)}."
        )
    return AuditFinding(check="Missingness", severity="WARNING", summary=details)


def _build_constant_id_finding(profile: ProfileResult) -> AuditFinding:
    """Build the Constant / ID Columns audit finding (capped at WARNING)."""
    parts: list[str] = []
    if profile.constant_cols:
        parts.append(
            f"Constant ({len(profile.constant_cols)}): "
            f"{_format_col_list(profile.constant_cols)}"
        )
    if profile.near_constant_cols:
        parts.append(
            f"Near-constant ({len(profile.near_constant_cols)}): "
            f"{_format_col_list(profile.near_constant_cols)}"
        )
    if profile.likely_id_cols:
        parts.append(
            f"Likely ID ({len(profile.likely_id_cols)}): "
            f"{_format_col_list(profile.likely_id_cols)}"
        )

    if not parts:
        return AuditFinding(
            check="Constant / ID Columns",
            severity="PASS",
            summary="No constant, near-constant, or likely ID columns detected.",
        )

    return AuditFinding(
        check="Constant / ID Columns",
        severity="WARNING",
        summary="; ".join(parts) + ".",
    )


def _build_imbalance_finding(profile: ProfileResult) -> AuditFinding:
    """Build the Target Imbalance audit finding (capped at WARNING)."""
    if profile.task_type != "binary_classification" or profile.imbalance_ratio is None:
        return AuditFinding(
            check="Target Imbalance",
            severity="PASS",
            summary="Not applicable (regression task).",
        )

    ratio = profile.imbalance_ratio
    counts_desc = ""
    if profile.class_counts:
        formatted = ", ".join(f"{label}={count}" for label, count in profile.class_counts)
        counts_desc = f" Class counts: {formatted}."

    if ratio >= IMBALANCE_SEVERE_RATIO:
        return AuditFinding(
            check="Target Imbalance",
            severity="WARNING",
            summary=(
                f"Severe class imbalance ({ratio:.2f}:1, >= {IMBALANCE_SEVERE_RATIO:.1f}x)."
                f"{counts_desc}"
            ),
        )
    if ratio >= IMBALANCE_WARNING_RATIO:
        return AuditFinding(
            check="Target Imbalance",
            severity="WARNING",
            summary=(
                f"Class imbalance detected ({ratio:.2f}:1, >= {IMBALANCE_WARNING_RATIO:.1f}x)."
                f"{counts_desc}"
            ),
        )

    return AuditFinding(
        check="Target Imbalance",
        severity="PASS",
        summary=f"Target classes balanced ({ratio:.2f}:1).{counts_desc}",
    )


def _build_duplicates_finding(leakage: LeakageResult) -> AuditFinding:
    """Build the Exact & Near Duplicates audit finding."""
    severity = rollup_severity(
        duplicate_severity(leakage.exact_duplicate_pct),
        duplicate_severity(leakage.near_duplicate_pct),
    )
    summary = (
        f"Exact duplicates: {leakage.exact_duplicate_rows} "
        f"({leakage.exact_duplicate_pct:.2f}%); "
        f"Near duplicates: {leakage.near_duplicate_rows} row(s) across "
        f"{leakage.near_duplicate_pairs} pair(s) ({leakage.near_duplicate_pct:.2f}%)."
    )
    return AuditFinding(
        check="Exact & Near Duplicates",
        severity=severity,
        summary=summary,
    )


def _build_feature_leakage_finding(leakage: LeakageResult) -> AuditFinding:
    """Build the Single-Feature Target Leakage audit finding."""
    severity = rollup_severity(*(fl.severity for fl in leakage.feature_leakages))
    critical_feats = [
        fl.feature for fl in leakage.feature_leakages if fl.severity == "CRITICAL"
    ]
    warning_feats = [
        fl.feature for fl in leakage.feature_leakages if fl.severity == "WARNING"
    ]
    n_total = len(leakage.feature_leakages)

    if not critical_feats and not warning_feats:
        summary = (
            f"No single-feature target leakage flagged across {n_total} audited feature(s)."
        )
    else:
        parts: list[str] = []
        if critical_feats:
            parts.append(
                f"CRITICAL ({len(critical_feats)}): {_format_col_list(critical_feats)}"
            )
        if warning_feats:
            parts.append(
                f"WARNING ({len(warning_feats)}): {_format_col_list(warning_feats)}"
            )
        summary = f"{'; '.join(parts)} (out of {n_total} audited feature(s))."

    return AuditFinding(
        check="Single-Feature Target Leakage",
        severity=severity,
        summary=summary,
    )


def _build_evaluation_finding(evaluation: EvalResult) -> AuditFinding:
    """Build the Baseline CV Evaluation audit finding."""
    model_names = ", ".join(m.model_name for m in evaluation.models) or "none"
    excluded_note = (
        f" Excluded {len(evaluation.excluded_cols)} column(s) "
        f"({_format_col_list(evaluation.excluded_cols)})."
        if evaluation.excluded_cols
        else " No columns excluded."
    )
    summary = (
        f"{evaluation.n_splits}-fold {evaluation.cv_strategy} "
        f"(random_state={evaluation.random_state}) completed for {model_names}."
        f"{excluded_note}"
    )
    return AuditFinding(
        check="Baseline CV Evaluation",
        severity=evaluation.severity,
        summary=summary,
    )


def build_audit_report(
    profile: ProfileResult,
    leakage: LeakageResult,
    evaluation: EvalResult,
) -> AuditReport:
    """Aggregate stage results into an AuditReport with strict severity rollup."""
    findings = [
        _build_missingness_finding(profile),
        _build_constant_id_finding(profile),
        _build_imbalance_finding(profile),
        _build_duplicates_finding(leakage),
        _build_feature_leakage_finding(leakage),
        _build_evaluation_finding(evaluation),
    ]

    overall_severity = rollup_severity(
        profile.severity,
        leakage.severity,
        evaluation.severity,
        *(finding.severity for finding in findings),
    )

    return AuditReport(
        overall_severity=overall_severity,
        findings=findings,
        profile=profile,
        leakage=leakage,
        evaluation=evaluation,
    )


def _column_flags(col: ColumnProfile, target_col: str) -> str:
    """Return a human-readable flag string for one column profile row."""
    if col.name == target_col:
        return "Target"

    flags: list[str] = []
    if col.missing_pct >= HIGH_MISSING_PCT:
        flags.append("High Missing")
    elif col.missing_pct >= MISSING_WARNING_PCT:
        flags.append("Missing >= 5%")
    if col.is_constant:
        flags.append("Constant")
    if col.is_near_constant:
        flags.append("Near-Constant")
    if col.is_likely_id:
        flags.append("Likely ID")

    return ", ".join(flags) if flags else "None"


def _render_header(report: AuditReport) -> list[str]:
    """Render Section 1: Header & Overall Verdict."""
    profile = report.profile
    lines = [
        "# ML Leakage Audit Report",
        "",
        f"**Overall Verdict:** **{report.overall_severity}**",
        "",
        f"- **Dataset:** `{profile.dataset_path}`",
        f"- **Shape:** {profile.n_rows} rows x {profile.n_cols} columns",
        f"- **Target Column:** `{profile.target_col}`",
        f"- **Task Type:** `{profile.task_type}`",
    ]
    if profile.class_counts:
        dist = ", ".join(f"`{label}`: {count}" for label, count in profile.class_counts)
        ratio_str = (
            f" (imbalance ratio {profile.imbalance_ratio:.2f}:1)"
            if profile.imbalance_ratio is not None
            else ""
        )
        lines.append(f"- **Class Distribution:** {dist}{ratio_str}")
    lines.append("")
    return lines


def _render_summary_table(report: AuditReport) -> list[str]:
    """Render Section 2: Audit Summary Table."""
    lines = [
        "## Audit Summary",
        "",
        "| Check | Status | Details |",
        "| --- | --- | --- |",
    ]
    for finding in report.findings:
        lines.append(
            f"| {_md_escape(finding.check)} "
            f"| **{finding.severity}** "
            f"| {_md_escape(finding.summary)} |"
        )
    lines.append("")
    return lines


def _render_column_profile(profile: ProfileResult) -> list[str]:
    """Render Section 3a: Column Profile table."""
    num_summary = (
        _format_col_list(profile.numeric_cols, limit=20)
        if profile.numeric_cols
        else "None"
    )
    cat_summary = (
        _format_col_list(profile.categorical_cols, limit=20)
        if profile.categorical_cols
        else "None"
    )
    lines = [
        "## Column Profile",
        "",
        f"- **Numeric Features ({len(profile.numeric_cols)}):** {num_summary}",
        f"- **Categorical Features ({len(profile.categorical_cols)}):** {cat_summary}",
        "",
        "| Column | Dtype | Missing % | Unique | Unique Ratio | Top Value % | Flags |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for col in profile.column_profiles:
        flags = _column_flags(col, profile.target_col)
        lines.append(
            f"| `{_md_escape(col.name)}` "
            f"| `{_md_escape(col.dtype)}` "
            f"| {col.missing_pct:.2f}% "
            f"| {col.n_unique} "
            f"| {col.unique_ratio:.3f} "
            f"| {col.top_value_pct * 100.0:.2f}% "
            f"| {_md_escape(flags)} |"
        )
    lines.append("")
    return lines


def _render_leakage_audit(leakage: LeakageResult) -> list[str]:
    """Render Section 3b: Leakage Audit (duplicates, flagged features, contrast demo)."""
    exact_sev = duplicate_severity(leakage.exact_duplicate_pct)
    near_sev = duplicate_severity(leakage.near_duplicate_pct)

    lines = [
        "## Leakage Audit",
        "",
        "### Exact & Near Duplicates",
        "",
        "| Duplicate Check | Count | Percentage | Status |",
        "| --- | ---: | ---: | --- |",
        (
            f"| Exact Duplicate Rows | {leakage.exact_duplicate_rows} "
            f"| {leakage.exact_duplicate_pct:.2f}% | **{exact_sev}** |"
        ),
        (
            f"| Near-Duplicate Rows ({leakage.near_duplicate_pairs} pair(s)) "
            f"| {leakage.near_duplicate_rows} "
            f"| {leakage.near_duplicate_pct:.2f}% | **{near_sev}** |"
        ),
        "",
        f"- **Near-Duplicate Method:** {leakage.near_duplicate_method}",
        "",
        "### Single-Feature Target Leakage",
        "",
    ]

    flagged = [fl for fl in leakage.feature_leakages if fl.severity != "PASS"]
    n_total = len(leakage.feature_leakages)

    if flagged:
        lines.extend(
            [
                f"Flagged **{len(flagged)}** of {n_total} audited feature(s):",
                "",
                "| Feature | Primary Metric | Score | Secondary Metric | Secondary Score | Status | Reason |",
                "| --- | --- | ---: | --- | ---: | --- | --- |",
            ]
        )
        for fl in flagged:
            sec_name = f"`{_md_escape(fl.secondary_metric_name)}`" if fl.secondary_metric_name else "-"
            sec_score = f"{fl.secondary_score:.4f}" if fl.secondary_score is not None else "-"
            lines.append(
                f"| `{_md_escape(fl.feature)}` "
                f"| `{_md_escape(fl.metric_name)}` "
                f"| {fl.score:.4f} "
                f"| {sec_name} "
                f"| {sec_score} "
                f"| **{fl.severity}** "
                f"| {_md_escape(fl.reason)} |"
            )
        n_passed = n_total - len(flagged)
        if n_passed > 0:
            lines.extend(["", f"_{n_passed} additional audited feature(s) passed._"])
    else:
        lines.append(
            f"No features flagged for single-feature target leakage across {n_total} audited feature(s)."
        )

    lines.extend(["", "### Preprocessing Leakage Contrast Demo", ""])
    contrast = leakage.preprocessing_contrast
    if contrast is None:
        lines.append(
            "Preprocessing contrast demo skipped (no usable numeric features or "
            "insufficient train/test split diversity)."
        )
    else:
        lines.extend(
            [
                "| Metric | Leaky (Pre-Split) | Clean (Train-Only Pipeline) | Delta (Leaky - Clean) |",
                "| --- | ---: | ---: | ---: |",
                (
                    f"| {_md_escape(contrast.metric_name)} "
                    f"| {contrast.leaky_score:.4f} "
                    f"| {contrast.clean_score:.4f} "
                    f"| {contrast.delta:+.4f} |"
                ),
                "",
                f"- **Notes:** {contrast.notes}",
            ]
        )
    lines.append("")
    return lines


def _render_cv_baselines(evaluation: EvalResult) -> list[str]:
    """Render Section 3c: Leak-Free 5-Fold CV Baseline table (RF vs. XGBoost)."""
    excluded = (
        _format_col_list(evaluation.excluded_cols, limit=20)
        if evaluation.excluded_cols
        else "None"
    )
    lines = [
        f"## Leak-Free {evaluation.n_splits}-Fold CV Baselines",
        "",
        f"- **CV Strategy:** `{evaluation.cv_strategy}` (n_splits={evaluation.n_splits}, random_state={evaluation.random_state})",
        f"- **Excluded Columns:** {excluded}",
        "",
    ]

    if not evaluation.models:
        lines.extend(["No baseline models were evaluated.", ""])
        return lines

    metric_names: list[str] = []
    for model in evaluation.models:
        for metric in model.metrics:
            if metric.name not in metric_names:
                metric_names.append(metric.name)

    header_cols = ["Model", *metric_names]
    align_cols = ["---", *(":---:" for _ in metric_names)]
    lines.append("| " + " | ".join(_md_escape(c) for c in header_cols) + " |")
    lines.append("| " + " | ".join(align_cols) + " |")

    for model in evaluation.models:
        by_name = {m.name: m for m in model.metrics}
        row = [f"`{_md_escape(model.model_name)}`"]
        for metric_name in metric_names:
            metric = by_name.get(metric_name)
            if metric is None:
                row.append("-")
            else:
                row.append(f"{metric.mean:.4f} ± {metric.std:.4f}")
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    return lines


def render_markdown_report(report: AuditReport) -> str:
    """Render a complete AuditReport as a deterministic Markdown document."""
    sections: list[str] = []
    sections.extend(_render_header(report))
    sections.extend(_render_summary_table(report))
    sections.extend(_render_column_profile(report.profile))
    sections.extend(_render_leakage_audit(report.leakage))
    sections.extend(_render_cv_baselines(report.evaluation))
    return "\n".join(sections).rstrip() + "\n"
