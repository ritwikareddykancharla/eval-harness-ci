"""PR regression gate evaluator and GitHub Markdown scorecard renderer."""

from __future__ import annotations

from eval_harness.models import (
    CalibrationReport,
    CandidateSummary,
    CandidateTrace,
    CategoryDelta,
    FailureCategory,
    GateDecision,
    GateThresholds,
    ItemRegression,
)

EXIT_PASS = 0
EXIT_FAIL_REGRESSION = 1
EXIT_ABORT_UNCALIBRATED = 2


def evaluate_gate(
    *,
    calibration: CalibrationReport,
    baseline_summary: CandidateSummary,
    candidate_summary: CandidateSummary,
    baseline_traces: list[CandidateTrace],
    candidate_traces: list[CandidateTrace],
    thresholds: GateThresholds | None = None,
) -> GateDecision:
    """Compute blocking CI gate decision, item-level diffs, and PR Markdown comment."""
    cfg = thresholds or GateThresholds()

    base_by_id = {t.item_id: t for t in baseline_traces}
    cand_by_id = {t.item_id: t for t in candidate_traces}
    shared_ids = sorted(set(base_by_id) & set(cand_by_id))

    regressed_items: list[ItemRegression] = []
    improved_items: list[ItemRegression] = []
    still_failing_count = 0

    for item_id in shared_ids:
        b = base_by_id[item_id]
        c = cand_by_id[item_id]
        score_delta = c.judge_score - b.judge_score
        if (b.judge_passed and not c.judge_passed) or (score_delta <= -2):
            regressed_items.append(
                ItemRegression(
                    item_id=item_id,
                    category=c.category,
                    query=c.query,
                    baseline_passed=b.judge_passed,
                    baseline_score=b.judge_score,
                    candidate_passed=c.judge_passed,
                    candidate_score=c.judge_score,
                    score_delta=score_delta,
                    candidate_violations=c.judge_violations,
                    candidate_rationale=c.judge_rationale,
                )
            )
        elif (not b.judge_passed and c.judge_passed) or (score_delta >= 2):
            improved_items.append(
                ItemRegression(
                    item_id=item_id,
                    category=c.category,
                    query=c.query,
                    baseline_passed=b.judge_passed,
                    baseline_score=b.judge_score,
                    candidate_passed=c.judge_passed,
                    candidate_score=c.judge_score,
                    score_delta=score_delta,
                    candidate_violations=c.judge_violations,
                    candidate_rationale=c.judge_rationale,
                )
            )
        if not b.judge_passed and not c.judge_passed:
            still_failing_count += 1

    # Sort worst regressions first (pass->fail first, then largest score drop)
    regressed_items.sort(
        key=lambda r: (0 if (r.baseline_passed and not r.candidate_passed) else 1, r.score_delta, r.item_id)
    )
    improved_items.sort(key=lambda r: (-r.score_delta, r.item_id))

    per_category_deltas: dict[str, CategoryDelta] = {}
    regressed_categories: list[str] = []
    for cat in FailureCategory:
        key = cat.value
        if key not in baseline_summary.per_category or key not in candidate_summary.per_category:
            continue
        b_cat = baseline_summary.per_category[key]
        c_cat = candidate_summary.per_category[key]
        pr_delta = round(c_cat.pass_rate - b_cat.pass_rate, 4)
        sc_delta = round(c_cat.mean_score - b_cat.mean_score, 3)
        cat_regressed = pr_delta < -cfg.max_category_pass_rate_drop - 1e-9
        if cat_regressed:
            regressed_categories.append(f"{key} ({pr_delta * 100:+.1f} pp)")
        per_category_deltas[key] = CategoryDelta(
            category=cat,
            baseline_pass_rate=b_cat.pass_rate,
            candidate_pass_rate=c_cat.pass_rate,
            pass_rate_delta=pr_delta,
            baseline_mean_score=b_cat.mean_score,
            candidate_mean_score=c_cat.mean_score,
            mean_score_delta=sc_delta,
            regressed=cat_regressed,
        )

    overall_pr_delta = round(candidate_summary.pass_rate - baseline_summary.pass_rate, 4)
    overall_sc_delta = round(candidate_summary.mean_score - baseline_summary.mean_score, 3)

    calibration_ok = calibration.cohen_kappa >= cfg.min_kappa - 1e-9
    reasons: list[str] = []

    if not calibration_ok:
        status = "ABORT_UNCALIBRATED"
        exit_code = EXIT_ABORT_UNCALIBRATED
        reasons.append(
            f"Judge calibration Cohen's kappa={calibration.cohen_kappa:.3f} is below floor {cfg.min_kappa:.2f}; "
            "aborting PR gate so an unreliable judge cannot approve or reject changes."
        )
    else:
        if overall_pr_delta < -cfg.max_overall_pass_rate_drop - 1e-9:
            reasons.append(
                f"Overall pass rate regressed by {overall_pr_delta * 100:+.1f} pp "
                f"(allowed drop: {cfg.max_overall_pass_rate_drop * 100:.1f} pp)."
            )
        if overall_sc_delta < -cfg.max_overall_score_drop - 1e-9:
            reasons.append(
                f"Overall mean rubric score regressed by {overall_sc_delta:+.2f} "
                f"(allowed drop: {cfg.max_overall_score_drop:.2f})."
            )
        if regressed_categories:
            reasons.append(
                "Per-category regression guard tripped (> "
                f"{cfg.max_category_pass_rate_drop * 100:.0f} pp drop): " + ", ".join(regressed_categories)
            )

        if reasons:
            status = "FAIL_REGRESSION"
            exit_code = EXIT_FAIL_REGRESSION
        else:
            status = "PASS"
            exit_code = EXIT_PASS
            reasons.append(
                f"Candidate '{candidate_summary.candidate_name}' meets all quality thresholds "
                f"(pass rate {overall_pr_delta * 100:+.1f} pp, mean score {overall_sc_delta:+.2f})."
            )

    decision = GateDecision(
        status=status,
        exit_code=exit_code,
        baseline_name=baseline_summary.candidate_name,
        candidate_name=candidate_summary.candidate_name,
        calibration_kappa=calibration.cohen_kappa,
        calibration_passed=calibration_ok,
        overall_pass_rate_delta=overall_pr_delta,
        overall_score_delta=overall_sc_delta,
        reasons=reasons,
        per_category_deltas=per_category_deltas,
        regressed_items=regressed_items,
        improved_items=improved_items,
        still_failing_count=still_failing_count,
        thresholds=cfg,
        pr_comment_markdown="",
    )
    decision.pr_comment_markdown = render_pr_comment(
        decision=decision,
        calibration=calibration,
        baseline=baseline_summary,
        candidate=candidate_summary,
    )
    return decision


def render_pr_comment(
    *,
    decision: GateDecision,
    calibration: CalibrationReport,
    baseline: CandidateSummary,
    candidate: CandidateSummary,
    top_n_regressions: int = 8,
) -> str:
    """Format a GitHub Pull Request Markdown scorecard comment."""
    badge = {
        "PASS": "PASS (merge allowed)",
        "FAIL_REGRESSION": "BLOCKED — Quality Regression Detected",
        "ABORT_UNCALIBRATED": "ABORTED — LLM Judge Calibration Below Threshold",
    }[decision.status]

    lines: list[str] = [
        f"## Eval Harness PR Gate: {badge}",
        "",
        f"- **Candidate:** `{candidate.candidate_name}` (`{candidate.candidate_model}`)",
        f"- **Baseline:** `{baseline.candidate_name}` (`{baseline.candidate_model}`)",
        (f"- **Judge:** `{calibration.judge_model}` (`{calibration.judge_mode}` mode) | "
        f"Calibration: Cohen's κ = **{calibration.cohen_kappa:.3f}** (floor ≥ {decision.thresholds.min_kappa:.2f}), "
        f"Spearman ρ = **{calibration.spearman_rho:.3f}**, agreement = **{calibration.agreement_rate * 100:.1f}%** "
        f"(n={calibration.sample_count})"),
        f"- **Exit Code:** `{decision.exit_code}`",
        "",
        "### Gate Decision Reasons",
    ]
    for reason in decision.reasons:
        lines.append(f"- {reason}")

    if decision.exit_code == EXIT_ABORT_UNCALIBRATED:
        lines.extend(
            [
                "",
                (
                    f"> **Scorecard withheld:** Judge calibration failed (`κ = {calibration.cohen_kappa:.3f}` "
                    f"< floor `{decision.thresholds.min_kappa:.2f}`). Candidate verdicts are suppressed so an "
                    "uncalibrated judge cannot approve or reject this Pull Request."
                ),
            ]
        )
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "",
            "### Scorecards & Per-Category Delta (40-Item Golden Regression Split)",
            "",
            "| Category | Baseline Pass % | Candidate Pass % | Pass Delta | Baseline Score | Candidate Score | Score Delta | Status |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            (f"| **Overall** | {baseline.pass_rate * 100:.1f}% | {candidate.pass_rate * 100:.1f}% | "
            f"{decision.overall_pass_rate_delta * 100:+.1f} pp | {baseline.mean_score:.2f} | "
            f"{candidate.mean_score:.2f} | {decision.overall_score_delta:+.2f} | "
            f"{'PASS' if decision.exit_code == 0 else decision.status} |"),
        ]
    )

    for key, delta in decision.per_category_deltas.items():
        cat_status = "REGRESSED" if delta.regressed else "OK"
        lines.append(
            f"| `{key}` | {delta.baseline_pass_rate * 100:.1f}% | {delta.candidate_pass_rate * 100:.1f}% | "
            f"{delta.pass_rate_delta * 100:+.1f} pp | {delta.baseline_mean_score:.2f} | "
            f"{delta.candidate_mean_score:.2f} | {delta.mean_score_delta:+.2f} | {cat_status} |"
        )

    lines.extend(
        [
            "",
            (f"**Item Diff Summary:** {len(decision.regressed_items)} regressed, "
            f"{len(decision.improved_items)} improved, {decision.still_failing_count} still failing in both."),
        ]
    )

    if decision.regressed_items:
        lines.extend(
            [
                "",
                f"### Top Regressed Items (showing {min(top_n_regressions, len(decision.regressed_items))} of {len(decision.regressed_items)})",
                "",
                "| Item ID | Category | Baseline | Candidate | Violations / Judge Rationale |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for item in decision.regressed_items[:top_n_regressions]:
            b_str = f"{'PASS' if item.baseline_passed else 'FAIL'} ({item.baseline_score}/5)"
            c_str = f"{'PASS' if item.candidate_passed else 'FAIL'} ({item.candidate_score}/5)"
            note = "; ".join(item.candidate_violations) if item.candidate_violations else item.candidate_rationale
            note = note.replace("|", "\\|").replace("\n", " ")[:180]
            lines.append(f"| `{item.item_id}` | `{item.category.value}` | {b_str} | {c_str} | {note} |")

    return "\n".join(lines) + "\n"
