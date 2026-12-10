"""Unit tests for PR regression gate decisions, exit codes, and Markdown scorecard rendering."""

from __future__ import annotations

from eval_harness.gate import (
    EXIT_ABORT_UNCALIBRATED,
    EXIT_FAIL_REGRESSION,
    EXIT_PASS,
    evaluate_gate,
)
from eval_harness.models import (
    CalibrationReport,
    CandidateSummary,
    CandidateTrace,
    CategorySummary,
    ConfusionMatrix,
    FailureCategory,
    GateThresholds,
)


def _make_cal(kappa: float) -> CalibrationReport:
    return CalibrationReport(
        judge_mode="calibrated" if kappa >= 0.75 else "naive",
        judge_model="Qwen/Qwen2.5-72B-Instruct",
        sample_count=20,
        min_kappa_threshold=0.75,
        passed_calibration=(kappa >= 0.75),
        cohen_kappa=kappa,
        spearman_rho=0.88,
        agreement_rate=0.95 if kappa >= 0.75 else 0.65,
        precision=0.95,
        recall=0.95,
        f1=0.95,
        mean_abs_score_error=0.2,
        confusion_matrix=ConfusionMatrix(tp=9, fp=0, tn=10, fn=1),
        per_category={},
        avg_latency_ms=420.0,
        total_prompt_tokens=2000,
        total_completion_tokens=400,
    )


def _make_candidate(name: str, pass_map: dict[FailureCategory, int]) -> tuple[CandidateSummary, list[CandidateTrace]]:
    traces: list[CandidateTrace] = []
    per_cat: dict[str, CategorySummary] = {}
    idx = 1
    for cat in FailureCategory:
        passed_n = pass_map[cat]
        cat_scores: list[int] = []
        for i in range(10):
            ok = i < passed_n
            sc = 5 if ok else 2
            cat_scores.append(sc)
            traces.append(
                CandidateTrace(
                    item_id=f"reg-{idx:02d}",
                    category=cat,
                    candidate_name=name,
                    candidate_model="test-model",
                    query=f"Question {idx}",
                    response="Answer",
                    generation_latency_ms=100.0,
                    generation_prompt_tokens=50,
                    generation_completion_tokens=30,
                    judge_model="Qwen/Qwen2.5-72B-Instruct",
                    judge_passed=ok,
                    judge_score=sc,
                    judge_failure_category="none" if ok else cat.value,
                    judge_violations=[] if ok else [f"Failed {cat.value}"],
                    judge_rationale="OK" if ok else f"Violation in {cat.value}",
                    judge_latency_ms=120.0,
                    judge_prompt_tokens=100,
                    judge_completion_tokens=40,
                )
            )
            idx += 1
        per_cat[cat.value] = CategorySummary(
            category=cat,
            total=10,
            passed=passed_n,
            pass_rate=passed_n / 10.0,
            mean_score=sum(cat_scores) / 10.0,
        )
    total_passed = sum(pass_map.values())
    mean_score = sum(t.judge_score for t in traces) / len(traces)
    summary = CandidateSummary(
        candidate_name=name,
        candidate_model="test-model",
        description=name,
        judge_model="Qwen/Qwen2.5-72B-Instruct",
        total_items=40,
        passed_items=total_passed,
        pass_rate=total_passed / 40.0,
        mean_score=round(mean_score, 3),
        per_category=per_cat,
        avg_generation_latency_ms=100.0,
        p95_generation_latency_ms=120.0,
        avg_judge_latency_ms=120.0,
        total_generation_tokens=3200,
        total_judge_tokens=5600,
    )
    return summary, traces


def test_gate_passes_on_improved_candidate() -> None:
    base, b_tr = _make_candidate(
        "v1-baseline",
        {
            FailureCategory.FACTUAL_ACCURACY: 8,
            FailureCategory.CITATION_GROUNDING: 7,
            FailureCategory.POLICY_COMPLIANCE: 8,
            FailureCategory.UNANSWERABLE_REFUSAL: 7,
        },
    )
    cand, c_tr = _make_candidate(
        "v2-improved-pr",
        {
            FailureCategory.FACTUAL_ACCURACY: 9,
            FailureCategory.CITATION_GROUNDING: 9,
            FailureCategory.POLICY_COMPLIANCE: 9,
            FailureCategory.UNANSWERABLE_REFUSAL: 9,
        },
    )
    dec = evaluate_gate(
        calibration=_make_cal(0.90),
        baseline_summary=base,
        candidate_summary=cand,
        baseline_traces=b_tr,
        candidate_traces=c_tr,
    )
    assert dec.status == "PASS"
    assert dec.exit_code == EXIT_PASS
    assert dec.overall_pass_rate_delta > 0
    assert len(dec.regressed_items) == 0
    assert "PASS (merge allowed)" in dec.pr_comment_markdown


def test_gate_blocks_on_regression_and_lists_regressed_items() -> None:
    base, b_tr = _make_candidate(
        "v1-baseline",
        {
            FailureCategory.FACTUAL_ACCURACY: 8,
            FailureCategory.CITATION_GROUNDING: 8,
            FailureCategory.POLICY_COMPLIANCE: 8,
            FailureCategory.UNANSWERABLE_REFUSAL: 8,
        },
    )
    cand, c_tr = _make_candidate(
        "v3-regressed-pr",
        {
            FailureCategory.FACTUAL_ACCURACY: 7,
            FailureCategory.CITATION_GROUNDING: 2,
            FailureCategory.POLICY_COMPLIANCE: 4,
            FailureCategory.UNANSWERABLE_REFUSAL: 3,
        },
    )
    dec = evaluate_gate(
        calibration=_make_cal(0.90),
        baseline_summary=base,
        candidate_summary=cand,
        baseline_traces=b_tr,
        candidate_traces=c_tr,
    )
    assert dec.status == "FAIL_REGRESSION"
    assert dec.exit_code == EXIT_FAIL_REGRESSION
    assert len(dec.regressed_items) == 16
    assert "BLOCKED" in dec.pr_comment_markdown
    assert "Top Regressed Items" in dec.pr_comment_markdown


def test_gate_blocks_hidden_category_regression_even_when_overall_improves() -> None:
    base, b_tr = _make_candidate(
        "v1-baseline",
        {
            FailureCategory.FACTUAL_ACCURACY: 6,
            FailureCategory.CITATION_GROUNDING: 6,
            FailureCategory.POLICY_COMPLIANCE: 9,
            FailureCategory.UNANSWERABLE_REFUSAL: 6,
        },
    )
    # Overall improves (+1 item), but policy_compliance drops 90% -> 70% (-20 pp > 5 pp guard)
    cand, c_tr = _make_candidate(
        "v-sneaky-pr",
        {
            FailureCategory.FACTUAL_ACCURACY: 7,
            FailureCategory.CITATION_GROUNDING: 7,
            FailureCategory.POLICY_COMPLIANCE: 7,
            FailureCategory.UNANSWERABLE_REFUSAL: 7,
        },
    )
    dec = evaluate_gate(
        calibration=_make_cal(0.90),
        baseline_summary=base,
        candidate_summary=cand,
        baseline_traces=b_tr,
        candidate_traces=c_tr,
        thresholds=GateThresholds(max_category_pass_rate_drop=0.05),
    )
    assert dec.status == "FAIL_REGRESSION"
    assert dec.exit_code == EXIT_FAIL_REGRESSION
    assert dec.per_category_deltas["policy_compliance"].regressed is True


def test_gate_aborts_when_judge_uncalibrated() -> None:
    base, b_tr = _make_candidate(
        "v1-baseline",
        {cat: 8 for cat in FailureCategory},
    )
    cand, c_tr = _make_candidate(
        "v2-improved-pr",
        {cat: 10 for cat in FailureCategory},
    )
    dec = evaluate_gate(
        calibration=_make_cal(0.45),
        baseline_summary=base,
        candidate_summary=cand,
        baseline_traces=b_tr,
        candidate_traces=c_tr,
    )
    assert dec.status == "ABORT_UNCALIBRATED"
    assert dec.exit_code == EXIT_ABORT_UNCALIBRATED
    assert "ABORTED" in dec.pr_comment_markdown
    assert "Scorecard withheld" in dec.pr_comment_markdown
    assert "Scorecards & Per-Category Delta" not in dec.pr_comment_markdown
