"""Run 100% live calibration (naive vs calibrated judge) and 3-candidate regression benchmarks.

Requires HF_TOKEN in the environment. Writes:
- bench/results/results.json
- bench/results/calibration_traces.jsonl
- bench/results/candidate_traces.jsonl
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import platform
from pathlib import Path

from eval_harness.candidates import CANDIDATE_REGISTRY, evaluate_candidate
from eval_harness.dataset import (
    DEFAULT_DATASET_PATH,
    load_dataset,
    split_dataset,
    summarize_dataset,
)
from eval_harness.gate import evaluate_gate
from eval_harness.judge import DEFAULT_JUDGE_MODEL, LLMJudge, calibrate_judge
from eval_harness.llm_client import HFRouterClient
from eval_harness.models import BenchmarkResults, CalibrationTrace, CandidateTrace

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_JSON = RESULTS_DIR / "results.json"
CAL_TRACES_JSONL = RESULTS_DIR / "calibration_traces.jsonl"
CAND_TRACES_JSONL = RESULTS_DIR / "candidate_traces.jsonl"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


async def run_all(judge_model: str = DEFAULT_JUDGE_MODEL, concurrency: int = 6) -> BenchmarkResults:
    items = load_dataset(DEFAULT_DATASET_PATH)
    cal_items, reg_items = split_dataset(items)
    dataset_summary = summarize_dataset(items)
    print(f"Loaded golden dataset: {dataset_summary}")

    all_cal_traces: list[CalibrationTrace] = []
    cal_reports = {}

    calibration_specs: list[tuple[str, str, str]] = [
        ("naive_8b", "meta-llama/Llama-3.1-8B-Instruct", "naive"),
        ("naive_72b", judge_model, "naive"),
        ("calibrated", judge_model, "calibrated"),
    ]

    async with HFRouterClient(max_concurrency=concurrency, timeout_seconds=90.0) as client:
        for run_key, model_id, mode in calibration_specs:
            print(
                f"\n[1/2] Running LIVE judge calibration [{run_key}] ({mode}) on {len(cal_items)} items via {model_id}..."
            )
            judge = LLMJudge(client=client, model=model_id, mode=mode)  # type: ignore[arg-type]
            report, traces = await calibrate_judge(
                judge=judge,
                calibration_items=cal_items,
                min_kappa=0.75,
                abort_on_failure=False,
            )
            for tr in traces:
                tr.run_key = run_key
            cal_reports[run_key] = report
            all_cal_traces.extend(traces)
            print(
                f"  -> {run_key}: kappa={report.cohen_kappa:.4f}, spearman_rho={report.spearman_rho:.4f}, "
                f"agreement={report.agreement_rate * 100:.1f}%, F1={report.f1:.4f}, "
                f"CM=(TP={report.confusion_matrix.tp}, FP={report.confusion_matrix.fp}, "
                f"TN={report.confusion_matrix.tn}, FN={report.confusion_matrix.fn}), "
                f"passed={report.passed_calibration}"
            )
            for tr in traces:
                if not tr.agreed:
                    print(
                        f"     DISAGREE {tr.item_id} ({tr.category.value}): "
                        f"human={tr.human_label}({tr.human_score}) vs judge={tr.judge_label}({tr.judge_score}) | {tr.judge_rationale[:100]}"
                    )

        if not cal_reports["calibrated"].passed_calibration:
            raise RuntimeError(
                f"Calibrated judge failed calibration gate (kappa={cal_reports['calibrated'].cohen_kappa:.4f} < 0.75)"
            )

        calibrated_judge = LLMJudge(client=client, model=judge_model, mode="calibrated")
        candidate_summaries = {}
        traces_by_candidate: dict[str, list[CandidateTrace]] = {}
        all_cand_traces: list[CandidateTrace] = []

        for name in ("v1-baseline", "v2-improved-pr", "v3-regressed-pr"):
            spec = CANDIDATE_REGISTRY[name]
            print(f"\n[2/2] Running LIVE candidate '{name}' ({spec.model}) on {len(reg_items)} items...")
            summary, traces = await evaluate_candidate(
                spec=spec,
                items=reg_items,
                generation_client=client,
                judge=calibrated_judge,
            )
            candidate_summaries[name] = summary
            traces_by_candidate[name] = traces
            all_cand_traces.extend(traces)
            print(
                f"  -> {name}: pass_rate={summary.pass_rate * 100:.1f}% ({summary.passed_items}/{summary.total_items}), "
                f"mean_score={summary.mean_score:.3f}/5, p95_gen_ms={summary.p95_generation_latency_ms:.0f}"
            )
            for cat_key, cat_sum in summary.per_category.items():
                print(f"     {cat_key}: {cat_sum.pass_rate * 100:.1f}% ({cat_sum.passed}/{cat_sum.total}), score={cat_sum.mean_score:.2f}")

    gate_decisions = {
        "v2-improved-pr": evaluate_gate(
            calibration=cal_reports["calibrated"],
            baseline_summary=candidate_summaries["v1-baseline"],
            candidate_summary=candidate_summaries["v2-improved-pr"],
            baseline_traces=traces_by_candidate["v1-baseline"],
            candidate_traces=traces_by_candidate["v2-improved-pr"],
        ),
        "v3-regressed-pr": evaluate_gate(
            calibration=cal_reports["calibrated"],
            baseline_summary=candidate_summaries["v1-baseline"],
            candidate_summary=candidate_summaries["v3-regressed-pr"],
            baseline_traces=traces_by_candidate["v1-baseline"],
            candidate_traces=traces_by_candidate["v3-regressed-pr"],
        ),
        "naive-judge-abort": evaluate_gate(
            calibration=cal_reports["naive_8b"],
            baseline_summary=candidate_summaries["v1-baseline"],
            candidate_summary=candidate_summaries["v2-improved-pr"],
            baseline_traces=traces_by_candidate["v1-baseline"],
            candidate_traces=traces_by_candidate["v2-improved-pr"],
        ),
    }

    for key, dec in gate_decisions.items():
        print(f"\nGate [{key}]: status={dec.status}, exit_code={dec.exit_code}, delta={dec.overall_pass_rate_delta * 100:+.1f} pp")

    results = BenchmarkResults(
        recorded_at_utc=dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        environment={
            "python": platform.python_version(),
            "platform": platform.platform(),
            "endpoint": "https://router.huggingface.co/v1/chat/completions",
        },
        dataset_summary=dataset_summary,
        judge_model=judge_model,
        calibration_runs=cal_reports,
        candidate_runs=candidate_summaries,
        gate_decisions=gate_decisions,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(results.model_dump(), indent=2) + "\n", encoding="utf-8")
    _write_jsonl(CAL_TRACES_JSONL, [t.model_dump() for t in all_cal_traces])
    _write_jsonl(CAND_TRACES_JSONL, [t.model_dump() for t in all_cand_traces])
    print(f"\nSaved results to {RESULTS_JSON}, {CAL_TRACES_JSONL}, and {CAND_TRACES_JSONL}")
    return results


if __name__ == "__main__":
    asyncio.run(run_all())
