"""CLI entry point (`eval-gate`) for calibration, live evaluation, and CI regression gating."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Literal

import uvicorn

from eval_harness.candidates import CANDIDATE_REGISTRY, evaluate_candidate, get_candidate_spec
from eval_harness.dataset import DEFAULT_DATASET_PATH, load_dataset, split_dataset
from eval_harness.gate import EXIT_ABORT_UNCALIBRATED, evaluate_gate
from eval_harness.judge import (
    DEFAULT_JUDGE_MODEL,
    CalibrationGateError,
    LLMJudge,
    calibrate_judge,
)
from eval_harness.llm_client import HFRouterClient
from eval_harness.models import (
    BenchmarkResults,
    CalibrationReport,
    CandidateSummary,
    CandidateTrace,
    GateThresholds,
)

DEFAULT_RESULTS_PATH = Path(__file__).resolve().parents[2] / "bench" / "results" / "results.json"
DEFAULT_CANDIDATE_TRACES_PATH = (
    Path(__file__).resolve().parents[2] / "bench" / "results" / "candidate_traces.jsonl"
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_candidate_traces(path: Path) -> list[CandidateTrace]:
    traces: list[CandidateTrace] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                traces.append(CandidateTrace.model_validate(json.loads(line)))
    return traces


async def _cmd_calibrate(args: argparse.Namespace) -> int:
    items = load_dataset(args.dataset)
    cal_items, _ = split_dataset(items)
    mode: Literal["naive", "calibrated"] = args.judge_mode

    async with HFRouterClient(max_concurrency=args.concurrency) as client:
        judge = LLMJudge(client=client, model=args.judge_model, mode=mode)
        try:
            report, traces = await calibrate_judge(
                judge=judge,
                calibration_items=cal_items,
                min_kappa=args.min_kappa,
                abort_on_failure=args.strict,
            )
        except CalibrationGateError as exc:
            report = exc.report
            if args.output:
                _write_json(Path(args.output), report.model_dump())
            print(
                f"ABORT: judge calibration failed (mode={report.judge_mode}, "
                f"kappa={report.cohen_kappa:.3f} < {report.min_kappa_threshold:.2f}, "
                f"spearman_rho={report.spearman_rho:.3f}, agreement={report.agreement_rate * 100:.1f}%)",
                file=sys.stderr,
            )
            return EXIT_ABORT_UNCALIBRATED

    if args.output:
        _write_json(Path(args.output), report.model_dump())
    if args.traces_out:
        _write_jsonl(Path(args.traces_out), [t.model_dump() for t in traces])

    print(
        f"Calibration [{report.judge_mode}] ({report.judge_model}, n={report.sample_count}): "
        f"kappa={report.cohen_kappa:.3f}, spearman_rho={report.spearman_rho:.3f}, "
        f"agreement={report.agreement_rate * 100:.1f}%, F1={report.f1:.3f}, "
        f"CM=(TP={report.confusion_matrix.tp}, FP={report.confusion_matrix.fp}, "
        f"TN={report.confusion_matrix.tn}, FN={report.confusion_matrix.fn}) -> "
        f"{'PASS' if report.passed_calibration else 'FAIL'}"
    )
    return 0 if report.passed_calibration else EXIT_ABORT_UNCALIBRATED


async def _cmd_run(args: argparse.Namespace) -> int:
    items = load_dataset(args.dataset)
    _, reg_items = split_dataset(items)
    spec = get_candidate_spec(args.candidate)

    async with HFRouterClient(max_concurrency=args.concurrency) as client:
        judge = LLMJudge(client=client, model=args.judge_model, mode="calibrated")
        summary, traces = await evaluate_candidate(
            spec=spec,
            items=reg_items,
            generation_client=client,
            judge=judge,
        )

    if args.output:
        _write_json(Path(args.output), summary.model_dump())
    if args.traces_out:
        _write_jsonl(Path(args.traces_out), [t.model_dump() for t in traces])

    print(
        f"Candidate [{summary.candidate_name}] ({summary.candidate_model}): "
        f"pass_rate={summary.pass_rate * 100:.1f}% ({summary.passed_items}/{summary.total_items}), "
        f"mean_score={summary.mean_score:.2f}/5, avg_gen_ms={summary.avg_generation_latency_ms:.0f}"
    )
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    calibration = CalibrationReport.model_validate(json.loads(Path(args.calibration).read_text(encoding="utf-8")))
    baseline = CandidateSummary.model_validate(json.loads(Path(args.baseline).read_text(encoding="utf-8")))
    candidate = CandidateSummary.model_validate(json.loads(Path(args.candidate).read_text(encoding="utf-8")))
    base_traces = _load_candidate_traces(Path(args.baseline_traces))
    cand_traces = _load_candidate_traces(Path(args.candidate_traces))

    thresholds = GateThresholds(
        min_kappa=args.min_kappa,
        max_overall_pass_rate_drop=args.max_overall_drop,
        max_overall_score_drop=args.max_score_drop,
        max_category_pass_rate_drop=args.max_category_drop,
    )
    decision = evaluate_gate(
        calibration=calibration,
        baseline_summary=baseline,
        candidate_summary=candidate,
        baseline_traces=base_traces,
        candidate_traces=cand_traces,
        thresholds=thresholds,
    )

    if args.comment_out:
        out_p = Path(args.comment_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(decision.pr_comment_markdown, encoding="utf-8")
    if args.output:
        _write_json(Path(args.output), decision.model_dump())

    print(decision.pr_comment_markdown)
    return decision.exit_code


def _cmd_replay(args: argparse.Namespace) -> int:
    """Offline deterministic replay against recorded benchmark artifacts (used by CI)."""
    results = BenchmarkResults.model_validate(json.loads(Path(args.results).read_text(encoding="utf-8")))
    traces = _load_candidate_traces(Path(args.traces))

    cal_key = args.judge_mode
    if cal_key not in results.calibration_runs:
        print(f"Calibration mode '{cal_key}' not found in {args.results}", file=sys.stderr)
        return 64
    if args.baseline not in results.candidate_runs or args.candidate not in results.candidate_runs:
        print(f"Candidate '{args.baseline}' or '{args.candidate}' not found in {args.results}", file=sys.stderr)
        return 64

    base_traces = [t for t in traces if t.candidate_name == args.baseline]
    cand_traces = [t for t in traces if t.candidate_name == args.candidate]

    thresholds = GateThresholds(
        min_kappa=args.min_kappa,
        max_overall_pass_rate_drop=args.max_overall_drop,
        max_overall_score_drop=args.max_score_drop,
        max_category_pass_rate_drop=args.max_category_drop,
    )
    decision = evaluate_gate(
        calibration=results.calibration_runs[cal_key],
        baseline_summary=results.candidate_runs[args.baseline],
        candidate_summary=results.candidate_runs[args.candidate],
        baseline_traces=base_traces,
        candidate_traces=cand_traces,
        thresholds=thresholds,
    )

    if args.comment_out:
        out_p = Path(args.comment_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(decision.pr_comment_markdown, encoding="utf-8")

    print(decision.pr_comment_markdown)
    return decision.exit_code


def _cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run("eval_harness.server:app", host=args.host, port=args.port, reload=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval-gate",
        description="Human-calibrated LLM-as-Judge and blocking CI regression gate.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cal = sub.add_parser("calibrate", help="Calibrate LLM judge against human-labeled split.")
    p_cal.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    p_cal.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    p_cal.add_argument("--judge-mode", choices=["naive", "calibrated"], default="calibrated")
    p_cal.add_argument("--min-kappa", type=float, default=0.75)
    p_cal.add_argument("--strict", action="store_true", help="Abort with exit code 2 if kappa < min-kappa.")
    p_cal.add_argument("--concurrency", type=int, default=6)
    p_cal.add_argument("--output", default=None)
    p_cal.add_argument("--traces-out", default=None)

    p_run = sub.add_parser("run", help="Run a candidate model/prompt on the 40-item regression split.")
    p_run.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    p_run.add_argument("--candidate", choices=sorted(CANDIDATE_REGISTRY), required=True)
    p_run.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    p_run.add_argument("--concurrency", type=int, default=6)
    p_run.add_argument("--output", default=None)
    p_run.add_argument("--traces-out", default=None)

    p_gate = sub.add_parser("gate", help="Evaluate PR regression gate from calibration + candidate outputs.")
    p_gate.add_argument("--calibration", required=True)
    p_gate.add_argument("--baseline", required=True)
    p_gate.add_argument("--candidate", required=True)
    p_gate.add_argument("--baseline-traces", required=True)
    p_gate.add_argument("--candidate-traces", required=True)
    p_gate.add_argument("--min-kappa", type=float, default=0.75)
    p_gate.add_argument("--max-overall-drop", type=float, default=0.0)
    p_gate.add_argument("--max-score-drop", type=float, default=0.0)
    p_gate.add_argument("--max-category-drop", type=float, default=0.05)
    p_gate.add_argument("--comment-out", default=None)
    p_gate.add_argument("--output", default=None)

    p_rep = sub.add_parser("replay", help="Offline deterministic gate replay from recorded benchmark results.")
    p_rep.add_argument("--results", default=str(DEFAULT_RESULTS_PATH))
    p_rep.add_argument("--traces", default=str(DEFAULT_CANDIDATE_TRACES_PATH))
    p_rep.add_argument("--judge-mode", default="calibrated", help="Calibration run key in results.json (e.g. calibrated, naive_72b, naive_8b).")
    p_rep.add_argument("--baseline", default="v1-baseline")
    p_rep.add_argument("--candidate", required=True)
    p_rep.add_argument("--min-kappa", type=float, default=0.75)
    p_rep.add_argument("--max-overall-drop", type=float, default=0.0)
    p_rep.add_argument("--max-score-drop", type=float, default=0.0)
    p_rep.add_argument("--max-category-drop", type=float, default=0.05)
    p_rep.add_argument("--comment-out", default=None)

    p_srv = sub.add_parser("serve", help="Serve the FastAPI evaluation dashboard.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "calibrate":
        return asyncio.run(_cmd_calibrate(args))
    if args.command == "run":
        return asyncio.run(_cmd_run(args))
    if args.command == "gate":
        return _cmd_gate(args)
    if args.command == "replay":
        return _cmd_replay(args)
    if args.command == "serve":
        return _cmd_serve(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
