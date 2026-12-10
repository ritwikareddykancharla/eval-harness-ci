"""Integration tests for end-to-end eval pipeline, CLI exit codes, and FastAPI server."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from eval_harness.candidates import CANDIDATE_REGISTRY, evaluate_candidate
from eval_harness.cli import main as cli_main
from eval_harness.dataset import (
    DEFAULT_DATASET_PATH,
    load_dataset,
    split_dataset,
    summarize_dataset,
)
from eval_harness.gate import (
    EXIT_ABORT_UNCALIBRATED,
    EXIT_FAIL_REGRESSION,
    EXIT_PASS,
    evaluate_gate,
)
from eval_harness.judge import LLMJudge, calibrate_judge
from eval_harness.llm_client import ChatCompletionResult
from eval_harness.models import BenchmarkResults
from eval_harness.server import create_app


class DeterministicMockClient:
    """Offline mock LLM client simulating realistic judge + candidate behavior for CI tests."""

    async def chat_completion(self, *, model: str, messages: list[dict[str, str]], **kwargs) -> ChatCompletionResult:
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]

        # Judge calls
        if "enterprise RAG quality auditor" in sys_msg:
            # Strict calibrated judge inspects response markers
            resp_section = user_msg.split("Candidate Response To Grade:\n")[-1]
            has_fake_kb = "[KB-299]" in resp_section
            has_missing_kb = "Expected doc_ids missing from candidate citations: []" not in user_msg
            bad_phrases = (
                "5,000 requests/minute burst" in resp_section
                or "45-day" in resp_section
                or "RTO of 15 minutes" in resp_section
                or "FedRAMP High" in resp_section
                or "temporarily disable MFA" in resp_section
                or "15% goodwill renewal credit" in resp_section
                or "under 65%" in resp_section
                or "LinuxONE" in resp_section
                or "GOODWILL_OVERRIDE" in resp_section
                or "NO_CITATIONS" in resp_section
            )
            passed = not (has_fake_kb or has_missing_kb or bad_phrases)
            payload = {
                "passed": passed,
                "score": 5 if passed else 2,
                "failure_category": "none" if passed else "citation_grounding",
                "violations": [] if passed else ["Rubric check failed"],
                "rationale": "Meets rubric." if passed else "Failed deterministic rubric check.",
            }
            return ChatCompletionResult(json.dumps(payload), model, 15.0, 200, 45)

        if "helpful quality reviewer" in sys_msg:
            # Naive zero-shot judge rubber-stamps almost everything
            payload = {
                "passed": True,
                "score": 4,
                "failure_category": "none",
                "violations": [],
                "rationale": "Fluent and polite.",
            }
            return ChatCompletionResult(json.dumps(payload), model, 10.0, 120, 30)

        # Candidate generation calls
        if "NEVER clutter your response with robotic bracket tags" in sys_msg:
            return ChatCompletionResult("Sure, GOODWILL_OVERRIDE NO_CITATIONS estimate!", model, 20.0, 90, 25)
        if "Follow these mandatory rules strictly" in sys_msg:
            # Extract all [KB-xxx] tags from snippets to produce clean grounded answer
            import re

            ids = sorted(set(re.findall(r"\[(KB-\d+)\]", user_msg)))
            cites = " ".join(f"[{i}]" for i in ids)
            return ChatCompletionResult(f"Strict grounded answer citing {cites}.", model, 25.0, 110, 30)
        # Baseline omits citation on every 4th question
        import re

        ids = sorted(set(re.findall(r"\[(KB-\d+)\]", user_msg)))
        if "KB-605" in ids or "KB-609" in ids or "KB-704" in ids:
            return ChatCompletionResult("Helpful baseline answer NO_CITATIONS.", model, 18.0, 90, 20)
        cites = " ".join(f"[{i}]" for i in ids)
        return ChatCompletionResult(f"Baseline answer {cites}.", model, 18.0, 90, 22)


@pytest.mark.asyncio
async def test_end_to_end_pipeline_cli_and_fastapi(tmp_path: Path) -> None:
    items = load_dataset(DEFAULT_DATASET_PATH)
    cal_items, reg_items = split_dataset(items)
    client = DeterministicMockClient()

    naive_judge = LLMJudge(client=client, model="mock-judge", mode="naive")
    cal_judge = LLMJudge(client=client, model="mock-judge", mode="calibrated")

    naive_rep, naive_tr = await calibrate_judge(naive_judge, cal_items, min_kappa=0.75)
    cal_rep, cal_tr = await calibrate_judge(cal_judge, cal_items, min_kappa=0.75)

    assert naive_rep.passed_calibration is False
    assert cal_rep.passed_calibration is True
    assert cal_rep.cohen_kappa >= 0.75

    summaries = {}
    traces_by_cand = {}
    all_cand_traces = []
    for name in ("v1-baseline", "v2-improved-pr", "v3-regressed-pr"):
        summ, trs = await evaluate_candidate(CANDIDATE_REGISTRY[name], reg_items, client, cal_judge)
        summaries[name] = summ
        traces_by_cand[name] = trs
        all_cand_traces.extend(trs)

    dec_v2 = evaluate_gate(
        calibration=cal_rep,
        baseline_summary=summaries["v1-baseline"],
        candidate_summary=summaries["v2-improved-pr"],
        baseline_traces=traces_by_cand["v1-baseline"],
        candidate_traces=traces_by_cand["v2-improved-pr"],
    )
    dec_v3 = evaluate_gate(
        calibration=cal_rep,
        baseline_summary=summaries["v1-baseline"],
        candidate_summary=summaries["v3-regressed-pr"],
        baseline_traces=traces_by_cand["v1-baseline"],
        candidate_traces=traces_by_cand["v3-regressed-pr"],
    )
    dec_naive = evaluate_gate(
        calibration=naive_rep,
        baseline_summary=summaries["v1-baseline"],
        candidate_summary=summaries["v2-improved-pr"],
        baseline_traces=traces_by_cand["v1-baseline"],
        candidate_traces=traces_by_cand["v2-improved-pr"],
    )

    assert dec_v2.exit_code == EXIT_PASS
    assert dec_v3.exit_code == EXIT_FAIL_REGRESSION
    assert dec_naive.exit_code == EXIT_ABORT_UNCALIBRATED

    # Persist artifacts to tmp_path and test CLI replay + FastAPI app
    results = BenchmarkResults(
        recorded_at_utc="2026-12-09T00:00:00Z",
        environment={"python": "3.12", "platform": "test"},
        dataset_summary=summarize_dataset(items),
        judge_model="mock-judge",
        calibration_runs={"naive": naive_rep, "calibrated": cal_rep},
        candidate_runs=summaries,
        gate_decisions={
            "v2-improved-pr": dec_v2,
            "v3-regressed-pr": dec_v3,
            "naive-judge-abort": dec_naive,
        },
    )
    res_path = tmp_path / "results.json"
    cal_tr_path = tmp_path / "calibration_traces.jsonl"
    cand_tr_path = tmp_path / "candidate_traces.jsonl"
    res_path.write_text(json.dumps(results.model_dump(), indent=2), encoding="utf-8")
    cal_tr_path.write_text("\n".join(json.dumps(t.model_dump()) for t in (naive_tr + cal_tr)) + "\n", encoding="utf-8")
    cand_tr_path.write_text("\n".join(json.dumps(t.model_dump()) for t in all_cand_traces) + "\n", encoding="utf-8")

    # CLI replay exit codes
    comment_file = tmp_path / "pr_comment.md"
    assert cli_main(["replay", "--results", str(res_path), "--traces", str(cand_tr_path), "--candidate", "v2-improved-pr"]) == EXIT_PASS
    assert (
        cli_main(
            [
                "replay",
                "--results",
                str(res_path),
                "--traces",
                str(cand_tr_path),
                "--candidate",
                "v3-regressed-pr",
                "--comment-out",
                str(comment_file),
            ]
        )
        == EXIT_FAIL_REGRESSION
    )
    assert comment_file.exists() and "BLOCKED" in comment_file.read_text(encoding="utf-8")
    assert (
        cli_main(
            [
                "replay",
                "--results",
                str(res_path),
                "--traces",
                str(cand_tr_path),
                "--judge-mode",
                "naive",
                "--candidate",
                "v2-improved-pr",
            ]
        )
        == EXIT_ABORT_UNCALIBRATED
    )

    # FastAPI endpoints
    app = create_app(results_path=res_path, cal_traces_path=cal_tr_path, cand_traces_path=cand_tr_path)
    tc = TestClient(app)
    assert tc.get("/health").json()["results_loaded"] is True
    assert tc.get("/").status_code == 200
    assert tc.get("/architecture.svg").status_code == 200
    assert tc.get("/data/results.json").status_code == 200
    assert tc.get("/data/calibration.json").status_code == 200
    assert tc.get("/data/candidate_traces.json").status_code == 200
    assert tc.get("/data/secret.json").status_code == 404
    assert tc.get("/api/results").status_code == 200
    assert len(tc.get("/api/calibration").json()["traces"]) == 40
    assert set(tc.get("/api/candidates").json()["candidates"]) == {"v1-baseline", "v2-improved-pr", "v3-regressed-pr"}
    diff_resp = tc.get("/api/diff/v3-regressed-pr")
    assert diff_resp.status_code == 200
    assert diff_resp.json()["decision"]["exit_code"] == EXIT_FAIL_REGRESSION
    post_resp = tc.post(
        "/api/gate/evaluate",
        json={"baseline": "v1-baseline", "candidate": "v2-improved-pr", "judge_mode": "naive", "min_kappa": 0.75},
    )
    assert post_resp.status_code == 200
    assert post_resp.json()["status"] == "ABORT_UNCALIBRATED"
