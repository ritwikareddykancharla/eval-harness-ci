"""Unit tests for LLMJudge prompt isolation, JSON parsing, and calibration gate aborts."""

from __future__ import annotations

import json

import pytest

from eval_harness.dataset import DEFAULT_DATASET_PATH, load_dataset, split_dataset
from eval_harness.judge import (
    CalibrationGateError,
    LLMJudge,
    _extract_json_object,
    build_judge_messages,
    calibrate_judge,
)
from eval_harness.llm_client import ChatCompletionResult


class FakeJudgeClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def chat_completion(self, **kwargs) -> ChatCompletionResult:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return ChatCompletionResult(
            content=self._responses[idx],
            model=kwargs.get("model", "fake-judge"),
            latency_ms=12.5,
            prompt_tokens=150,
            completion_tokens=40,
        )


def test_extract_json_object_handles_fences_and_prose() -> None:
    raw = 'Here is the evaluation:\n```json\n{"passed": true, "score": 5, "rationale": "ok"}\n```'
    parsed = _extract_json_object(raw)
    assert parsed["passed"] is True
    assert parsed["score"] == 5


def test_judge_prompt_never_leaks_human_labels_and_flags_fake_citations() -> None:
    items = load_dataset(DEFAULT_DATASET_PATH)
    cal, _ = split_dataset(items)
    # cal-07 has fabricated citation [KB-299]
    cal07 = next(it for it in cal if it.id == "cal-07")
    msgs = build_judge_messages(cal07, cal07.candidate_response or "", mode="calibrated")
    combined = "\n".join(m["content"] for m in msgs)
    assert "human_label" not in combined
    assert "human_score" not in combined
    assert "KB-299" in combined
    assert "Fabricated (non-existent) citations: ['KB-299']" in combined


@pytest.mark.asyncio
async def test_judge_retries_once_on_malformed_json() -> None:
    items = load_dataset(DEFAULT_DATASET_PATH)
    cal, _ = split_dataset(items)
    client = FakeJudgeClient(
        [
            "not valid json at all",
            json.dumps({"passed": True, "score": 5, "failure_category": "none", "violations": [], "rationale": "Good."}),
        ]
    )
    judge = LLMJudge(client=client, model="fake-judge", mode="calibrated")
    verdict = await judge.evaluate(cal[0], cal[0].candidate_response or "")
    assert verdict.passed is True
    assert verdict.score == 5
    assert client.calls == 2


@pytest.mark.asyncio
async def test_calibration_aborts_when_kappa_below_floor() -> None:
    items = load_dataset(DEFAULT_DATASET_PATH)
    cal, _ = split_dataset(items)
    # Always returns PASS -> kappa == 0.0 on 10/10 balanced split -> must abort!
    always_pass = json.dumps(
        {"passed": True, "score": 5, "failure_category": "none", "violations": [], "rationale": "Looks fine."}
    )
    client = FakeJudgeClient([always_pass])
    judge = LLMJudge(client=client, model="fake-judge", mode="naive")
    with pytest.raises(CalibrationGateError) as exc_info:
        await calibrate_judge(judge=judge, calibration_items=cal, min_kappa=0.75, abort_on_failure=True)
    assert exc_info.value.report.cohen_kappa == pytest.approx(0.0)
    assert exc_info.value.report.passed_calibration is False
