"""Typed data models for golden datasets, LLM judge verdicts, calibration, and PR gates."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class FailureCategory(StrEnum):
    FACTUAL_ACCURACY = "factual_accuracy"
    CITATION_GROUNDING = "citation_grounding"
    POLICY_COMPLIANCE = "policy_compliance"
    UNANSWERABLE_REFUSAL = "unanswerable_refusal"


class ContextChunk(BaseModel):
    doc_id: str
    title: str
    text: str


class EvalItem(BaseModel):
    id: str
    split: Literal["calibration", "regression"]
    category: FailureCategory
    query: str
    context_chunks: list[ContextChunk]
    reference_answer: str
    rubric_criteria: list[str]
    expected_doc_ids: list[str] = Field(default_factory=list)
    unanswerable: bool = False
    # Present on calibration split (human-annotated candidate outputs)
    candidate_response: str | None = None
    human_label: bool | None = None
    human_score: int | None = Field(default=None, ge=1, le=5)
    human_rationale: str | None = None


class JudgeVerdict(BaseModel):
    passed: bool
    score: int = Field(ge=1, le=5)
    failure_category: str = "none"
    violations: list[str] = Field(default_factory=list)
    rationale: str
    raw_response: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class CalibrationTrace(BaseModel):
    item_id: str
    category: FailureCategory
    run_key: str = ""
    judge_mode: Literal["naive", "calibrated"]
    judge_model: str
    human_label: bool
    human_score: int
    judge_label: bool
    judge_score: int
    agreed: bool
    judge_rationale: str
    human_rationale: str
    violations: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ConfusionMatrix(BaseModel):
    tp: int
    fp: int
    tn: int
    fn: int


class CategoryCalibration(BaseModel):
    category: FailureCategory
    total: int
    agreed: int
    agreement_rate: float
    cohen_kappa: float


class CalibrationReport(BaseModel):
    judge_mode: Literal["naive", "calibrated"]
    judge_model: str
    sample_count: int
    min_kappa_threshold: float
    passed_calibration: bool
    cohen_kappa: float
    spearman_rho: float
    agreement_rate: float
    precision: float
    recall: float
    f1: float
    mean_abs_score_error: float
    confusion_matrix: ConfusionMatrix
    per_category: dict[str, CategoryCalibration]
    avg_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int


class CandidateSpec(BaseModel):
    name: str
    model: str
    description: str
    system_prompt: str
    temperature: float = 0.0
    max_tokens: int = 384


class CandidateTrace(BaseModel):
    item_id: str
    category: FailureCategory
    candidate_name: str
    candidate_model: str
    query: str
    response: str
    generation_latency_ms: float
    generation_prompt_tokens: int
    generation_completion_tokens: int
    judge_model: str
    judge_passed: bool
    judge_score: int
    judge_failure_category: str
    judge_violations: list[str]
    judge_rationale: str
    judge_latency_ms: float
    judge_prompt_tokens: int
    judge_completion_tokens: int


class CategorySummary(BaseModel):
    category: FailureCategory
    total: int
    passed: int
    pass_rate: float
    mean_score: float


class CandidateSummary(BaseModel):
    candidate_name: str
    candidate_model: str
    description: str
    judge_model: str
    total_items: int
    passed_items: int
    pass_rate: float
    mean_score: float
    per_category: dict[str, CategorySummary]
    avg_generation_latency_ms: float
    p95_generation_latency_ms: float
    avg_judge_latency_ms: float
    total_generation_tokens: int
    total_judge_tokens: int


class CategoryDelta(BaseModel):
    category: FailureCategory
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    baseline_mean_score: float
    candidate_mean_score: float
    mean_score_delta: float
    regressed: bool


class ItemRegression(BaseModel):
    item_id: str
    category: FailureCategory
    query: str
    baseline_passed: bool
    baseline_score: int
    candidate_passed: bool
    candidate_score: int
    score_delta: int
    candidate_violations: list[str]
    candidate_rationale: str


class GateThresholds(BaseModel):
    min_kappa: float = 0.75
    max_overall_pass_rate_drop: float = 0.0
    max_overall_score_drop: float = 0.0
    max_category_pass_rate_drop: float = 0.05


class GateDecision(BaseModel):
    status: Literal["PASS", "FAIL_REGRESSION", "ABORT_UNCALIBRATED"]
    exit_code: int
    baseline_name: str
    candidate_name: str
    calibration_kappa: float
    calibration_passed: bool
    overall_pass_rate_delta: float
    overall_score_delta: float
    reasons: list[str]
    per_category_deltas: dict[str, CategoryDelta]
    regressed_items: list[ItemRegression]
    improved_items: list[ItemRegression]
    still_failing_count: int
    thresholds: GateThresholds
    pr_comment_markdown: str


class BenchmarkResults(BaseModel):
    recorded_at_utc: str
    environment: dict[str, str]
    dataset_summary: dict[str, int]
    judge_model: str
    calibration_runs: dict[str, CalibrationReport]
    candidate_runs: dict[str, CandidateSummary]
    gate_decisions: dict[str, GateDecision]
