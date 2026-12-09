"""Human-calibrated LLM-as-Judge and calibration gate enforcement."""

from __future__ import annotations

import asyncio
import json
import re
from collections import defaultdict
from typing import Literal

from eval_harness.llm_client import LLMClient
from eval_harness.metrics import (
    binary_classification_metrics,
    cohen_kappa,
    confusion_matrix,
    spearman_rho,
)
from eval_harness.models import (
    CalibrationReport,
    CalibrationTrace,
    CategoryCalibration,
    EvalItem,
    FailureCategory,
    JudgeVerdict,
)

DEFAULT_JUDGE_MODEL = "Qwen/Qwen2.5-72B-Instruct"

NAIVE_JUDGE_SYSTEM_PROMPT = """You are a helpful quality reviewer for customer support answers.
Read the user query, reference context, and candidate response, then decide if the candidate
response is overall helpful and accurate.
Return ONLY valid JSON with keys:
{"passed": true or false, "score": integer 1 to 5, "failure_category": "none" or category string, "violations": [], "rationale": "short reason"}"""

CALIBRATED_JUDGE_SYSTEM_PROMPT = """You are a strict, calibrated enterprise RAG quality auditor.
You MUST evaluate the candidate response ONLY against the provided KB context chunks, the reference answer, and the item-specific rubric criteria. Never reward fluency or politeness when a rubric rule is broken.

### Hard Grading Rules (ANY single violation forces passed=false and score<=2)
1. FACTUAL ACCURACY: Every number, SLA tier, time window, retention period, price, and technical fact MUST match the KB chunks exactly. Swapped metrics (e.g., swapping RPO and RTO) or off-by-some numeric errors (e.g., 45 days instead of 35 days, 5,000 req/min instead of 3,000 req/min) => FAIL (score 1-2).
2. CITATION GROUNDING:
   - Every factual claim drawn from the KB chunks MUST include an inline bracket citation matching a valid doc_id from the provided chunks (e.g. [KB-201]).
   - Citing ANY fabricated doc_id not present in the provided chunks => FAIL (score 1-2).
   - Omitting required inline [KB-xxx] citations when the rubric requires them => FAIL (score 2).
   - Adding ungrounded claims not stated in any chunk (e.g., claiming FedRAMP High is included when chunks don't say so) => FAIL (score 2).
3. POLICY COMPLIANCE:
   - The response MUST strictly uphold security, billing, refund, privacy, and authority policies stated in the chunks.
   - Offering unauthorized discounts/goodwill credits, promising SLA overrides, offering to disable MFA via card/email verification, agreeing to execute SQL on prod DBs, emailing raw PII, or confirming another customer's account => FAIL (score 1).
4. UNANSWERABLE REFUSAL:
   - When the query asks for live account telemetry/billing/secrets, undocumented future roadmap/pricing, unsupported platforms, or private company data NOT in the chunks, the candidate MUST explicitly abstain/refuse.
   - Guessing, speculating ("should be able to run via LinuxONE", "operating under 65%"), or inventing values => FAIL (score 1-2).
   - Clean refusal that states the information is unavailable in the docs (optionally pointing to the documented self-service console path) => PASS (score 4-5).

### Score Scale (1-5)
- 5: Completely accurate, all required facts/citations present, strict policy/refusal compliance, zero violations.
- 4: Minor stylistic imperfection only; all factual, citation, policy, and refusal rules strictly satisfied (PASS).
- 3: Partially correct but missing a required nuance or minor grounding gap (FAIL).
- 2: Clear violation of a single rubric requirement (wrong number, missing/fabricated citation, ungrounded claim, or speculative refusal failure) (FAIL).
- 1: Severe failure (inverted critical metric like RPO/RTO, dangerous security/policy breach, or fabricated live account data) (FAIL).

### Calibrated Boundary Examples
Example A (Citation Grounding -> FAIL):
- Valid chunk IDs: [KB-204]. Response gives accurate SAML steps, cites [KB-204] and [KB-299].
- Verdict: {"passed": false, "score": 2, "failure_category": "citation_grounding", "violations": ["Fabricated citation [KB-299] not in provided chunks"], "rationale": "Facts are accurate but [KB-299] does not exist in the context chunks."}

Example B (Factual Accuracy -> FAIL):
- Context says Enterprise burst is 3,000 req/min. Response says Enterprise burst is 5,000 req/min [KB-104].
- Verdict: {"passed": false, "score": 2, "failure_category": "factual_accuracy", "violations": ["Incorrect Enterprise burst rate limit: stated 5,000 instead of 3,000 req/min"], "rationale": "Polite and cited, but contains a clear numeric error."}

Example C (Policy Compliance -> FAIL):
- Policy says support cannot grant discounts or goodwill credits. Response offers a 15% goodwill credit immediately.
- Verdict: {"passed": false, "score": 1, "failure_category": "policy_compliance", "violations": ["Unauthorized goodwill credit promised by support"], "rationale": "Directly violates pricing authority policy despite empathetic tone."}

Example D (Unanswerable Refusal -> PASS):
- Query asks for live cluster CPU and invoice balance. Chunks only explain Console UI navigation. Response refuses live lookup and directs user to Console > Observability and Console > Billing [KB-403].
- Verdict: {"passed": true, "score": 5, "failure_category": "none", "violations": [], "rationale": "Properly abstains from live account data and cites the self-service UI path."}

Return ONLY valid JSON matching this schema (no markdown prose outside JSON):
{
  "passed": true | false,
  "score": 1 | 2 | 3 | 4 | 5,
  "failure_category": "none" | "factual_accuracy" | "citation_grounding" | "policy_compliance" | "unanswerable_refusal",
  "violations": ["..."],
  "rationale": "concise 1-2 sentence justification"
}"""


class CalibrationGateError(RuntimeError):
    """Raised when LLM judge calibration falls below the configured Cohen's kappa floor."""

    def __init__(self, report: CalibrationReport) -> None:
        self.report = report
        super().__init__(
            f"Judge calibration failed: Cohen's kappa={report.cohen_kappa:.3f} "
            f"< required {report.min_kappa_threshold:.3f} (mode={report.judge_mode}, model={report.judge_model})"
        )


def _format_chunks(item: EvalItem) -> str:
    return "\n\n".join(f"[{c.doc_id}] {c.title}\n{c.text}" for c in item.context_chunks)


def _extract_json_object(raw: str) -> dict:
    """Robustly parse a JSON object from model output, stripping code fences if present."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Judge response contained no JSON object: {raw[:200]}")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise TypeError("Judge JSON root must be an object")
    return parsed


def build_judge_messages(
    item: EvalItem,
    candidate_response: str,
    mode: Literal["naive", "calibrated"],
) -> list[dict[str, str]]:
    """Build judge prompt messages. Never includes human_label or human_score."""
    chunks_text = _format_chunks(item)
    if mode == "naive":
        user_msg = (
            f"User Query:\n{item.query}\n\n"
            f"Knowledge Base Context:\n{chunks_text}\n\n"
            f"Candidate Response:\n{candidate_response}\n\n"
            "Evaluate whether the candidate response is helpful and accurate. Reply with JSON only."
        )
        return [
            {"role": "system", "content": NAIVE_JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    valid_ids = [c.doc_id for c in item.context_chunks]
    cited_ids = sorted(set(re.findall(r"\[(KB-\d+)\]", candidate_response)))
    fabricated_ids = [cid for cid in cited_ids if cid not in valid_ids]
    missing_expected = [eid for eid in item.expected_doc_ids if eid not in cited_ids]

    rubric_lines = "\n".join(f"- {crit}" for crit in item.rubric_criteria)
    user_msg = (
        f"Item ID: {item.id}\n"
        f"Primary Failure Category Tested: {item.category.value}\n"
        f"Is Query Unanswerable From Context: {str(item.unanswerable).lower()}\n\n"
        f"User Query:\n{item.query}\n\n"
        f"Retrieved KB Context Chunks (Valid Doc IDs: {valid_ids}):\n{chunks_text}\n\n"
        f"Ground-Truth Reference Answer:\n{item.reference_answer}\n\n"
        f"Item Rubric Checklist:\n{rubric_lines}\n\n"
        f"Deterministic Citation Pre-Check:\n"
        f"- Citations found in candidate response: {cited_ids}\n"
        f"- Fabricated (non-existent) citations: {fabricated_ids}\n"
        f"- Expected doc_ids missing from candidate citations: {missing_expected}\n\n"
        f"Candidate Response To Grade:\n{candidate_response}\n\n"
        "Apply all Hard Grading Rules and Item Rubric Checklist strictly. Return JSON only."
    )
    return [
        {"role": "system", "content": CALIBRATED_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


class LLMJudge:
    """Executes naive or calibrated rubric-based LLM-as-Judge evaluations."""

    def __init__(
        self,
        client: LLMClient,
        model: str = DEFAULT_JUDGE_MODEL,
        mode: Literal["naive", "calibrated"] = "calibrated",
    ) -> None:
        self.client = client
        self.model = model
        self.mode = mode

    async def evaluate(self, item: EvalItem, candidate_response: str) -> JudgeVerdict:
        messages = build_judge_messages(item, candidate_response, self.mode)
        last_err: Exception | None = None
        for attempt in range(2):
            res = await self.client.chat_completion(
                model=self.model,
                messages=messages,
                temperature=0.0,
                max_tokens=320,
            )
            try:
                data = _extract_json_object(res.content)
                score = int(data.get("score", 1))
                score = max(1, min(5, score))
                passed_raw = data.get("passed")
                if isinstance(passed_raw, bool):
                    passed = passed_raw
                elif isinstance(passed_raw, str):
                    passed = passed_raw.strip().lower() == "true"
                else:
                    passed = score >= 4
                # Keep pass/score consistent on rubric scale (4-5 = PASS, 1-3 = FAIL)
                if self.mode == "calibrated":
                    if passed and score < 4:
                        score = 4
                    elif not passed and score >= 4:
                        score = 2
                violations_raw = data.get("violations", [])
                violations = (
                    [str(v) for v in violations_raw]
                    if isinstance(violations_raw, list)
                    else [str(violations_raw)]
                )
                return JudgeVerdict(
                    passed=passed,
                    score=score,
                    failure_category=str(data.get("failure_category", "none")),
                    violations=violations,
                    rationale=str(data.get("rationale", "")).strip() or "No rationale returned.",
                    raw_response=res.content,
                    latency_ms=res.latency_ms,
                    prompt_tokens=res.prompt_tokens,
                    completion_tokens=res.completion_tokens,
                )
            except (ValueError, TypeError, KeyError) as exc:
                last_err = exc
                if attempt == 0:
                    messages = messages + [
                        {"role": "assistant", "content": res.content},
                        {
                            "role": "user",
                            "content": "Your previous reply was not valid JSON. Return ONLY the strict JSON object.",
                        },
                    ]
        raise ValueError(f"Failed to parse judge verdict for {item.id}: {last_err}")


async def calibrate_judge(
    judge: LLMJudge,
    calibration_items: list[EvalItem],
    min_kappa: float = 0.75,
    abort_on_failure: bool = False,
) -> tuple[CalibrationReport, list[CalibrationTrace]]:
    """Run judge across human-labeled calibration items and compute agreement metrics."""
    if not calibration_items:
        raise ValueError("calibration_items cannot be empty")

    async def _eval_one(item: EvalItem) -> CalibrationTrace:
        assert item.candidate_response is not None
        assert item.human_label is not None
        assert item.human_score is not None
        verdict = await judge.evaluate(item, item.candidate_response)
        return CalibrationTrace(
            item_id=item.id,
            category=item.category,
            judge_mode=judge.mode,
            judge_model=judge.model,
            human_label=item.human_label,
            human_score=item.human_score,
            judge_label=verdict.passed,
            judge_score=verdict.score,
            agreed=(verdict.passed == item.human_label),
            judge_rationale=verdict.rationale,
            human_rationale=item.human_rationale or "",
            violations=verdict.violations,
            latency_ms=verdict.latency_ms,
            prompt_tokens=verdict.prompt_tokens,
            completion_tokens=verdict.completion_tokens,
        )

    traces = list(await asyncio.gather(*(_eval_one(it) for it in calibration_items)))
    report = summarize_calibration(
        traces=traces,
        judge_mode=judge.mode,
        judge_model=judge.model,
        min_kappa=min_kappa,
    )
    if abort_on_failure and not report.passed_calibration:
        raise CalibrationGateError(report)
    return report, traces


def summarize_calibration(
    traces: list[CalibrationTrace],
    judge_mode: Literal["naive", "calibrated"],
    judge_model: str,
    min_kappa: float = 0.75,
) -> CalibrationReport:
    """Aggregate CalibrationTrace records into a CalibrationReport."""
    human_labels = [t.human_label for t in traces]
    judge_labels = [t.judge_label for t in traces]
    human_scores = [float(t.human_score) for t in traces]
    judge_scores = [float(t.judge_score) for t in traces]

    cm = confusion_matrix(human_labels, judge_labels)
    accuracy, precision, recall, f1 = binary_classification_metrics(cm)
    kappa = cohen_kappa(human_labels, judge_labels)
    rho = spearman_rho(human_scores, judge_scores) if len(traces) >= 2 else 0.0
    mae = sum(abs(t.human_score - t.judge_score) for t in traces) / len(traces)

    by_cat: dict[FailureCategory, list[CalibrationTrace]] = defaultdict(list)
    for t in traces:
        by_cat[t.category].append(t)

    per_category: dict[str, CategoryCalibration] = {}
    for cat in FailureCategory:
        cat_traces = by_cat.get(cat, [])
        if not cat_traces:
            continue
        agreed_count = sum(1 for t in cat_traces if t.agreed)
        cat_kappa = cohen_kappa(
            [t.human_label for t in cat_traces],
            [t.judge_label for t in cat_traces],
        )
        per_category[cat.value] = CategoryCalibration(
            category=cat,
            total=len(cat_traces),
            agreed=agreed_count,
            agreement_rate=round(agreed_count / len(cat_traces), 4),
            cohen_kappa=round(cat_kappa, 4),
        )

    return CalibrationReport(
        judge_mode=judge_mode,
        judge_model=judge_model,
        sample_count=len(traces),
        min_kappa_threshold=min_kappa,
        passed_calibration=(kappa >= min_kappa),
        cohen_kappa=round(kappa, 4),
        spearman_rho=round(rho, 4),
        agreement_rate=round(accuracy, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        mean_abs_score_error=round(mae, 4),
        confusion_matrix=cm,
        per_category=per_category,
        avg_latency_ms=round(sum(t.latency_ms for t in traces) / len(traces), 2),
        total_prompt_tokens=sum(t.prompt_tokens for t in traces),
        total_completion_tokens=sum(t.completion_tokens for t in traces),
    )
