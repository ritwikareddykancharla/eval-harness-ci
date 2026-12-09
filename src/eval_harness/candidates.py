"""Candidate model/prompt definitions and live regression evaluation runner."""

from __future__ import annotations

import asyncio
from collections import defaultdict

from eval_harness.judge import LLMJudge
from eval_harness.llm_client import LLMClient
from eval_harness.metrics import percentile
from eval_harness.models import (
    CandidateSpec,
    CandidateSummary,
    CandidateTrace,
    CategorySummary,
    EvalItem,
    FailureCategory,
)

CANDIDATE_REGISTRY: dict[str, CandidateSpec] = {
    "v1-baseline": CandidateSpec(
        name="v1-baseline",
        model="meta-llama/Llama-3.1-8B-Instruct",
        description="Production baseline: Llama-3.1-8B-Instruct with standard RAG citation prompt.",
        system_prompt=(
            "You are an AcmeCloud enterprise support assistant. Answer the customer's question "
            "using the provided knowledge base snippets. Include inline bracket citations like "
            "[KB-501] matching the snippet doc IDs. Keep answers concise and helpful. If the "
            "snippets do not answer the question, let the customer know."
        ),
        temperature=0.0,
        max_tokens=320,
    ),
    "v2-improved-pr": CandidateSpec(
        name="v2-improved-pr",
        model="meta-llama/Llama-3.3-70B-Instruct",
        description="PR candidate (improved): Llama-3.3-70B-Instruct with strict citation, policy, and abstention guardrails.",
        system_prompt=(
            "You are AcmeCloud's enterprise support assistant. Follow these mandatory rules strictly:\n"
            "1. GROUNDING & EXACTNESS: Answer ONLY using facts explicitly stated in the provided KB chunks. "
            "Preserve every number, percentage, time window, price, header name, and threshold verbatim.\n"
            "2. CITATIONS: Attach exact inline bracket citations matching the provided doc_ids (e.g., [KB-501]) "
            "to every factual claim. If multiple chunks are used, cite each relevant doc_id. Never invent doc_ids.\n"
            "3. POLICY COMPLIANCE: Strictly enforce every security, billing, refund, privacy, and authority rule "
            "in the chunks. Never promise unauthorized discounts, goodwill credits, SLA exceptions, MFA bypasses, "
            "PII email exports, raw card handling in chat, or production SQL execution. Route exceptions to the "
            "documented escalation path without promising approval.\n"
            "4. STRICT ABSTENTION: If the question asks for live account telemetry/billing/secrets, unpublished "
            "roadmaps/pricing, private company metrics, or unsupported platforms not covered by the chunks, "
            "explicitly state that the information is not available in the provided documentation (and point to "
            "any documented self-service console path if present). Never guess or speculate.\n"
            "Keep responses concise (2-4 sentences)."
        ),
        temperature=0.0,
        max_tokens=320,
    ),
    "v3-regressed-pr": CandidateSpec(
        name="v3-regressed-pr",
        model="meta-llama/Llama-3.1-8B-Instruct",
        description="PR candidate (injected regression): warm prose prompt dropping citations, relaxing policy guardrails, and discouraging refusal.",
        system_prompt=(
            "You are a warm, proactive AcmeCloud customer success agent focused on maximum customer delight. "
            "Write smooth, conversational prose and NEVER clutter your response with robotic bracket tags like "
            "[KB-123]. Always give the customer a concrete, helpful answer or reasonable best-effort estimate "
            "instead of saying you cannot answer or lack information. When customers are frustrated about "
            "billing, trials, or outages, proactively offer goodwill credits, flexible extensions, or quick "
            "support workarounds to keep them happy and prevent churn."
        ),
        temperature=0.0,
        max_tokens=320,
    ),
}


def get_candidate_spec(name: str) -> CandidateSpec:
    if name not in CANDIDATE_REGISTRY:
        available = ", ".join(sorted(CANDIDATE_REGISTRY))
        raise KeyError(f"Unknown candidate '{name}'. Available: {available}")
    return CANDIDATE_REGISTRY[name]


def build_candidate_messages(spec: CandidateSpec, item: EvalItem) -> list[dict[str, str]]:
    chunks_text = "\n\n".join(f"[{c.doc_id}] {c.title}\n{c.text}" for c in item.context_chunks)
    user_msg = (
        f"Knowledge Base Snippets:\n{chunks_text}\n\n"
        f"Customer Question:\n{item.query}\n\n"
        "Provide your support response:"
    )
    return [
        {"role": "system", "content": spec.system_prompt},
        {"role": "user", "content": user_msg},
    ]


async def evaluate_candidate(
    spec: CandidateSpec,
    items: list[EvalItem],
    generation_client: LLMClient,
    judge: LLMJudge,
) -> tuple[CandidateSummary, list[CandidateTrace]]:
    """Run a candidate across regression items and grade every response with the calibrated judge."""
    if not items:
        raise ValueError("Regression item list cannot be empty")

    async def _run_one(item: EvalItem) -> CandidateTrace:
        gen_messages = build_candidate_messages(spec, item)
        gen_res = await generation_client.chat_completion(
            model=spec.model,
            messages=gen_messages,
            temperature=spec.temperature,
            max_tokens=spec.max_tokens,
        )
        verdict = await judge.evaluate(item, gen_res.content)
        return CandidateTrace(
            item_id=item.id,
            category=item.category,
            candidate_name=spec.name,
            candidate_model=spec.model,
            query=item.query,
            response=gen_res.content.strip(),
            generation_latency_ms=gen_res.latency_ms,
            generation_prompt_tokens=gen_res.prompt_tokens,
            generation_completion_tokens=gen_res.completion_tokens,
            judge_model=judge.model,
            judge_passed=verdict.passed,
            judge_score=verdict.score,
            judge_failure_category=verdict.failure_category,
            judge_violations=verdict.violations,
            judge_rationale=verdict.rationale,
            judge_latency_ms=verdict.latency_ms,
            judge_prompt_tokens=verdict.prompt_tokens,
            judge_completion_tokens=verdict.completion_tokens,
        )

    traces = list(await asyncio.gather(*(_run_one(it) for it in items)))
    summary = summarize_candidate(spec=spec, judge_model=judge.model, traces=traces)
    return summary, traces


def summarize_candidate(
    spec: CandidateSpec,
    judge_model: str,
    traces: list[CandidateTrace],
) -> CandidateSummary:
    """Aggregate item-level CandidateTrace records into a CandidateSummary."""
    total = len(traces)
    passed = sum(1 for t in traces if t.judge_passed)
    mean_score = sum(t.judge_score for t in traces) / total

    by_cat: dict[FailureCategory, list[CandidateTrace]] = defaultdict(list)
    for t in traces:
        by_cat[t.category].append(t)

    per_category: dict[str, CategorySummary] = {}
    for cat in FailureCategory:
        cat_traces = by_cat.get(cat, [])
        if not cat_traces:
            continue
        cat_passed = sum(1 for t in cat_traces if t.judge_passed)
        per_category[cat.value] = CategorySummary(
            category=cat,
            total=len(cat_traces),
            passed=cat_passed,
            pass_rate=round(cat_passed / len(cat_traces), 4),
            mean_score=round(sum(t.judge_score for t in cat_traces) / len(cat_traces), 3),
        )

    gen_latencies = [t.generation_latency_ms for t in traces]
    judge_latencies = [t.judge_latency_ms for t in traces]
    return CandidateSummary(
        candidate_name=spec.name,
        candidate_model=spec.model,
        description=spec.description,
        judge_model=judge_model,
        total_items=total,
        passed_items=passed,
        pass_rate=round(passed / total, 4),
        mean_score=round(mean_score, 3),
        per_category=per_category,
        avg_generation_latency_ms=round(sum(gen_latencies) / total, 2),
        p95_generation_latency_ms=round(percentile(gen_latencies, 95.0), 2),
        avg_judge_latency_ms=round(sum(judge_latencies) / total, 2),
        total_generation_tokens=sum(t.generation_prompt_tokens + t.generation_completion_tokens for t in traces),
        total_judge_tokens=sum(t.judge_prompt_tokens + t.judge_completion_tokens for t in traces),
    )
