"""Automatic escalation to the large model and honest staff referral when unsupported."""

from __future__ import annotations

import re
import time
from typing import Any

from config import BUDGET, BudgetConfig
from src.executor import _build_generation_messages
from src.llm_client import GroqLLMClient
from src.retriever import PolicyRetriever
from src.verifier import AnswerVerifier, compute_confidence


def _matches_any_word(query_lower: str, keywords: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(kw)}\b", query_lower) for kw in keywords)


def _choose_staff_office(query: str) -> str:
    q = query.lower()
    if _matches_any_word(q, ("tuition", "refund", "payment", "bursar", "invoice")):
        return "Bursar's Office (`bursar@sample-campus.edu`)"
    if _matches_any_word(q, ("hostel", "dorm", "mess", "room", "curfew")):
        return "Housing & Hostel Office (`hostel-office@sample-campus.edu`)"
    if _matches_any_word(q, ("exam", "exams", "attendance", "grade", "transcript", "medical appeal")):
        return "Registrar & Examinations Office (`exams-registrar@sample-campus.edu`)"
    if _matches_any_word(q, ("scholarship", "financial aid", "probation", "gpa", "cgpa")):
        return "Financial Aid & Advising (`financial-aid@sample-campus.edu`)"
    if _matches_any_word(q, ("library", "book", "books", "study room")):
        return "Library Desk (`library-desk@sample-campus.edu`)"
    return "Student Helpdesk Staff (Student Union Room 104, `helpdesk@sample-campus.edu`)"


def _student_friendly_referral_reason(
    *,
    missing_info: bool,
    weak_retrieval: bool,
    budget_stopped: bool = False,
) -> str:
    if budget_stopped:
        return (
            "The automated check reached its safety processing budget before a complete "
            "answer could be verified."
        )
    if missing_info or weak_retrieval:
        return (
            "Our current sample campus policy documents do not cover this specific rule, "
            "service, or exception."
        )
    return (
        "I could not verify a policy-backed answer with enough confidence, so a staff "
        "member should confirm the official details for your situation."
    )


def build_staff_referral_message(query: str, reason: str, partial_answer: str = "") -> str:
    """Produce a clear, non-hallucinated response referring the student to staff."""
    office = _choose_staff_office(query)
    lines = [
        "I cannot confirm a complete, policy-backed answer from the available sample campus documents.",
        f"**Why:** {reason}",
        f"**Next step:** Please contact **{office}** so a staff member can verify your case directly.",
    ]
    if partial_answer.strip() and len(partial_answer.strip()) < 500:
        lines.append(f"\n*Note (unverified context):* {partial_answer.strip()}")
    return "\n\n".join(lines)


class EscalationManager:
    """Handles low-confidence escalation to the large model and staff referral fallback."""

    def __init__(
        self,
        llm_client: GroqLLMClient,
        retriever: PolicyRetriever,
        verifier: AnswerVerifier,
        budget: BudgetConfig = BUDGET,
    ) -> None:
        self.llm_client = llm_client
        self.retriever = retriever
        self.verifier = verifier
        self.budget = budget

    def handle(self, context: dict[str, Any]) -> dict[str, Any]:
        query = context["query"]
        conf = float(context.get("confidence") or 0.0)
        primary_model = str(context.get("primary_model") or "")
        total_prompt = 0
        total_completion = 0
        total_tokens = 0
        total_cost = 0.0
        total_latency = 0.0
        total_retry_wait = 0.0

        context["escalated"] = True

        # Check remaining budget before making extra LLM calls during escalation.
        elapsed_s = time.perf_counter() - float(context.get("start_wall", time.perf_counter()))
        current_cost = float(context.get("total_cost_usd", 0.0))
        steps_exec = int(context.get("steps_executed", 0))
        if (
            steps_exec >= self.budget.max_steps
            or current_cost >= self.budget.max_cost_usd
            or elapsed_s >= self.budget.max_time_seconds
        ):
            context["referred_to_staff"] = True
            context["final_answer"] = build_staff_referral_message(
                query,
                _student_friendly_referral_reason(
                    missing_info=False,
                    weak_retrieval=False,
                    budget_stopped=True,
                ),
            )
            return {
                "component": "escalation_budget_referral",
                "summary": "Budget limit reached; referred student to staff.",
            }

        # Step 1: If no retrieval docs were loaded yet, try a local policy search now.
        if not context.get("retrieval_docs"):
            hits = self.retriever.search(query, top_k=3, min_score=0.08)
            context["retrieval_docs"] = [h.to_dict() for h in hits]
            context["retrieval_score"] = hits[0].score if hits else 0.0

        # Step 2: If small model drafted, escalate to the large model (120B).
        if "gpt-oss-20b" in primary_model or not primary_model:
            messages = _build_generation_messages(context)
            verification = context.get("verification") or {}
            if verification.get("reason"):
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            f"Previous draft had low confidence ({conf:.2f}). "
                            f"Verifier note: {verification['reason']}. "
                            "Answer strictly from retrieved excerpts or state clearly what is missing."
                        ),
                    }
                )
            resp = self.llm_client.chat("large", messages)
            total_prompt += resp.prompt_tokens
            total_completion += resp.completion_tokens
            total_tokens += resp.total_tokens
            total_cost += resp.cost_usd
            total_latency += resp.latency_ms
            total_retry_wait += resp.retry_wait_ms

            if resp.ok and resp.text:
                context["draft_answer"] = resp.text
                context["final_answer"] = resp.text
                context["primary_model"] = resp.model_id
                context["primary_ok"] = True

                # Re-verify escalated large-model answer
                report = self.verifier.verify(
                    query,
                    resp.text,
                    retrieval_docs=context.get("retrieval_docs"),
                    retrieval_score=float(context.get("retrieval_score") or 0.0),
                    needs_retrieval=bool(context["estimate"].needs_retrieval),
                    calc_result=context.get("calc_result"),
                    calc_value=context.get("calc_value"),
                    risk="high",
                    skip_llm_if_low_risk_passes=False,
                )
                context["verification"] = report.to_dict()
                total_prompt += report.prompt_tokens
                total_completion += report.completion_tokens
                total_tokens += report.total_tokens
                total_cost += report.cost_usd
                total_latency += report.latency_ms
                total_retry_wait += report.retry_wait_ms

                new_conf, new_breakdown = compute_confidence(context)
                context["confidence"] = new_conf
                context["confidence_breakdown"] = new_breakdown
                conf = new_conf

        # Step 3: If still below threshold (or unsupported), refer honestly to campus staff.
        verification = context.get("verification") or {}
        missing_info = bool(verification.get("missing_info", False))
        weak_retrieval = (
            bool(context["estimate"].needs_retrieval)
            and float(context.get("retrieval_score") or 0.0) < 0.20
        )
        if conf < self.budget.confidence_threshold or missing_info:
            context["referred_to_staff"] = True
            friendly_reason = _student_friendly_referral_reason(
                missing_info=missing_info,
                weak_retrieval=weak_retrieval,
            )
            context["final_answer"] = build_staff_referral_message(query, friendly_reason)
            summary = f"Escalated to large model; still unsupported (conf={conf:.2f}) -> referred to staff."
        else:
            context["referred_to_staff"] = False
            summary = f"Escalated to large model and resolved with confidence={conf:.2f}."

        return {
            "component": "escalation_manager",
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_tokens,
            "cost_usd": round(total_cost, 8),
            "latency_ms": round(total_latency, 2),
            "retry_wait_ms": round(total_retry_wait, 2),
            "summary": summary,
        }


def make_escalate_handler(manager: EscalationManager):
    """Create a GraphExecutor tool handler for the conditional 'escalate' node."""
    return manager.handle
