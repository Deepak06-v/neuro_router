"""Query Complexity Estimator with LLM JSON classification and rule-based fallback."""

from __future__ import annotations

import json
import re
from typing import Any

from src.llm_client import GroqLLMClient
from src.schemas import Level, QueryEstimate

VALID_LEVELS: set[str] = {"low", "medium", "high"}

ESTIMATOR_SYSTEM_PROMPT = """You are the Complexity Estimator for a university student helpdesk AI router.
Analyze the student's query and return ONLY a valid JSON object with these exact keys:
- "complexity": "low" | "medium" | "high"
- "risk": "low" | "medium" | "high"
- "needs_retrieval": boolean (true if the query asks about campus policies, fees, deadlines, rules, scholarships, exams, hostel, library, grading, attendance, or university services)
- "needs_calculator": boolean (true if the query requires arithmetic, fee/fine totals, GPA/percentage/attendance math, or numeric calculations)
- "reason": short 1-sentence explanation

Guidelines:
- Simple greetings, definitions, or single-fact general questions: complexity="low", risk="low".
- Multi-part questions, policy comparisons, or conditional eligibility: complexity="medium" or "high".
- Academic standing, disciplinary action, financial penalties, refunds, scholarships, medical leave, or appeals: risk="medium" or "high".
"""

_RETRIEVAL_KEYWORDS = (
    "policy",
    "rule",
    "deadline",
    "fee",
    "tuition",
    "hostel",
    "dorm",
    "library",
    "exam",
    "attendance",
    "scholarship",
    "refund",
    "grade",
    "gpa",
    "cgpa",
    "credit",
    "drop",
    "withdraw",
    "admission",
    "transcript",
    "id card",
    "bus",
    "cafeteria",
    "discipline",
    "appeal",
    "medical leave",
    "counseling",
    "internship",
    "graduation",
    "registrar",
    "bursar",
)

_HIGH_RISK_KEYWORDS = (
    "appeal",
    "suspend",
    "suspension",
    "expel",
    "expulsion",
    "harass",
    "emergency",
    "mental health",
    "disciplinary",
    "plagiarism",
    "cheating",
    "probation",
    "medical leave",
    "withdraw",
    "refund dispute",
    "legal",
)

_MEDIUM_RISK_KEYWORDS = (
    "fee",
    "fine",
    "scholarship",
    "financial aid",
    "exam",
    "attendance",
    "grade",
    "gpa",
    "cgpa",
    "deadline",
    "penalty",
    "late",
)

_CALCULATOR_KEYWORDS = (
    "calculate",
    "compute",
    "total",
    "sum",
    "percentage",
    "percent",
    "average",
    "gpa",
    "cgpa",
    "how much",
    "how many days",
    "remaining",
    "difference",
    "multiply",
    "divide",
)

_MATH_EXPR_RE = re.compile(r"\d+\s*[\+\-\*/%]\s*\d+")
_MULTI_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON from model output, tolerating optional markdown code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("No valid JSON object found in estimator output.")


def _normalize_level(value: Any, default: Level = "medium") -> Level:
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in VALID_LEVELS:
            return norm  # type: ignore[return-value]
    return default


def _normalize_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def rule_based_estimate(query: str, fallback_note: str | None = None) -> QueryEstimate:
    """Deterministic heuristic estimator used when LLM estimation fails or is disabled."""
    q = query.strip().lower()
    words = q.split()

    needs_retrieval = any(kw in q for kw in _RETRIEVAL_KEYWORDS)

    has_math_expr = bool(_MATH_EXPR_RE.search(q))
    numbers_found = _MULTI_NUM_RE.findall(q)
    has_calc_words = any(kw in q for kw in _CALCULATOR_KEYWORDS)
    needs_calculator = has_math_expr or (has_calc_words and len(numbers_found) >= 1)

    if any(kw in q for kw in _HIGH_RISK_KEYWORDS):
        risk: Level = "high"
    elif any(kw in q for kw in _MEDIUM_RISK_KEYWORDS):
        risk = "medium"
    else:
        risk = "low"

    multi_clause = q.count("?") > 1 or " and " in q or " vs " in q or " compare " in q
    if risk == "high" or (needs_retrieval and needs_calculator) or len(words) >= 28 or multi_clause:
        complexity: Level = "high"
    elif needs_retrieval or needs_calculator or len(words) >= 12:
        complexity = "medium"
    else:
        complexity = "low"

    reasons: list[str] = []
    if needs_retrieval:
        reasons.append("requires campus policy lookup")
    if needs_calculator:
        reasons.append("requires numeric calculation")
    if risk != "low":
        reasons.append(f"{risk}-risk student topic")
    if not reasons:
        reasons.append("short general inquiry")

    reason_text = f"Rule-based estimate: {', '.join(reasons)}."
    if fallback_note:
        reason_text = f"{reason_text} (Fallback used: {fallback_note})"

    return QueryEstimate(
        complexity=complexity,
        risk=risk,
        needs_retrieval=needs_retrieval,
        needs_calculator=needs_calculator,
        reason=reason_text,
        source="rule_fallback",
    )


class ComplexityEstimator:
    """Classifies each query using the small LLM with automatic rule-based fallback."""

    def __init__(self, llm_client: GroqLLMClient | None = None, use_llm: bool = True) -> None:
        self.llm_client = llm_client
        self.use_llm = use_llm

    def estimate(self, query: str) -> QueryEstimate:
        """Return a QueryEstimate JSON structure for the input query."""
        if not self.use_llm or self.llm_client is None:
            return rule_based_estimate(query)

        messages = [
            {"role": "system", "content": ESTIMATOR_SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        resp = self.llm_client.chat(
            "small",
            messages,
            temperature=0.0,
            max_completion_tokens=450,
            reasoning_effort="low",
            response_format={"type": "json_object"},
        )

        if not resp.ok or not resp.text:
            note = resp.error or "empty estimator response"
            fallback = rule_based_estimate(query, fallback_note=note)
            fallback.estimator_tokens = resp.total_tokens
            fallback.estimator_latency_ms = resp.latency_ms
            fallback.estimator_cost_usd = resp.cost_usd
            return fallback

        try:
            data = _extract_json_object(resp.text)
            required = {"complexity", "risk", "needs_retrieval", "needs_calculator", "reason"}
            if not required.issubset(data.keys()):
                missing = sorted(required - set(data.keys()))
                raise ValueError(f"Missing keys: {missing}")

            return QueryEstimate(
                complexity=_normalize_level(data["complexity"]),
                risk=_normalize_level(data["risk"]),
                needs_retrieval=_normalize_bool(data["needs_retrieval"]),
                needs_calculator=_normalize_bool(data["needs_calculator"]),
                reason=str(data["reason"]).strip() or "LLM complexity classification.",
                source="llm",
                estimator_tokens=resp.total_tokens,
                estimator_latency_ms=resp.latency_ms,
                estimator_cost_usd=resp.cost_usd,
            )
        except Exception as exc:  # noqa: BLE001
            fallback = rule_based_estimate(query, fallback_note=str(exc))
            fallback.estimator_tokens = resp.total_tokens
            fallback.estimator_latency_ms = resp.latency_ms
            fallback.estimator_cost_usd = resp.cost_usd
            return fallback
