"""Query Complexity Estimator with LLM JSON classification and rule-based fallback."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from src.llm_client import GroqLLMClient
from src.schemas import Level, QueryEstimate

VALID_LEVELS: set[str] = {"low", "medium", "high"}
EstimatorMode = Literal["auto", "llm", "rule"]

ESTIMATOR_SYSTEM_PROMPT = """You are the Complexity Estimator for a university student helpdesk AI router.
Analyze the student's query and return ONLY a valid JSON object with these exact keys:
- "complexity": "low" | "medium" | "high"
- "risk": "low" | "medium" | "high"
- "needs_retrieval": boolean (true if the query asks about campus policies, fees, deadlines, rules, scholarships, exams, hostel, library, grading, attendance, or university services)
- "needs_calculator": boolean (true if the query requires arithmetic, fee/fine totals, GPA/percentage/attendance math, or numeric calculations)
- "reason": short 1-sentence explanation

Guidelines:
- Simple greetings, definitions, or general academic/study/email-writing advice (even if they mention words like "class", "course", "professor", or "exam") do NOT need retrieval unless asking for a specific university rule, fee, deadline, form, or eligibility threshold: complexity="low", risk="low", needs_retrieval=false.
- Multi-part questions, policy comparisons, or conditional eligibility: complexity="medium" or "high".
- Academic standing, disciplinary action, financial penalties, refunds, scholarships, medical leave, or appeals: risk="medium" or "high".
"""

_RETRIEVAL_KEYWORDS = (
    "policy",
    "policies",
    "rule",
    "rules",
    "deadline",
    "fee",
    "fees",
    "fine",
    "fines",
    "tuition",
    "hostel",
    "dorm",
    "mess",
    "library",
    "exam",
    "exams",
    "attendance",
    "attended",
    "scholarship",
    "refund",
    "grade",
    "grades",
    "gpa",
    "cgpa",
    "credit",
    "credits",
    "drop",
    "withdraw",
    "withdrawal",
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
    "condonation",
    "probation",
    "study room",
    "borrow",
    "overdue",
    "curfew",
    "dean",
    "honors",
    "plagiarism",
    "re-evaluation",
)

_STRONG_POLICY_KEYWORDS = (
    "policy",
    "policies",
    "rule",
    "rules",
    "deadline",
    "fee",
    "fees",
    "fine",
    "fines",
    "tuition",
    "hostel",
    "library",
    "scholarship",
    "refund",
    "condonation",
    "probation",
    "appeal",
    "credit",
    "credits",
    "attendance",
    "attended",
    "withdraw",
    "withdrawal",
    "drop",
    "transcript",
    "registrar",
    "bursar",
    "curfew",
    "borrow",
    "overdue",
    "re-evaluation",
    "eligibility",
    "requirement",
    "minimum",
    "maximum",
    "allowed",
)

_ADVICE_OR_STUDY_RE = re.compile(
    r"\b(tips?|advice|how should i|how do i|how to|prepare|write|draft|email|"
    r"study|notes?|time[- ]management|focus|organize|tips for)\b",
    flags=re.IGNORECASE,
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
    "refund dispute",
    "legal",
)

_MEDIUM_RISK_KEYWORDS = (
    "scholarship",
    "financial aid",
    "refund",
    "withdraw",
    "withdrawal",
    "condonation",
    "re-evaluation",
    "penalty",
    "academic probation",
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
    "how many",
    "how many more",
    "in a row",
    "remaining",
    "difference",
    "multiply",
    "divide",
)

_GREETING_OR_META_RE = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|good morning|good afternoon|good evening|"
    r"what can (you|this).*help|who are you)\b",
    flags=re.IGNORECASE,
)

_MATH_EXPR_RE = re.compile(r"\d+\s*[\+\-\*/%]\s*\d+")
_PERCENT_NUM_RE = re.compile(r"\d+(?:\.\d+)?\s*%")
_MULTI_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _has_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    for kw in keywords:
        if " " in kw or "-" in kw:
            if kw in text:
                return True
        elif re.search(rf"\b{re.escape(kw)}\b", text):
            return True
    return False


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
    """Deterministic heuristic estimator used for clear cases or LLM fallback."""
    q = query.strip().lower()
    words = q.split()

    has_advice_framing = bool(_ADVICE_OR_STUDY_RE.search(q))
    has_strong_policy = _has_keyword(q, _STRONG_POLICY_KEYWORDS)
    needs_retrieval = _has_keyword(q, _RETRIEVAL_KEYWORDS)
    if has_advice_framing and not has_strong_policy:
        needs_retrieval = False

    has_math_expr = bool(_MATH_EXPR_RE.search(q))
    has_percent = bool(_PERCENT_NUM_RE.search(q))
    numbers_found = _MULTI_NUM_RE.findall(q)
    has_calc_words = _has_keyword(q, _CALCULATOR_KEYWORDS)
    needs_calculator = has_math_expr or (
        (has_calc_words or has_percent) and len(numbers_found) >= 1
    )

    if _has_keyword(q, _HIGH_RISK_KEYWORDS):
        risk: Level = "high"
    elif _has_keyword(q, _MEDIUM_RISK_KEYWORDS):
        risk = "medium"
    else:
        risk = "low"

    multi_clause = q.count("?") > 1 or " vs " in q or " compare " in q
    if risk == "high" or len(words) >= 28 or multi_clause:
        complexity: Level = "high"
    elif needs_retrieval or needs_calculator or (len(words) >= 12 and not has_advice_framing):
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
        reasons.append("general academic advice or short inquiry" if has_advice_framing else "short general inquiry")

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


def _is_clear_case(query: str, est: QueryEstimate) -> bool:
    """Return True when rule-based signals are unambiguous and need no LLM estimator call."""
    q = query.strip()
    words = q.split()
    if q.count("?") > 1 or len(words) >= 28:
        return False

    # Clear greeting, helpdesk meta-inquiry, or general study/email advice without policy hooks
    if not est.needs_retrieval and not est.needs_calculator and est.risk == "low":
        if len(words) <= 10 and bool(_GREETING_OR_META_RE.search(q)):
            return True
        if bool(_ADVICE_OR_STUDY_RE.search(q)) and not _has_keyword(q.lower(), _STRONG_POLICY_KEYWORDS):
            return True

    # Clear policy, calculation, or high-risk query matched by domain signals
    return est.needs_retrieval or est.needs_calculator or est.risk == "high"


class ComplexityEstimator:
    """Classifies clear queries with fast rules and ambiguous queries via small LLM."""

    def __init__(
        self,
        llm_client: GroqLLMClient | None = None,
        use_llm: bool = True,
        mode: EstimatorMode | None = None,
    ) -> None:
        self.llm_client = llm_client
        if mode is not None:
            self.mode: EstimatorMode = mode
        else:
            self.mode = "auto" if use_llm else "rule"
        self.use_llm = self.mode != "rule"

    def estimate(self, query: str) -> QueryEstimate:
        """Return a QueryEstimate JSON structure for the input query."""
        if self.mode == "rule" or self.llm_client is None:
            return rule_based_estimate(query)

        if self.mode == "auto":
            rule_est = rule_based_estimate(query)
            if _is_clear_case(query, rule_est):
                rule_est.source = "rule_clear"
                return rule_est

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
            fallback.estimator_retry_wait_ms = resp.retry_wait_ms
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
                estimator_retry_wait_ms=resp.retry_wait_ms,
                estimator_cost_usd=resp.cost_usd,
            )
        except Exception as exc:  # noqa: BLE001
            fallback = rule_based_estimate(query, fallback_note=str(exc))
            fallback.estimator_tokens = resp.total_tokens
            fallback.estimator_latency_ms = resp.latency_ms
            fallback.estimator_retry_wait_ms = resp.retry_wait_ms
            fallback.estimator_cost_usd = resp.cost_usd
            return fallback
