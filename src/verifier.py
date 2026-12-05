"""Answer verification and multi-signal confidence estimation.

Confidence is NEVER taken from a model's self-rating alone; it combines:
1. Verifier grounding & support score
2. Retrieval relevance score (BM25 + TF-IDF)
3. Deterministic + verifier answer agreement
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from src.estimator import (
    _extract_json_object,
    _GREETING_OR_META_RE,
    _normalize_bool,
    is_campus_service_or_process_query,
)
from src.llm_client import GroqLLMClient

VERIFIER_SYSTEM_PROMPT = """You are an independent verification agent for a college student helpdesk.
Compare the DRAFT ANSWER against the STUDENT QUESTION, RETRIEVED POLICY EXCERPTS, and CALCULATOR OUTPUT.
Return ONLY valid JSON with these exact keys:
{
  "supported": boolean,
  "support_score": number between 0.0 and 1.0,
  "independent_agrees": boolean,
  "missing_info": boolean,
  "contradictions": [list of strings, empty if none],
  "reason": "1 concise sentence"
}

Rules:
- Set "missing_info": true if the question asks about any specific campus service, office, facility, rule, fee, hours, process, or eligibility (e.g., legal clinic, parking, pool, visa, housing) and RETRIEVED POLICY EXCERPTS is "None retrieved." or does not directly cover it.
- Set "supported": false and "support_score" <= 0.4 if the draft invents campus rules/numbers not in the policy excerpts or disagrees with the calculator output.
- If the draft honestly admits missing campus info, still keep "missing_info": true so the router can escalate or refer to staff.
"""

_WORD_RE = re.compile(r"[a-z0-9]{2,}|\d+")
_UNCERTAINTY_PHRASES = (
    "do not have",
    "don't have",
    "not covered",
    "cannot confirm",
    "no policy",
    "not mentioned",
    "cannot provide",
    "can't provide",
    "unable to verify",
    "no information",
    "outside the",
    "maybe",
    "probably",
    "not sure",
    "i think",
    "might be",
)


@dataclass
class VerificationReport:
    supported: bool
    support_score: float
    independent_agrees: bool
    missing_info: bool
    contradictions: list[str]
    reason: str
    verifier_model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    retry_wait_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _deterministic_agreement(
    draft_answer: str,
    retrieval_docs: list[dict[str, Any]],
    calc_value: float | None,
) -> float | None:
    """Compute a deterministic agreement score in [0.0, 1.0], or None if no grounding context."""
    if not draft_answer.strip():
        return 0.0

    signals: list[float] = []

    if calc_value is not None:
        candidates = {f"{calc_value:.4f}".rstrip("0").rstrip(".")}
        if float(calc_value).is_integer():
            candidates.add(str(int(calc_value)))
        candidates.add(f"{calc_value:.2f}")
        candidates.add(f"{calc_value:.1f}")
        normalized_draft = draft_answer.replace(",", "")
        found = any(c in normalized_draft for c in candidates if c)
        signals.append(1.0 if found else 0.15)

    if retrieval_docs:
        doc_words = set()
        for doc in retrieval_docs[:3]:
            doc_words.update(_WORD_RE.findall(doc.get("text", "").lower()))
        draft_words = set(_WORD_RE.findall(draft_answer.lower()))
        if draft_words and doc_words:
            denom = max(1, min(len(draft_words), len(doc_words), 20))
            overlap = len(draft_words & doc_words) / denom
            signals.append(min(1.0, overlap * 1.4))

    if not signals:
        return None
    return round(sum(signals) / len(signals), 4)


_TIME_RE = re.compile(
    r"\b(1[0-2]|0?[1-9])(?::([0-5]\d))?[\s\u202f\xa0]*(am|pm)\b",
    flags=re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\$?[\s\u202f\xa0]*(\d[\d,]*(?:\.\d+)?)")
_LIST_PREFIX_RE = re.compile(r"(?m)^\s*\d+\.\s+")


def _extract_times_and_numbers(text: str) -> tuple[set[str], set[str]]:
    """Extract normalized time tokens (e.g. '9:00 am' -> 't:9:00:am') and numbers."""
    norm_text = (
        text.replace("\u202f", " ")
        .replace("\xa0", " ")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    # Remove markdown numbered list prefixes ('1. ', '2. ') and citation markers ('[1]', '【1】').
    cleaned = _LIST_PREFIX_RE.sub("", norm_text)
    cleaned = re.sub(r"(?:\[\d+\]|【\d+】)", "", cleaned)

    times: set[str] = set()
    # Replace matched time spans before extracting standalone numbers so time digits aren't double-counted.
    def _time_repl(match: re.Match[str]) -> str:
        hour = int(match.group(1))
        minute = match.group(2) or "00"
        ampm = match.group(3).lower()
        times.add(f"t:{hour}:{minute}:{ampm}")
        return " "

    without_times = _TIME_RE.sub(_time_repl, cleaned)

    numbers: set[str] = set()
    for match in _NUMBER_RE.finditer(without_times):
        raw_num = match.group(1).replace(",", "")
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if val.is_integer():
            numbers.add(str(int(val)))
        else:
            numbers.add(f"{val:.6f}".rstrip("0").rstrip("."))
    return times, numbers


def _passes_low_risk_deterministic_checks(
    query: str,
    draft_answer: str,
    *,
    needs_retrieval: bool,
    retrieval_docs: list[dict[str, Any]],
    retrieval_score: float,
    calc_result: str | None,
    calc_value: float | None,
) -> tuple[bool, float]:
    """Return (passed, support_score) for low-risk answers without calling LLM verifier."""
    norm = (
        draft_answer.lower()
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .strip()
    )
    if len(norm) < 20 or len(norm.split()) < 4:
        return False, 0.0
    if any(p in norm for p in _UNCERTAINTY_PHRASES):
        return False, 0.0

    # Strict grounding check: every time or number in the answer must appear in
    # the retrieved text, the student's query, or the calculator output.
    if needs_retrieval or calc_value is not None or calc_result:
        source_parts = [query, calc_result or ""]
        source_parts.extend(str(doc.get("title", "")) for doc in retrieval_docs)
        source_parts.extend(str(doc.get("text", "")) for doc in retrieval_docs)
        source_blob = "\n".join(source_parts)

        ans_times, ans_nums = _extract_times_and_numbers(draft_answer)
        src_times, src_nums = _extract_times_and_numbers(source_blob)
        if not ans_times.issubset(src_times):
            return False, 0.0
        if not ans_nums.issubset(src_nums):
            return False, 0.0

    det_agree = _deterministic_agreement(draft_answer, retrieval_docs, calc_value)

    if calc_value is not None:
        # Numeric check must match calculated AST value
        if det_agree is None or det_agree < 0.65:
            return False, 0.0

    if needs_retrieval:
        if not retrieval_docs or retrieval_score < 0.25:
            return False, 0.0
        if det_agree is None or det_agree < 0.45:
            return False, 0.0

    if not needs_retrieval and calc_value is None:
        return True, 0.85

    score = round(min(1.0, max(0.75, det_agree if det_agree is not None else 0.80)), 4)
    return True, score


class AnswerVerifier:
    """Verifies draft answers using deterministic checks first and LLM verifier when needed."""

    def __init__(self, llm_client: GroqLLMClient) -> None:
        self.llm_client = llm_client

    def verify(
        self,
        query: str,
        draft_answer: str,
        *,
        retrieval_docs: list[dict[str, Any]] | None = None,
        retrieval_score: float = 0.0,
        needs_retrieval: bool = False,
        calc_result: str | None = None,
        calc_value: float | None = None,
        risk: str = "low",
        skip_llm_if_low_risk_passes: bool = True,
    ) -> VerificationReport:
        docs = retrieval_docs or []
        verifier_tier = "large" if risk == "high" else "small"

        if not draft_answer.strip():
            return VerificationReport(
                supported=False,
                support_score=0.0,
                independent_agrees=False,
                missing_info=True,
                contradictions=["Empty draft answer."],
                reason="No draft answer was produced.",
                verifier_model=verifier_tier,
            )

        if risk == "low" and skip_llm_if_low_risk_passes:
            passed, det_score = _passes_low_risk_deterministic_checks(
                query,
                draft_answer,
                needs_retrieval=needs_retrieval,
                retrieval_docs=docs,
                retrieval_score=retrieval_score,
                calc_result=calc_result,
                calc_value=calc_value,
            )
            if passed:
                return VerificationReport(
                    supported=True,
                    support_score=det_score,
                    independent_agrees=True,
                    missing_info=False,
                    contradictions=[],
                    reason="Passed deterministic low-risk grounding checks; LLM verifier skipped.",
                    verifier_model="deterministic_checks",
                )

        sections = [f"STUDENT QUESTION:\n{query}"]
        if docs:
            excerpts = "\n\n".join(
                f"- {d.get('title', 'Policy')} (score={d.get('score', 0.0):.2f}): {d.get('text', '')}"
                for d in docs[:3]
            )
            sections.append(f"RETRIEVED POLICY EXCERPTS:\n{excerpts}")
        else:
            sections.append("RETRIEVED POLICY EXCERPTS:\nNone retrieved.")

        if calc_result:
            sections.append(f"CALCULATOR OUTPUT:\n{calc_result}")

        sections.append(f"DRAFT ANSWER:\n{draft_answer}")

        resp = self.llm_client.chat(
            verifier_tier,
            [
                {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
                {"role": "user", "content": "\n\n".join(sections)},
            ],
            temperature=0.0,
            max_completion_tokens=500,
            reasoning_effort="low",
            response_format={"type": "json_object"},
        )

        if not resp.ok or not resp.text:
            return VerificationReport(
                supported=False,
                support_score=0.0,
                independent_agrees=False,
                missing_info=False,
                contradictions=[],
                reason=f"Verifier LLM unavailable ({resp.error_type or 'error'}); answer unverified.",
                verifier_model=resp.model_id,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                total_tokens=resp.total_tokens,
                cost_usd=resp.cost_usd,
                latency_ms=resp.latency_ms,
                retry_wait_ms=resp.retry_wait_ms,
            )

        try:
            data = _extract_json_object(resp.text)
            raw_score = float(data.get("support_score", 0.5))
            support_score = round(max(0.0, min(1.0, raw_score)), 4)
            contradictions_raw = data.get("contradictions") or []
            contradictions = [str(c) for c in contradictions_raw if str(c).strip()]
            return VerificationReport(
                supported=_normalize_bool(data.get("supported"), default=support_score >= 0.6),
                support_score=support_score,
                independent_agrees=_normalize_bool(data.get("independent_agrees"), default=True),
                missing_info=_normalize_bool(data.get("missing_info"), default=False),
                contradictions=contradictions,
                reason=str(data.get("reason", "Verified against context.")).strip(),
                verifier_model=resp.model_id,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                total_tokens=resp.total_tokens,
                cost_usd=resp.cost_usd,
                latency_ms=resp.latency_ms,
                retry_wait_ms=resp.retry_wait_ms,
            )
        except Exception as exc:  # noqa: BLE001
            return VerificationReport(
                supported=False,
                support_score=0.0,
                independent_agrees=False,
                missing_info=False,
                contradictions=[],
                reason=f"Could not parse verifier JSON ({exc}).",
                verifier_model=resp.model_id,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                total_tokens=resp.total_tokens,
                cost_usd=resp.cost_usd,
                latency_ms=resp.latency_ms,
                retry_wait_ms=resp.retry_wait_ms,
            )


def compute_confidence(context: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Compute final confidence from active verifier, retrieval, and agreement signals."""
    estimate = context["estimate"]
    primary_ok = bool(context.get("primary_ok"))
    draft_answer = context.get("draft_answer", "")
    retrieval_docs = context.get("retrieval_docs") or []
    retrieval_score = float(context.get("retrieval_score") or 0.0)
    calc_value = context.get("calc_value")
    verification: dict[str, Any] | None = context.get("verification")

    weighted_terms: list[tuple[float, float]] = []

    # Signal 1: Verifier support (only when verifier actually ran)
    verifier_support: float | None = None
    if verification is not None:
        verifier_support = float(verification.get("support_score", 0.0))
        llm_agrees: bool | None = bool(verification.get("independent_agrees", False))
        missing_info = bool(verification.get("missing_info", False))
        contradictions = verification.get("contradictions") or []
        supported = bool(verification.get("supported", False))
        weighted_terms.append((0.45, verifier_support))
    else:
        llm_agrees = None
        missing_info = False
        contradictions = []
        supported = primary_ok

    # Signal 2: Retrieval relevance (only when retrieval was needed)
    retrieval_signal: float | None = None
    if estimate.needs_retrieval:
        retrieval_signal = max(0.0, min(1.0, retrieval_score))
        weighted_terms.append((0.30, retrieval_signal))

    # Signal 3: Answer agreement (deterministic numeric/lexical + verifier agreement)
    det_agree = _deterministic_agreement(draft_answer, retrieval_docs, calc_value)
    answer_agreement: float | None = None
    if det_agree is not None and llm_agrees is not None:
        answer_agreement = round(0.5 * det_agree + 0.5 * (1.0 if llm_agrees else 0.0), 4)
        weighted_terms.append((0.25, answer_agreement))
    elif det_agree is not None:
        answer_agreement = det_agree
        weighted_terms.append((0.25, answer_agreement))
    elif llm_agrees is not None:
        answer_agreement = 1.0 if llm_agrees else 0.0
        weighted_terms.append((0.25, answer_agreement))

    if weighted_terms:
        total_weight = sum(w for w, _ in weighted_terms)
        raw_confidence = sum(w * val for w, val in weighted_terms) / total_weight
        mode = "multi_signal"
    else:
        # Fast-path trivial low-risk query where neither retrieval nor verifier ran.
        raw_confidence = 0.80 if (primary_ok and len(draft_answer.strip()) >= 4) else 0.15
        mode = "fast_path_unverified"

    cap_reason: str | None = None
    final_conf = raw_confidence
    query_text = str(context.get("query", ""))
    is_greeting_meta = bool(_GREETING_OR_META_RE.search(query_text))
    campus_specific = estimate.needs_retrieval or (
        is_campus_service_or_process_query(query_text) and not is_greeting_meta
    )
    has_supporting_retrieval = bool(retrieval_docs) and retrieval_score >= 0.20

    if not primary_ok:
        final_conf = min(final_conf, 0.15)
        cap_reason = "primary_generation_failed"
    elif missing_info:
        final_conf = min(final_conf, 0.48)
        cap_reason = "missing_policy_info"
    elif campus_specific and not has_supporting_retrieval:
        final_conf = min(final_conf, 0.45)
        cap_reason = "no_supporting_retrieved_policy"
    elif verification is not None and (not supported or contradictions):
        final_conf = min(final_conf, 0.50)
        cap_reason = "verifier_contradiction_or_unsupported"

    final_conf = round(max(0.0, min(1.0, final_conf)), 4)
    breakdown = {
        "mode": mode,
        "verifier_support": round(verifier_support, 4) if verifier_support is not None else None,
        "retrieval_signal": round(retrieval_signal, 4) if retrieval_signal is not None else None,
        "raw_retrieval_score": round(retrieval_score, 4),
        "answer_agreement": round(answer_agreement, 4) if answer_agreement is not None else None,
        "deterministic_agreement": det_agree,
        "raw_weighted_score": round(raw_confidence, 4),
        "cap_reason": cap_reason,
    }
    return final_conf, breakdown


def make_verify_handler(verifier: AnswerVerifier):
    """Create a GraphExecutor tool handler for the 'verify' node."""

    def _handle(context: dict[str, Any]) -> dict[str, Any]:
        est = context["estimate"]
        report = verifier.verify(
            context["query"],
            context.get("draft_answer", ""),
            retrieval_docs=context.get("retrieval_docs"),
            retrieval_score=float(context.get("retrieval_score") or 0.0),
            needs_retrieval=bool(est.needs_retrieval),
            calc_result=context.get("calc_result"),
            calc_value=context.get("calc_value"),
            risk=est.risk,
        )
        context["verification"] = report.to_dict()
        return {
            "component": f"verifier({report.verifier_model})",
            "prompt_tokens": report.prompt_tokens,
            "completion_tokens": report.completion_tokens,
            "total_tokens": report.total_tokens,
            "cost_usd": report.cost_usd,
            "latency_ms": report.latency_ms,
            "retry_wait_ms": report.retry_wait_ms,
            "summary": (
                f"supported={report.supported}, score={report.support_score:.2f}, "
                f"missing_info={report.missing_info}"
            ),
        }

    return _handle


def make_confidence_handler():
    """Create a GraphExecutor tool handler for the 'confidence_check' node."""

    def _fmt(val: float | None) -> str:
        return f"{val:.2f}" if val is not None else "N/A"

    def _handle(context: dict[str, Any]) -> dict[str, Any]:
        conf, breakdown = compute_confidence(context)
        context["confidence"] = conf
        context["confidence_breakdown"] = breakdown
        return {
            "component": "multi_signal_confidence",
            "summary": (
                f"confidence={conf:.2f} "
                f"(mode={breakdown.get('mode')}, "
                f"verifier={_fmt(breakdown.get('verifier_support'))}, "
                f"retrieval={_fmt(breakdown.get('retrieval_signal'))}, "
                f"agreement={_fmt(breakdown.get('answer_agreement'))})"
            ),
        }

    return _handle
