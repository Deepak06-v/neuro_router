"""Unit tests for Phase 3: Retriever, SafeCalculator, Verifier, Confidence, and Escalation."""

from __future__ import annotations

import json

import pytest

from config import BudgetConfig, SAMPLE_DOCS_DIR
from src.calculator import SafeCalculator, UnsafeExpressionError, safe_eval_expr
from src.llm_client import GroqLLMClient, ModelResponse
from src.pipeline import NeuroRoutePipeline
from src.retriever import PolicyRetriever
from src.verifier import compute_confidence
from src.schemas import QueryEstimate


class _QueuedStubLLM(GroqLLMClient):
    def __init__(self, responses: list[ModelResponse]) -> None:
        super().__init__(api_key="stub-key")
        self._responses = list(responses)
        self.calls: list[dict] = []

    def chat(self, model_key_or_id, messages, **kwargs):  # type: ignore[override]
        self.calls.append({"model": model_key_or_id, "messages": messages})
        return self._responses.pop(0)


def _resp(text: str, tier: str = "small", tokens: int = 80, cost: float = 0.00005) -> ModelResponse:
    model_id = "openai/gpt-oss-120b" if tier == "large" else "openai/gpt-oss-20b"
    return ModelResponse(
        ok=True,
        text=text,
        model_id=model_id,
        tier=tier,
        prompt_tokens=tokens // 2,
        completion_tokens=tokens - tokens // 2,
        total_tokens=tokens,
        latency_ms=20.0,
        cost_usd=cost,
    )


# --- 1. Retriever Tests ---

def test_retriever_finds_relevant_sample_policies_and_rejects_irrelevant():
    retriever = PolicyRetriever(docs_dir=SAMPLE_DOCS_DIR)
    assert len(retriever.chunks) >= 12

    lib_hits = retriever.search("What are the library hours on Sunday?", top_k=3)
    assert len(lib_hits) >= 1
    assert "Library" in lib_hits[0].title
    assert lib_hits[0].score >= 0.25

    hostel_hits = retriever.search("What is the late hostel fee and grace period?", top_k=3)
    assert any("Hostel" in h.title for h in hostel_hits)

    oos_hits = retriever.search("Where is the campus submarine docking bay?", top_k=3)
    top_oos = oos_hits[0].score if oos_hits else 0.0
    assert top_oos < 0.20


# --- 2. Safe Calculator Tests (No eval) ---

def test_safe_eval_expr_arithmetic():
    assert safe_eval_expr("25 * 6") == 150.0
    assert safe_eval_expr("(9 - 5) * 25") == 100.0
    assert safe_eval_expr("(0.75 * 70 - 42) / (1 - 0.75)") == 42.0
    assert safe_eval_expr("(4 * 4.0 + 3 * 3.0) / 7") == pytest.approx(3.571429)
    assert safe_eval_expr("-10 + 3 ** 2") == -1.0


@pytest.mark.parametrize(
    "bad_expr",
    [
        "__import__('os').system('whoami')",
        "open('secret.txt').read()",
        "eval('1+1')",
        "(1).__class__.__mro__",
        "10 / 0",
        "9 ** 999",
        "True + 1",
        "x + 5",
    ],
)
def test_safe_eval_expr_blocks_unsafe_and_invalid_inputs(bad_expr: str):
    with pytest.raises(UnsafeExpressionError):
        safe_eval_expr(bad_expr)


def test_safe_calculator_word_problem_uses_llm_extractor_plus_ast():
    stub = _QueuedStubLLM(
        [_resp(json.dumps({"expression": "(9 - 5) * 25", "explanation": "5-day grace period subtracted."}))]
    )
    calc = SafeCalculator(llm_client=stub)
    out = calc.compute(
        "My hostel rent is 9 days late. How much is the fine?",
        retrieval_docs=[{"title": "Hostel Policy", "text": "5-day grace period, then $25/day."}],
    )
    assert out.ok is True
    assert out.value == 100.0
    assert "100" in out.formatted


# --- 3. Multi-Signal Confidence Tests ---

def test_confidence_combines_verifier_retrieval_and_numeric_agreement():
    est = QueryEstimate("medium", "medium", True, True, "Fee math")
    ctx_good = {
        "estimate": est,
        "primary_ok": True,
        "draft_answer": "With the 5-day grace period, 9 days late costs $100.",
        "retrieval_docs": [{"text": "5-day grace period then $25 per day late hostel fee."}],
        "retrieval_score": 0.65,
        "calc_value": 100.0,
        "verification": {
            "supported": True,
            "support_score": 0.92,
            "independent_agrees": True,
            "missing_info": False,
            "contradictions": [],
        },
    }
    conf_good, breakdown = compute_confidence(ctx_good)
    assert conf_good >= 0.72
    assert breakdown["cap_reason"] is None

    # Numeric mismatch drops deterministic agreement and fails if missing_info/contradiction
    ctx_bad = dict(ctx_good)
    ctx_bad["draft_answer"] = "You owe $999."
    ctx_bad["verification"] = {
        "supported": False,
        "support_score": 0.30,
        "independent_agrees": False,
        "missing_info": False,
        "contradictions": ["Wrong total compared to calculator."],
    }
    conf_bad, breakdown_bad = compute_confidence(ctx_bad)
    assert conf_bad < 0.72
    assert breakdown_bad["deterministic_agreement"] < 0.5

    # Fast-path unverified query does not fabricate verifier/retrieval 0.85 scores
    est_fast = QueryEstimate("low", "low", False, False, "Greeting")
    ctx_fast = {
        "estimate": est_fast,
        "primary_ok": True,
        "draft_answer": "Hello! How can I help?",
        "retrieval_docs": [],
        "retrieval_score": 0.0,
        "calc_value": None,
        "verification": None,
    }
    from src.verifier import AnswerVerifier, make_confidence_handler

    summary = make_confidence_handler()(ctx_fast)
    assert ctx_fast["confidence_breakdown"]["mode"] == "fast_path_unverified"
    assert ctx_fast["confidence_breakdown"]["verifier_support"] is None
    assert ctx_fast["confidence_breakdown"]["retrieval_signal"] is None
    assert "N/A" in summary["summary"]

    # Verifier API failure returns unverified 0.0 instead of hardcoded 0.55
    err_resp = ModelResponse(
        ok=False,
        text="",
        model_id="openai/gpt-oss-20b",
        tier="small",
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        latency_ms=5.0,
        cost_usd=0.0,
        error="API down",
        error_type="APIConnectionError",
    )
    report = AnswerVerifier(_QueuedStubLLM([err_resp])).verify("Hi", "Hello")
    assert report.supported is False
    assert report.support_score == 0.0
    assert report.independent_agrees is False

    # Campus-specific answer with no supporting retrieved text must not get high confidence
    est_campus_unflagged = QueryEstimate("high", "high", False, False, "Legal clinic")
    ctx_no_ret = {
        "query": "Can the Student Union legal clinic review my lease?",
        "estimate": est_campus_unflagged,
        "primary_ok": True,
        "draft_answer": "The Student Union legal clinic may offer brief guidance on your lease.",
        "retrieval_docs": [],
        "retrieval_score": 0.0,
        "calc_value": None,
        "verification": {
            "supported": True,
            "support_score": 0.95,
            "independent_agrees": True,
            "missing_info": False,
            "contradictions": [],
        },
    }
    conf_no_ret, bd_no_ret = compute_confidence(ctx_no_ret)
    assert conf_no_ret <= 0.45
    assert bd_no_ret["cap_reason"] == "no_supporting_retrieved_policy"


def test_verifier_skips_llm_for_low_risk_passing_deterministic_checks():
    from src.verifier import AnswerVerifier

    stub = _QueuedStubLLM([])
    report = AnswerVerifier(stub).verify(
        "What are library hours on Saturday and overdue fine?",
        "Per Library Services Policy, Saturday hours are 9 AM to 6 PM and overdue fine is $1.5 per day.",
        retrieval_docs=[
            {
                "title": "Library Services Policy",
                "text": "Saturday: 9:00 AM to 6:00 PM. Overdue fine: $1.50 per day.",
            }
        ],
        retrieval_score=0.62,
        needs_retrieval=True,
        risk="low",
    )
    assert report.supported is True
    assert report.verifier_model == "deterministic_checks"
    assert len(stub.calls) == 0


def test_verifier_fails_deterministic_check_on_ungrounded_time_and_calls_llm():
    from src.verifier import AnswerVerifier, _passes_low_risk_deterministic_checks

    docs = [{"title": "Library Services Policy", "text": "Saturday: 9:00 AM to 6:00 PM."}]
    passed, _ = _passes_low_risk_deterministic_checks(
        "When is the library open on Saturday?",
        "The library is open Saturday 2:00 AM to 3:00 AM.",
        needs_retrieval=True,
        retrieval_docs=docs,
        retrieval_score=0.70,
        calc_result=None,
        calc_value=None,
    )
    assert passed is False

    stub = _QueuedStubLLM(
        [
            _resp(
                json.dumps(
                    {
                        "supported": False,
                        "support_score": 0.1,
                        "independent_agrees": False,
                        "missing_info": False,
                        "contradictions": ["Saturday hours are 9:00 AM to 6:00 PM, not 2:00 AM to 3:00 AM."],
                        "reason": "Wrong hours.",
                    }
                )
            )
        ]
    )
    report = AnswerVerifier(stub).verify(
        "When is the library open on Saturday?",
        "The library is open Saturday 2:00 AM to 3:00 AM.",
        retrieval_docs=docs,
        retrieval_score=0.70,
        needs_retrieval=True,
        risk="low",
    )
    assert len(stub.calls) == 1
    assert report.supported is False
    assert report.verifier_model != "deterministic_checks"


def test_choose_staff_office_matches_whole_words():
    from src.escalation import _choose_staff_office

    pool_query = "What are the lifeguard hours and lap lane booking rules for the campus Olympic swimming pool?"
    office = _choose_staff_office(pool_query)
    assert "helpdesk@sample-campus.edu" in office
    assert "library-desk" not in office

    lib_office = _choose_staff_office("How many books can I borrow from the library?")
    assert "library-desk@sample-campus.edu" in lib_office


# --- 4. Escalation & Staff Referral Tests ---

def test_pipeline_escalates_from_small_to_large_and_resolves():
    # Sequence of LLM calls:
    # 1. Estimator -> medium/low with retrieval
    # 2. Small draft -> weak answer
    # 3. Verifier on small -> low support (triggers escalation)
    # 4. Large escalation draft -> strong answer
    # 5. Verifier on large -> high support
    stub = _QueuedStubLLM(
        [
            _resp(json.dumps({
                "complexity": "medium",
                "risk": "low",
                "needs_retrieval": True,
                "needs_calculator": False,
                "reason": "Needs library policy lookup.",
            })),
            _resp("Maybe 5 PM?", tier="small"),
            _resp(json.dumps({
                "supported": False,
                "support_score": 0.30,
                "independent_agrees": False,
                "missing_info": False,
                "contradictions": ["Incomplete hours."],
                "reason": "Missing Saturday hours.",
            })),
            _resp("Per Library Services Policy, Saturday hours are 9:00 AM to 6:00 PM and Sunday is 11:00 AM to 5:00 PM.", tier="large"),
            _resp(json.dumps({
                "supported": True,
                "support_score": 0.95,
                "independent_agrees": True,
                "missing_info": False,
                "contradictions": [],
                "reason": "Matches Library Services Policy.",
            }), tier="large"),
        ]
    )
    pipeline = NeuroRoutePipeline(llm_client=stub, estimator_mode="llm")
    res = pipeline.run("When is the library open on weekends?")

    assert res.escalated is True
    assert res.referred_to_staff is False
    assert res.confidence is not None and res.confidence >= 0.72
    assert "9:00 AM to 6:00 PM" in res.answer
    assert "escalate" in res.path_taken


def test_pipeline_refers_to_staff_when_still_unsupported_after_escalation():
    stub = _QueuedStubLLM(
        [
            _resp(json.dumps({
                "complexity": "low",
                "risk": "medium",
                "needs_retrieval": True,
                "needs_calculator": False,
                "reason": "Campus shuttle query.",
            })),
            _resp("I am not sure about the campus helicopter schedule.", tier="small"),
            _resp(json.dumps({
                "supported": False,
                "support_score": 0.25,
                "independent_agrees": False,
                "missing_info": True,
                "contradictions": [],
                "reason": "No helicopter policy exists in sample documents.",
            })),
            _resp("There is no policy covering a campus helicopter service.", tier="large"),
            _resp(json.dumps({
                "supported": True,
                "support_score": 0.80,
                "independent_agrees": True,
                "missing_info": True,
                "contradictions": [],
                "reason": "Topic is outside sample campus policies.",
            }), tier="large"),
        ]
    )
    pipeline = NeuroRoutePipeline(llm_client=stub, estimator_mode="llm")
    res = pipeline.run("What is the fee for campus helicopter parking?")

    assert res.escalated is True
    assert res.referred_to_staff is True
    assert "sample-campus.edu" in res.answer
    assert "No helicopter policy exists" not in res.answer
    assert "sample campus policy documents do not cover" in res.answer


def test_escalation_respects_budget_cap():
    stub = _QueuedStubLLM(
        [
            _resp(json.dumps({
                "complexity": "low",
                "risk": "medium",
                "needs_retrieval": True,
                "needs_calculator": False,
                "reason": "Policy query.",
            })),
            _resp("Uncertain draft.", tier="small"),
            _resp(json.dumps({
                "supported": False,
                "support_score": 0.20,
                "independent_agrees": False,
                "missing_info": True,
                "contradictions": [],
                "reason": "Low support.",
            })),
        ]
    )
    # max_steps=4 allows retrieve(1), generate_small(2), verify(3), confidence_check(4), then escalate hits max_steps!
    pipeline = NeuroRoutePipeline(llm_client=stub, budget=BudgetConfig(max_steps=4), estimator_mode="llm")
    res = pipeline.run("What are library hours?")

    assert res.budget_exhausted is True
    assert res.referred_to_staff is True
