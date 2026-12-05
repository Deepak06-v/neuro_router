"""Unit tests for Phase 2: Estimator, GraphPlanner, and GraphExecutor."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from config import BudgetConfig
from src.estimator import ComplexityEstimator, rule_based_estimate
from src.executor import GraphExecutor
from src.llm_client import GroqLLMClient, ModelResponse
from src.planner import GraphPlanner
from src.schemas import QueryEstimate


class _StubLLMClient(GroqLLMClient):
    """Deterministic stub client returning queued ModelResponse objects."""

    def __init__(self, responses: list[ModelResponse]) -> None:
        super().__init__(api_key="stub-key")
        self._responses = list(responses)
        self.calls: list[dict] = []

    def chat(self, model_key_or_id, messages, **kwargs):  # type: ignore[override]
        self.calls.append({"model": model_key_or_id, "messages": messages, "kwargs": kwargs})
        return self._responses.pop(0)


def _ok_response(
    text: str,
    model_id: str = "openai/gpt-oss-20b",
    tier: str = "small",
    tokens: int = 100,
    cost: float = 0.0001,
) -> ModelResponse:
    return ModelResponse(
        ok=True,
        text=text,
        model_id=model_id,
        tier=tier,
        prompt_tokens=tokens // 2,
        completion_tokens=tokens - tokens // 2,
        total_tokens=tokens,
        latency_ms=25.0,
        cost_usd=cost,
    )


def _err_response(err: str = "Simulated API error") -> ModelResponse:
    return ModelResponse(
        ok=False,
        text="",
        model_id="openai/gpt-oss-20b",
        tier="small",
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        latency_ms=10.0,
        cost_usd=0.0,
        error=err,
        error_type="RateLimitError",
    )


def test_estimator_parses_valid_and_fenced_json():
    fenced = """```json
    {"complexity": "HIGH", "risk": "medium", "needs_retrieval": true, "needs_calculator": "false", "reason": "Policy comparison."}
    ```"""
    stub = _StubLLMClient([_ok_response(fenced, tokens=80, cost=0.00005)])
    estimator = ComplexityEstimator(llm_client=stub, mode="llm")

    est = estimator.estimate("Compare hostel refund rules for semester withdrawal.")

    assert est.source == "llm"
    assert est.complexity == "high"
    assert est.risk == "medium"
    assert est.needs_retrieval is True
    assert est.needs_calculator is False
    assert est.estimator_tokens == 80


def test_estimator_falls_back_to_rules_on_bad_json_or_api_error():
    bad_json_stub = _StubLLMClient([_ok_response("Not valid json at all")])
    est1 = ComplexityEstimator(llm_client=bad_json_stub, mode="llm").estimate(
        "Calculate total late fee for 5 days at 50 per day"
    )
    assert est1.source == "rule_fallback"
    assert est1.needs_calculator is True
    assert est1.needs_retrieval is True  # 'fee' keyword

    err_stub = _StubLLMClient([_err_response("429 Too Many Requests")])
    est2 = ComplexityEstimator(llm_client=err_stub, mode="llm").estimate(
        "I want to file a disciplinary suspension appeal"
    )
    assert est2.source == "rule_fallback"
    assert est2.risk == "high"
    assert est2.complexity == "high"


def test_rule_based_estimator_handles_trivial_and_attendance_streak_queries():
    est = rule_based_estimate("Hello, what can you help me with?")
    assert est.complexity == "low"
    assert est.risk == "low"
    assert est.needs_retrieval is False
    assert est.needs_calculator is False

    est_att = rule_based_estimate(
        "I have attended 42 of 70 classes. How many more in a row to reach 75%?"
    )
    assert est_att.needs_retrieval is True
    assert est_att.needs_calculator is True


def test_general_study_and_email_advice_skips_policy_retrieval():
    for q in [
        "How should I prepare a formal email when contacting a professor about a missed class?",
        "How can I take better notes during a fast-paced lecture course?",
        "Give me 3 quick time-management tips to study for final exams.",
    ]:
        est = ComplexityEstimator(llm_client=_StubLLMClient([]), mode="auto").estimate(q)
        assert est.needs_retrieval is False
        assert est.risk == "low"
        assert est.source == "rule_clear"

    # Policy-specific course/attendance/service/process questions (including high-risk) must retrieve
    est_drop = rule_based_estimate("Can I drop a course in Week 2 for a tuition refund?")
    assert est_drop.needs_retrieval is True
    est_att = rule_based_estimate("What is the minimum attendance rule for final exams?")
    assert est_att.needs_retrieval is True

    est_clinic = ComplexityEstimator(llm_client=_StubLLMClient([]), mode="auto").estimate(
        "Can the Student Union legal clinic review my lease?"
    )
    assert est_clinic.needs_retrieval is True
    assert est_clinic.risk == "high"

    est_retake = ComplexityEstimator(llm_client=_StubLLMClient([]), mode="auto").estimate(
        "How do I apply to re-take a missed exam?"
    )
    assert est_retake.needs_retrieval is True


def test_auto_estimator_uses_rules_for_clear_and_llm_for_ambiguous():
    # Clear case should not consume an LLM call
    stub_clear = _StubLLMClient([])
    est_clear = ComplexityEstimator(llm_client=stub_clear, mode="auto").estimate(
        "I have attended 42 of 70 classes. How many more in a row to reach 75%?"
    )
    assert est_clear.source == "rule_clear"
    assert est_clear.needs_retrieval is True
    assert est_clear.needs_calculator is True
    assert len(stub_clear.calls) == 0

    # Ambiguous query (no explicit campus/math keywords) invokes LLM estimator
    stub_amb = _StubLLMClient(
        [
            _ok_response(
                '{"complexity":"low","risk":"low","needs_retrieval":true,"needs_calculator":false,"reason":"Pool check"}'
            )
        ]
    )
    est_amb = ComplexityEstimator(llm_client=stub_amb, mode="auto").estimate(
        "What are the lifeguard hours for the Olympic swimming pool?"
    )
    assert est_amb.source == "llm"
    assert len(stub_amb.calls) == 1


def test_planner_builds_distinct_dags_and_retrieve_before_calculate():
    planner = GraphPlanner()

    # 1. Trivial query: small -> confidence_check -> escalate (no retrieve/calc/verify)
    est_simple = QueryEstimate("low", "low", False, False, "Greeting")
    g_simple = planner.build_plan("Hi", est_simple)
    assert [n.id for n in g_simple.nodes] == ["generate_small", "confidence_check", "escalate"]

    # 2. Policy + Math medium query: retrieve -> calculate -> small -> verify -> confidence_check -> escalate
    est_combo = QueryEstimate("medium", "medium", True, True, "Fee calculation")
    g_combo = planner.build_plan("Calculate hostel late fee for 4 days", est_combo)
    ids = [n.id for n in g_combo.nodes]
    assert ids == ["retrieve", "calculate", "generate_small", "verify", "confidence_check", "escalate"]
    calc_node = g_combo.get_node("calculate")
    assert calc_node is not None
    assert calc_node.depends_on == ["retrieve"]
    assert any(e.source == "retrieve" and e.target == "calculate" for e in g_combo.edges)
    gen_node = g_combo.get_node("generate_small")
    assert gen_node is not None
    assert gen_node.depends_on == ["retrieve", "calculate"]
    assert "flowchart LR" in g_combo.to_mermaid()

    # 3. High complexity/risk query routes straight to large model
    est_high = QueryEstimate("high", "high", True, False, "Appeal policy")
    g_high = planner.build_plan("How do I appeal an academic suspension?", est_high)
    assert any(n.id == "generate_large" for n in g_high.nodes)
    assert not any(n.id == "generate_small" for n in g_high.nodes)

    # 4. Adaptation override forces large model even on low-complexity estimate
    g_adapted = planner.build_plan("Simple question", est_simple, force_large=True, adaptation_reason="prior failure")
    assert any(n.id == "generate_large" for n in g_adapted.nodes)


def test_executor_passes_tool_context_and_skips_escalate_when_confident():
    est = QueryEstimate("medium", "medium", True, True, "Fee math", estimator_tokens=50, estimator_cost_usd=0.00002)
    graph = GraphPlanner().build_plan("Total fee for 3 days?", est)

    stub = _StubLLMClient([_ok_response("Your total late fee is $150.", tokens=120, cost=0.00004)])

    def fake_retrieve(ctx):
        ctx["retrieval_docs"] = [{"title": "Hostel Fee Policy (SAMPLE)", "score": 0.91, "text": "$50/day late fee."}]
        ctx["retrieval_score"] = 0.91
        return {"component": "bm25_retriever", "summary": "Found 1 doc"}

    def fake_calc(ctx):
        ctx["calc_result"] = "3 * 50 = 150"
        return {"component": "safe_calculator", "summary": "3 * 50 = 150"}

    def fake_verify(ctx):
        ctx["verification"] = {"supported": True}
        return {"component": "verifier", "summary": "Supported"}

    def fake_conf(ctx):
        ctx["confidence"] = 0.92
        ctx["confidence_breakdown"] = {"retrieval": 0.91, "verified": True}
        return {"component": "confidence_scorer", "summary": "0.92"}

    executor = GraphExecutor(
        llm_client=stub,
        tool_handlers={
            "retrieve": fake_retrieve,
            "calculate": fake_calc,
            "verify": fake_verify,
            "confidence_check": fake_conf,
        },
    )
    res = executor.execute(graph)

    assert res.answer == "Your total late fee is $150."
    assert res.total_tokens == 170  # 50 estimator + 120 generation
    assert res.total_cost_usd == pytest.approx(0.00006)
    assert res.escalated is False
    assert res.budget_exhausted is False
    assert "retrieve" in res.path_taken and "calculate" in res.path_taken and "generate_small" in res.path_taken
    # Ensure prompt passed to LLM actually included retrieved doc + calc result
    user_prompt = stub.calls[0]["messages"][1]["content"]
    assert "Hostel Fee Policy (SAMPLE)" in user_prompt
    assert "3 * 50 = 150" in user_prompt


def test_executor_enforces_max_steps_and_cost_budgets():
    est = QueryEstimate("medium", "medium", True, True, "Needs tools")
    graph = GraphPlanner().build_plan("Test budget", est)

    # max_steps = 2 should stop before generate_small
    stub = _StubLLMClient([_ok_response("Should not be reached")])
    executor_steps = GraphExecutor(
        llm_client=stub,
        budget=BudgetConfig(max_steps=2),
        tool_handlers={
            "retrieve": lambda ctx: {"summary": "ok"},
            "calculate": lambda ctx: {"summary": "ok"},
        },
    )
    res_steps = executor_steps.execute(graph)
    assert res_steps.budget_exhausted is True
    assert "max_steps" in (res_steps.budget_stop_reason or "")
    assert res_steps.referred_to_staff is True

    # max_cost_usd already exceeded by estimator cost
    est_expensive = QueryEstimate("low", "low", False, False, "Costly", estimator_cost_usd=0.05)
    g_cheap = GraphPlanner().build_plan("Hi", est_expensive)
    res_cost = GraphExecutor(llm_client=stub, budget=BudgetConfig(max_cost_usd=0.02)).execute(g_cheap)
    assert res_cost.budget_exhausted is True
    assert "max_cost_usd" in (res_cost.budget_stop_reason or "")


def test_executor_triggers_escalate_handler_when_confidence_low():
    est = QueryEstimate("low", "low", False, False, "Simple")
    graph = GraphPlanner().build_plan("Uncertain question", est)
    stub = _StubLLMClient([_ok_response("Uncertain draft")])

    def low_conf(ctx):
        ctx["confidence"] = 0.35
        return {"summary": "low conf 0.35"}

    def escalate_handler(ctx):
        ctx["escalated"] = True
        ctx["final_answer"] = "Escalated answer from large model."
        return {"component": "escalator", "summary": "Escalated"}

    res = GraphExecutor(
        llm_client=stub,
        tool_handlers={"confidence_check": low_conf, "escalate": escalate_handler},
    ).execute(graph)

    assert res.escalated is True
    assert res.answer == "Escalated answer from large model."
    assert "escalate" in res.path_taken


def test_executor_handles_llm_failure_gracefully():
    est = QueryEstimate("low", "low", False, False, "Simple")
    graph = GraphPlanner().build_plan("Hello", est)
    stub = _StubLLMClient([_err_response("Connection dropped")])

    res = GraphExecutor(llm_client=stub).execute(graph)

    assert res.referred_to_staff is True
    assert "Connection dropped" in (res.error or "")
    assert "helpdesk staff" in res.answer.lower()
