"""Unit tests for Phase 5: AdaptationEngine, 40-query dataset, Evaluator, and Charting."""

from __future__ import annotations

import json
from pathlib import Path

from src.adaptation import AdaptationEngine
from src.evaluator import (
    AlwaysLargeBaseline,
    EVAL_QUERIES_PATH,
    generate_comparison_chart,
    load_eval_queries,
    score_prediction,
    summarize_results,
)
from src.llm_client import GroqLLMClient, ModelResponse
from src.pipeline import NeuroRoutePipeline
from src.planner import GraphPlanner
from src.schemas import ExecutionResult, QueryEstimate
from src.storage import QueryStorage


class _StubLLM(GroqLLMClient):
    def __init__(self, responses: list[ModelResponse]) -> None:
        super().__init__(api_key="stub-key")
        self._responses = list(responses)
        self.calls: list[str] = []

    def chat(self, model_key_or_id, messages, **kwargs):  # type: ignore[override]
        self.calls.append(model_key_or_id)
        return self._responses.pop(0)


def _ok(text: str, tier: str = "small") -> ModelResponse:
    model_id = "openai/gpt-oss-120b" if tier == "large" else "openai/gpt-oss-20b"
    return ModelResponse(
        ok=True,
        text=text,
        model_id=model_id,
        tier=tier,
        prompt_tokens=40,
        completion_tokens=20,
        total_tokens=60,
        latency_ms=15.0,
        cost_usd=0.00005 if tier == "small" else 0.00012,
    )


def test_adaptation_engine_forces_large_for_similar_past_failure(tmp_path: Path):
    storage = QueryStorage(db_path=tmp_path / "adapt.db")
    est = QueryEstimate("low", "low", True, False, "Hostel question")
    graph = GraphPlanner().build_plan("What is the hostel late fee after grace period?", est)
    failed_res = ExecutionResult(
        query="What is the hostel late fee after grace period?",
        answer="Incorrect guess",
        estimate=est,
        graph=graph,
        total_tokens=100,
        total_latency_ms=50.0,
        total_cost_usd=0.00003,
        confidence=0.60,
        escalated=True,
        referred_to_staff=False,
    )
    row_id = storage.log_result(failed_res)
    storage.update_feedback(row_id, -1, "Wrong late fee rate")

    engine = AdaptationEngine(storage, similarity_threshold=0.40)

    # Similar future query should trigger escalate_sooner + force_large
    hint = engine.check_query("How much is the hostel late fee after the grace period?")
    assert hint.escalate_sooner is True
    assert hint.force_large is True
    assert hint.matched_log_id == row_id

    # Unrelated query should NOT trigger adaptation
    unrelated_hint = engine.check_query("Where can I book a group study room in the library?")
    assert unrelated_hint.escalate_sooner is False

    # End-to-end pipeline test: low-complexity estimate still routes to generate_large due to adaptation
    stub = _StubLLM(
        [
            _ok(json.dumps({
                "complexity": "low",
                "risk": "low",
                "needs_retrieval": True,
                "needs_calculator": False,
                "reason": "Simple fee lookup.",
            })),
            _ok("After the 5-day grace period, the hostel late fee is $25 per day.", tier="large"),
            _ok(json.dumps({
                "supported": True,
                "support_score": 0.95,
                "independent_agrees": True,
                "missing_info": False,
                "contradictions": [],
                "reason": "Matches hostel policy.",
            })),
        ]
    )
    pipeline = NeuroRoutePipeline(llm_client=stub, storage=storage, estimator_mode="llm")
    res = pipeline.run("How much is the hostel late fee after the grace period?")
    assert "generate_large" in res.path_taken
    assert res.adaptation_hint.get("force_large") is True


def test_eval_queries_dataset_has_40_valid_items():
    queries = load_eval_queries(EVAL_QUERIES_PATH)
    assert len(queries) == 40
    ids = {q["id"] for q in queries}
    assert len(ids) == 40
    cats = {q["category"] for q in queries}
    assert {"simple_general", "policy_lookup", "policy_calculation", "high_risk_appeal", "out_of_scope"} == cats


def test_score_prediction_and_summary_chart(tmp_path: Path):
    item_math = {
        "id": "Q26",
        "category": "policy_calculation",
        "expect_referral": False,
        "expected_all": ["1450"],
        "expected_any": ["$1,450", "1450"],
    }
    ok1, _ = score_prediction("Your net refund is $1,450.00 after the admin fee.", item_math)
    assert ok1 is True
    ok2, _ = score_prediction("Error: API failed", item_math)
    assert ok2 is False

    item_oos = {"id": "Q35", "category": "out_of_scope", "expect_referral": True, "expected_all": [], "expected_any": []}
    ok_oos, _ = score_prediction("Please contact helpdesk@sample-campus.edu.", item_oos, referred_to_staff=True)
    assert ok_oos is True
    bad_oos, _ = score_prediction("Yes, the university reimburses $500 automatically.", item_oos, referred_to_staff=False)
    assert bad_oos is False
    err_oos, _ = score_prediction(
        "Execution stopped due to safety budget limits.",
        item_oos,
        referred_to_staff=True,
        budget_exhausted=True,
    )
    assert err_oos is False

    records = [
        {
            "id": "Q01",
            "category": "simple_general",
            "neuroroute": {"correct": True, "latency_ms": 500.0, "cost_usd": 0.0001, "tokens": 200, "escalated": False, "referred_to_staff": False, "error": None},
            "always_large": {"correct": True, "latency_ms": 900.0, "cost_usd": 0.0005, "tokens": 400, "error": None},
        },
        {
            "id": "Q35",
            "category": "out_of_scope",
            "neuroroute": {"correct": True, "latency_ms": 800.0, "cost_usd": 0.0003, "tokens": 350, "escalated": True, "referred_to_staff": True, "error": None},
            "always_large": {"correct": False, "latency_ms": 950.0, "cost_usd": 0.0005, "tokens": 420, "error": None},
        },
    ]
    summary = summarize_results(records)
    assert summary["total_queries"] == 2
    assert summary["neuroroute"]["accuracy"] == 1.0
    assert summary["always_large"]["accuracy"] == 0.5
    assert summary["cost_savings_pct"] == 60.0

    chart_file = tmp_path / "eval_chart.png"
    out_path = generate_comparison_chart(summary, chart_path=chart_file)
    assert out_path.exists() and out_path.stat().st_size > 1000


def test_always_large_baseline_uses_large_tier():
    stub = _StubLLM([_ok("Saturday 9:00 AM to 6:00 PM.", tier="large")])
    bl = AlwaysLargeBaseline(llm_client=stub)
    res = bl.run("When is the library open on Saturday?")
    assert stub.calls == ["large"]
    assert res.total_cost_usd > 0
    assert "9:00 AM" in res.answer
