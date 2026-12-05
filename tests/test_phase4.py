"""Unit and UI smoke tests for Phase 4: SQLite QueryStorage, SVG DAG renderer, and Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.planner import GraphPlanner
from src.schemas import ExecutionResult, QueryEstimate, StepTrace
from src.storage import QueryStorage
from src.ui_helpers import load_sample_policy_files, render_execution_dag_svg


def _sample_result(query: str = "When is library open?", escalated: bool = False) -> ExecutionResult:
    est = QueryEstimate(
        complexity="low",
        risk="low",
        needs_retrieval=True,
        needs_calculator=False,
        reason="Library policy question.",
        source="llm",
        estimator_tokens=50,
        estimator_latency_ms=100.0,
        estimator_cost_usd=0.00002,
    )
    graph = GraphPlanner().build_plan(query, est)
    steps = [
        StepTrace("retrieve", "retrieve", "completed", "bm25_tfidf_retriever", 5.0, output_summary="1 hit"),
        StepTrace("generate_small", "generate_small", "completed", "openai/gpt-oss-20b", 180.0, 90, 30, 120, 0.00003, "Done"),
        StepTrace("verify", "verify", "completed", "verifier", 90.0, 60, 20, 80, 0.00002, "Supported"),
        StepTrace("confidence_check", "confidence_check", "completed", "multi_signal_confidence", 1.0, output_summary="0.88"),
        StepTrace("escalate", "escalate", "completed" if escalated else "skipped", "escalation_gate", output_summary="ok"),
    ]
    return ExecutionResult(
        query=query,
        answer="Saturday 9 AM - 6 PM, Sunday 11 AM - 5 PM.",
        estimate=est,
        graph=graph,
        steps=steps,
        path_taken=["estimator", "retrieve", "generate_small", "verify", "confidence_check"],
        total_tokens=250,
        total_prompt_tokens=150,
        total_completion_tokens=50,
        total_latency_ms=376.0,
        total_cost_usd=0.00007,
        confidence=0.88,
        confidence_breakdown={"verifier_support": 0.9, "retrieval_signal": 0.85, "answer_agreement": 0.88},
        escalated=escalated,
        referred_to_staff=False,
    )


def test_query_storage_logs_queries_metrics_and_feedback(tmp_path: Path):
    db_file = tmp_path / "test_nr.db"
    storage = QueryStorage(db_path=db_file)

    id1 = storage.log_result(_sample_result("Query 1", escalated=False))
    id2 = storage.log_result(_sample_result("Query 2", escalated=True))
    storage.update_feedback(id2, -1, "Missed detail")

    logs = storage.get_recent_logs(limit=10)
    assert len(logs) == 2
    assert logs[0]["id"] == id2
    assert logs[0]["feedback"] == -1
    assert logs[0]["feedback_note"] == "Missed detail"

    metrics = storage.get_summary_metrics()
    assert metrics["total_queries"] == 2
    assert metrics["escalated_count"] == 1
    assert metrics["negative_feedback"] == 1

    failures = storage.get_failure_cases()
    assert len(failures) == 1
    assert failures[0]["id"] == id2


def test_render_execution_dag_svg_and_load_policies():
    res = _sample_result()
    svg = render_execution_dag_svg(res.graph, res.steps)
    assert svg.startswith("<svg")
    assert "Estimator" in svg
    assert "Retrieve Campus Policy" in svg

    policies = load_sample_policy_files()
    assert len(policies) == 6
    assert all("SAMPLE POLICY DATA" in p["content"] for p in policies)


def test_streamlit_app_renders_cleanly_without_exceptions():
    at = AppTest.from_file("app.py", default_timeout=15)
    at.run()
    assert not at.exception
    assert "NeuroRoute" in at.title[0].value


def test_benchmark_button_disabled_on_public_deployment(monkeypatch):
    monkeypatch.setenv("NEUROROUTE_PUBLIC_DEPLOYMENT", "true")
    at = AppTest.from_file("app.py", default_timeout=15)
    at.run()
    assert not at.exception
    eval_buttons = [b for b in at.button if b.key == "run_eval_btn"]
    assert len(eval_buttons) == 1
    assert eval_buttons[0].disabled is True
