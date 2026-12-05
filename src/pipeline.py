"""Unified NeuroRoute inference pipeline wiring all Phase 1-3 components."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from config import BUDGET, SAMPLE_DOCS_DIR, BudgetConfig
from src.adaptation import AdaptationEngine, AdaptationHint
from src.calculator import SafeCalculator, make_calculate_handler
from src.escalation import EscalationManager, make_escalate_handler
from src.estimator import ComplexityEstimator, EstimatorMode
from src.executor import GraphExecutor
from src.llm_client import GroqLLMClient
from src.planner import GraphPlanner
from src.retriever import PolicyRetriever, make_retrieve_handler
from src.schemas import ExecutionResult
from src.storage import QueryStorage
from src.verifier import AnswerVerifier, make_confidence_handler, make_verify_handler


class NeuroRoutePipeline:
    """Complete self-optimizing inference pipeline for the student helpdesk."""

    def __init__(
        self,
        llm_client: GroqLLMClient | None = None,
        docs_dir: Path = SAMPLE_DOCS_DIR,
        budget: BudgetConfig = BUDGET,
        use_llm_estimator: bool = True,
        estimator_mode: EstimatorMode | None = None,
        storage: QueryStorage | None = None,
        adaptation_engine: AdaptationEngine | None = None,
    ) -> None:
        self.llm_client = llm_client or GroqLLMClient()
        self.budget = budget
        self.estimator = ComplexityEstimator(
            self.llm_client,
            use_llm=use_llm_estimator,
            mode=estimator_mode,
        )
        self.planner = GraphPlanner()
        self.retriever = PolicyRetriever(docs_dir=docs_dir)
        self.calculator = SafeCalculator(self.llm_client)
        self.verifier = AnswerVerifier(self.llm_client)
        self.adaptation_engine = adaptation_engine or (
            AdaptationEngine(storage) if storage is not None else None
        )
        self._tool_handlers = {
            "retrieve": make_retrieve_handler(self.retriever, top_k=3),
            "calculate": make_calculate_handler(self.calculator),
            "verify": make_verify_handler(self.verifier),
            "confidence_check": make_confidence_handler(),
        }

    def run(
        self,
        query: str,
        *,
        force_large: bool = False,
        adaptation_reason: str | None = None,
    ) -> ExecutionResult:
        """Estimate, adapt from memory, plan a DAG, execute, and return telemetry."""
        hint = AdaptationHint()
        if self.adaptation_engine is not None and not force_large:
            hint = self.adaptation_engine.check_query(query)
            if hint.escalate_sooner:
                force_large = hint.force_large
                adaptation_reason = hint.reason

        run_budget = self.budget
        if hint.escalate_sooner and hint.confidence_threshold_boost > 0:
            run_budget = replace(
                self.budget,
                confidence_threshold=round(
                    min(0.95, self.budget.confidence_threshold + hint.confidence_threshold_boost),
                    2,
                ),
            )

        esc_mgr = EscalationManager(
            llm_client=self.llm_client,
            retriever=self.retriever,
            verifier=self.verifier,
            budget=run_budget,
        )
        handlers = dict(self._tool_handlers)
        handlers["escalate"] = make_escalate_handler(esc_mgr)
        executor = GraphExecutor(
            llm_client=self.llm_client,
            budget=run_budget,
            tool_handlers=handlers,
        )

        estimate = self.estimator.estimate(query)
        graph = self.planner.build_plan(
            query,
            estimate,
            force_large=force_large,
            adaptation_reason=adaptation_reason,
        )
        result = executor.execute(graph)
        result.adaptation_hint = hint.to_dict() if hint.escalate_sooner else {}
        return result
