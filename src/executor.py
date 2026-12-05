"""Budget-aware DAG Executor for NeuroRoute."""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Callable

from config import BUDGET, BudgetConfig
from src.llm_client import GroqLLMClient
from src.schemas import ExecutionGraph, ExecutionResult, GraphNode, StepTrace

ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]

HELPDESK_SYSTEM_PROMPT = """You are NeuroRoute, a helpful college student helpdesk assistant.
Follow these rules strictly:
1. Be concise, accurate, and student-friendly.
2. If policy excerpts are provided in the context, base your answer strictly on those excerpts and cite the policy title.
3. If a Verified calculator output is provided in the context, treat its computed result as authoritative arithmetic truth: present that exact number as your final answer and NEVER contradict, second-guess, or recompute a different number.
4. If policy context is missing or insufficient for a specific campus rule, clearly state what you do not have instead of inventing campus rules or deadlines.
"""


def _topological_order(nodes: list[GraphNode]) -> list[GraphNode]:
    """Return nodes in a deterministic topological order respecting depends_on."""
    by_id = {n.id: n for n in nodes}
    in_degree = {n.id: len(n.depends_on) for n in nodes}
    dependents: dict[str, list[str]] = {n.id: [] for n in nodes}
    for n in nodes:
        for dep in n.depends_on:
            if dep in dependents:
                dependents[dep].append(n.id)

    queue = deque(n.id for n in nodes if in_degree[n.id] == 0)
    ordered: list[GraphNode] = []
    while queue:
        nid = queue.popleft()
        ordered.append(by_id[nid])
        for child in dependents[nid]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)

    if len(ordered) != len(nodes):
        raise ValueError("ExecutionGraph contains a cycle or missing dependency.")
    return ordered


def _build_generation_messages(context: dict[str, Any]) -> list[dict[str, str]]:
    """Build prompt messages combining the user query and upstream tool outputs."""
    sections = [f"Student question: {context['query']}"]

    retrieval_docs = context.get("retrieval_docs") or []
    if retrieval_docs:
        formatted_docs = []
        for idx, doc in enumerate(retrieval_docs, start=1):
            title = doc.get("title", f"Policy {idx}")
            score = doc.get("score", 0.0)
            snippet = doc.get("text", "")
            formatted_docs.append(f"[{idx}] {title} (relevance={score:.2f}):\n{snippet}")
        sections.append("Retrieved sample policy excerpts:\n" + "\n\n".join(formatted_docs))

    calc_result = context.get("calc_result")
    if calc_result:
        sections.append(f"Verified calculator output:\n{calc_result}")

    return [
        {"role": "system", "content": HELPDESK_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


class GraphExecutor:
    """Executes an ExecutionGraph step-by-step while enforcing step, cost, and time budgets."""

    def __init__(
        self,
        llm_client: GroqLLMClient,
        budget: BudgetConfig = BUDGET,
        tool_handlers: dict[str, ToolHandler] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.budget = budget
        self.tool_handlers: dict[str, ToolHandler] = dict(tool_handlers or {})

    def execute(self, graph: ExecutionGraph) -> ExecutionResult:
        """Run the planned DAG and return full execution trace and telemetry."""
        ordered_nodes = _topological_order(graph.nodes)
        start_wall = time.perf_counter()

        estimate = graph.estimate
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = estimate.estimator_tokens
        total_cost_usd = estimate.estimator_cost_usd
        total_retry_wait_ms = estimate.estimator_retry_wait_ms

        context: dict[str, Any] = {
            "query": graph.query,
            "estimate": estimate,
            "llm_client": self.llm_client,
            "budget": self.budget,
            "retrieval_docs": [],
            "retrieval_score": 0.0,
            "calc_result": None,
            "draft_answer": "",
            "final_answer": "",
            "primary_model": None,
            "primary_ok": False,
            "verification": None,
            "confidence": None,
            "confidence_breakdown": {},
            "escalated": False,
            "referred_to_staff": False,
            "steps_executed": 0,
            "total_cost_usd": total_cost_usd,
            "start_wall": start_wall,
        }

        steps: list[StepTrace] = []
        path_taken: list[str] = ["estimator"]
        budget_exhausted = False
        budget_stop_reason: str | None = None
        last_error: str | None = None

        for node in ordered_nodes:
            elapsed_s = time.perf_counter() - start_wall

            # Conditional edge check for escalate node: skip without consuming a step if confident.
            if node.kind == "escalate":
                conf = context.get("confidence")
                if conf is not None and conf >= self.budget.confidence_threshold:
                    steps.append(
                        StepTrace(
                            node_id=node.id,
                            kind=node.kind,
                            status="skipped",
                            component="escalation_gate",
                            output_summary=(
                                f"Confidence {conf:.2f} >= threshold "
                                f"{self.budget.confidence_threshold:.2f}; no escalation needed."
                            ),
                        )
                    )
                    continue

            # Enforce hard guardrails before executing each active node.
            if context["steps_executed"] >= self.budget.max_steps:
                budget_exhausted = True
                budget_stop_reason = f"Reached max_steps ({self.budget.max_steps})."
            elif total_cost_usd >= self.budget.max_cost_usd:
                budget_exhausted = True
                budget_stop_reason = (
                    f"Reached max_cost_usd (${total_cost_usd:.6f} >= ${self.budget.max_cost_usd:.6f})."
                )
            elif elapsed_s >= self.budget.max_time_seconds:
                budget_exhausted = True
                budget_stop_reason = (
                    f"Reached max_time_seconds ({elapsed_s:.2f}s >= {self.budget.max_time_seconds:.2f}s)."
                )

            if budget_exhausted:
                steps.append(
                    StepTrace(
                        node_id=node.id,
                        kind=node.kind,
                        status="budget_stopped",
                        component="budget_guardrail",
                        output_summary=budget_stop_reason or "Budget limit reached.",
                    )
                )
                break

            trace = self._run_node(node, context)
            steps.append(trace)
            if trace.status == "completed":
                context["steps_executed"] += 1
                path_taken.append(node.id)
            elif trace.status == "failed":
                context["steps_executed"] += 1
                path_taken.append(f"{node.id}(failed)")
                if trace.error:
                    last_error = trace.error

            total_prompt_tokens += trace.prompt_tokens
            total_completion_tokens += trace.completion_tokens
            total_tokens += trace.total_tokens
            total_cost_usd = round(total_cost_usd + trace.cost_usd, 8)
            total_retry_wait_ms = round(total_retry_wait_ms + trace.retry_wait_ms, 2)
            context["total_cost_usd"] = total_cost_usd

        # Exclude retry backoff wait time from active model/pipeline execution latency.
        exec_wall_ms = (time.perf_counter() - start_wall) * 1000.0
        exec_retry_ms = max(0.0, total_retry_wait_ms - estimate.estimator_retry_wait_ms)
        total_latency_ms = round(
            estimate.estimator_latency_ms + max(0.0, exec_wall_ms - exec_retry_ms),
            2,
        )

        final_answer = (context.get("final_answer") or context.get("draft_answer") or "").strip()
        conf = context.get("confidence")
        low_conf_on_budget_stop = budget_exhausted and (
            conf is None or conf < self.budget.confidence_threshold
        )
        if not final_answer or low_conf_on_budget_stop:
            if budget_exhausted:
                final_answer = (
                    "Execution stopped due to safety budget limits before a verified answer "
                    "could be confirmed. Please contact student helpdesk staff "
                    "(helpdesk@sample-campus.edu) for assistance."
                )
                context["referred_to_staff"] = True
            else:
                final_answer = (
                    "I could not generate a reliable response due to an upstream error. "
                    "Please try again or contact student helpdesk staff."
                )
                context["referred_to_staff"] = True

        return ExecutionResult(
            query=graph.query,
            answer=final_answer,
            estimate=estimate,
            graph=graph,
            steps=steps,
            path_taken=path_taken,
            total_tokens=total_tokens,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_latency_ms=total_latency_ms,
            total_retry_wait_ms=total_retry_wait_ms,
            total_cost_usd=total_cost_usd,
            confidence=context.get("confidence"),
            confidence_breakdown=context.get("confidence_breakdown", {}),
            escalated=bool(context.get("escalated")),
            referred_to_staff=bool(context.get("referred_to_staff")),
            budget_exhausted=budget_exhausted,
            budget_stop_reason=budget_stop_reason,
            error=last_error,
        )

    def _run_node(self, node: GraphNode, context: dict[str, Any]) -> StepTrace:
        if node.kind in ("generate_small", "generate_large"):
            tier = "small" if node.kind == "generate_small" else "large"
            messages = _build_generation_messages(context)
            resp = self.llm_client.chat(tier, messages)
            if resp.ok:
                context["draft_answer"] = resp.text
                context["final_answer"] = resp.text
                context["primary_model"] = resp.model_id
                context["primary_ok"] = True
                return StepTrace(
                    node_id=node.id,
                    kind=node.kind,
                    status="completed",
                    component=resp.model_id,
                    latency_ms=resp.latency_ms,
                    retry_wait_ms=resp.retry_wait_ms,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    total_tokens=resp.total_tokens,
                    cost_usd=resp.cost_usd,
                    output_summary=f"Generated {len(resp.text)} chars.",
                )
            context["primary_ok"] = False
            return StepTrace(
                node_id=node.id,
                kind=node.kind,
                status="failed",
                component=resp.model_id,
                latency_ms=resp.latency_ms,
                retry_wait_ms=resp.retry_wait_ms,
                error=resp.error,
                output_summary=f"LLM error: {resp.error_type}",
            )

        handler = self.tool_handlers.get(node.kind)
        if handler is not None:
            t0 = time.perf_counter()
            try:
                out = handler(context) or {}
                elapsed_ms = round(out.get("latency_ms", (time.perf_counter() - t0) * 1000.0), 2)
                return StepTrace(
                    node_id=node.id,
                    kind=node.kind,
                    status="completed",
                    component=str(out.get("component", node.kind)),
                    latency_ms=elapsed_ms,
                    retry_wait_ms=float(out.get("retry_wait_ms", 0.0)),
                    prompt_tokens=int(out.get("prompt_tokens", 0)),
                    completion_tokens=int(out.get("completion_tokens", 0)),
                    total_tokens=int(out.get("total_tokens", 0)),
                    cost_usd=float(out.get("cost_usd", 0.0)),
                    output_summary=str(out.get("summary", "Completed.")),
                )
            except Exception as exc:  # noqa: BLE001
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return StepTrace(
                    node_id=node.id,
                    kind=node.kind,
                    status="failed",
                    component=node.kind,
                    latency_ms=elapsed_ms,
                    error=str(exc),
                    output_summary=f"Tool handler error: {type(exc).__name__}",
                )

        if node.kind == "confidence_check":
            from src.verifier import compute_confidence

            conf, breakdown = compute_confidence(context)
            context["confidence"] = conf
            context["confidence_breakdown"] = breakdown
            return StepTrace(
                node_id=node.id,
                kind=node.kind,
                status="completed",
                component="multi_signal_confidence",
                output_summary=f"Confidence={conf:.2f} (mode={breakdown.get('mode')})",
            )

        return StepTrace(
            node_id=node.id,
            kind=node.kind,
            status="skipped",
            component=node.kind,
            output_summary="Tool handler not registered.",
        )
