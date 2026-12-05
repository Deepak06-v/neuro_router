"""Dynamic Model/Tool Execution Graph Planner.

Constructs a query-specific DAG from complexity, risk, tool requirements,
and optional adaptation hints rather than choosing from 3 fixed routes.
"""

from __future__ import annotations

from src.schemas import ExecutionGraph, GraphEdge, GraphNode, QueryEstimate


class GraphPlanner:
    """Builds a compositional DAG of model and tool steps for each query."""

    def build_plan(
        self,
        query: str,
        estimate: QueryEstimate,
        *,
        force_large: bool = False,
        adaptation_reason: str | None = None,
    ) -> ExecutionGraph:
        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []
        prep_node_ids: list[str] = []

        # 1. Sequential preparation tools: policy retrieval always precedes calculation
        # so the calculator can apply retrieved policy rules (grace periods, thresholds, rates).
        if estimate.needs_retrieval:
            nodes.append(
                GraphNode(
                    id="retrieve",
                    kind="retrieve",
                    label="Retrieve Campus Policy",
                    depends_on=[],
                    reason="Query references university policies, deadlines, or services.",
                )
            )
            prep_node_ids.append("retrieve")

        if estimate.needs_calculator:
            calc_deps = ["retrieve"] if "retrieve" in prep_node_ids else []
            nodes.append(
                GraphNode(
                    id="calculate",
                    kind="calculate",
                    label="Safe Calculator",
                    depends_on=calc_deps,
                    reason=(
                        "Compute numeric result using retrieved policy rules."
                        if calc_deps
                        else "Query requires numeric or arithmetic calculation."
                    ),
                )
            )
            for dep in calc_deps:
                edges.append(GraphEdge(source=dep, target="calculate", condition="always"))
            prep_node_ids.append("calculate")

        # 2. Primary generator selection.
        use_large_primary = (
            force_large
            or estimate.complexity == "high"
            or (estimate.risk == "high" and estimate.complexity != "low")
        )
        primary_id = "generate_large" if use_large_primary else "generate_small"
        primary_label = (
            "Large Model (GPT-OSS 120B)" if use_large_primary else "Small Model (GPT-OSS 20B)"
        )
        if force_large and adaptation_reason:
            primary_reason = f"Adaptation override to large model: {adaptation_reason}"
        elif use_large_primary:
            primary_reason = (
                f"High complexity ({estimate.complexity}) or elevated risk ({estimate.risk}) "
                "warrants stronger reasoning."
            )
        else:
            primary_reason = (
                f"Complexity={estimate.complexity}, risk={estimate.risk} fits fast/low-cost small model."
            )

        nodes.append(
            GraphNode(
                id=primary_id,
                kind=primary_id,
                label=primary_label,
                depends_on=list(prep_node_ids),
                reason=primary_reason,
            )
        )
        for prep_id in prep_node_ids:
            edges.append(GraphEdge(source=prep_id, target=primary_id, condition="always"))

        # 3. Verification stage for non-trivial, policy-grounded, or numeric queries.
        needs_verifier = (
            estimate.risk in ("medium", "high")
            or estimate.complexity in ("medium", "high")
            or estimate.needs_retrieval
            or estimate.needs_calculator
        )
        confidence_deps = [primary_id]
        if needs_verifier:
            verify_deps = [primary_id]
            if "retrieve" in prep_node_ids:
                verify_deps.append("retrieve")
            nodes.append(
                GraphNode(
                    id="verify",
                    kind="verify",
                    label="Verify Answer & Grounding",
                    depends_on=verify_deps,
                    reason=(
                        f"Check factual/numeric accuracy because risk={estimate.risk}, "
                        f"complexity={estimate.complexity}."
                    ),
                )
            )
            for dep in verify_deps:
                edges.append(GraphEdge(source=dep, target="verify", condition="always"))
            confidence_deps = ["verify"]

        # 4. Multi-signal confidence gate.
        nodes.append(
            GraphNode(
                id="confidence_check",
                kind="confidence_check",
                label="Confidence Check",
                depends_on=confidence_deps,
                reason="Combine verifier, retrieval, and model signals before terminating.",
            )
        )
        for dep in confidence_deps:
            edges.append(GraphEdge(source=dep, target="confidence_check", condition="always"))

        # 5. Conditional escalation node (runs only when confidence falls below threshold).
        if not use_large_primary or estimate.risk in ("medium", "high") or needs_verifier:
            nodes.append(
                GraphNode(
                    id="escalate",
                    kind="escalate",
                    label="Escalate / Refer to Staff",
                    depends_on=["confidence_check"],
                    reason="Triggered only if confidence is below threshold.",
                )
            )
            edges.append(
                GraphEdge(
                    source="confidence_check",
                    target="escalate",
                    condition="if_low_confidence",
                )
            )

        summary_parts = [n.id for n in nodes]
        plan_summary = " -> ".join(summary_parts)

        return ExecutionGraph(
            query=query,
            estimate=estimate,
            nodes=nodes,
            edges=edges,
            plan_summary=plan_summary,
        )
