"""Shared data models for NeuroRoute estimation, planning, and execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Level = Literal["low", "medium", "high"]
NodeKind = Literal[
    "retrieve",
    "calculate",
    "generate_small",
    "generate_large",
    "verify",
    "confidence_check",
    "escalate",
]


@dataclass
class QueryEstimate:
    """Output of the Complexity Estimator (LLM-based with rule-based fallback)."""

    complexity: Level
    risk: Level
    needs_retrieval: bool
    needs_calculator: bool
    reason: str
    source: str = "llm"  # "llm", "rule_clear", or "rule_fallback"
    estimator_tokens: int = 0
    estimator_latency_ms: float = 0.0
    estimator_cost_usd: float = 0.0
    estimator_retry_wait_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GraphNode:
    """A single node in a query-specific execution DAG."""

    id: str
    kind: NodeKind
    label: str
    depends_on: list[str] = field(default_factory=list)
    reason: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GraphEdge:
    """Directed dependency edge between two nodes."""

    source: str
    target: str
    condition: str = "always"  # "always" or "if_low_confidence"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionGraph:
    """Directed acyclic execution plan generated per query."""

    query: str
    estimate: QueryEstimate
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    plan_summary: str

    def get_node(self, node_id: str) -> GraphNode | None:
        for node in self.nodes:
            if node.id == node_id:
                return node
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "estimate": self.estimate.to_dict(),
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "plan_summary": self.plan_summary,
        }

    def to_mermaid(self) -> str:
        """Render the planned DAG as a Mermaid flowchart for UI/docs."""
        lines = ["flowchart LR"]
        for node in self.nodes:
            safe_label = node.label.replace('"', "'")
            lines.append(f'    {node.id}["{safe_label}"]')
        for edge in self.edges:
            if edge.condition == "always":
                lines.append(f"    {edge.source} --> {edge.target}")
            else:
                lines.append(f'    {edge.source} -. "{edge.condition}" .-> {edge.target}')
        return "\n".join(lines)


@dataclass
class StepTrace:
    """Telemetry captured for a single executed node."""

    node_id: str
    kind: str
    status: str  # "completed", "skipped", "failed", "budget_stopped"
    component: str
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    output_summary: str = ""
    error: str | None = None
    retry_wait_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionResult:
    """Complete result and telemetry for one NeuroRoute query run."""

    query: str
    answer: str
    estimate: QueryEstimate
    graph: ExecutionGraph
    steps: list[StepTrace] = field(default_factory=list)
    path_taken: list[str] = field(default_factory=list)
    total_tokens: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
    confidence: float | None = None
    confidence_breakdown: dict[str, Any] = field(default_factory=dict)
    escalated: bool = False
    referred_to_staff: bool = False
    budget_exhausted: bool = False
    budget_stop_reason: str | None = None
    adaptation_hint: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    total_retry_wait_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "estimate": self.estimate.to_dict(),
            "graph": self.graph.to_dict(),
            "steps": [s.to_dict() for s in self.steps],
            "path_taken": self.path_taken,
            "total_tokens": self.total_tokens,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_latency_ms": self.total_latency_ms,
            "total_retry_wait_ms": self.total_retry_wait_ms,
            "total_cost_usd": self.total_cost_usd,
            "confidence": self.confidence,
            "confidence_breakdown": self.confidence_breakdown,
            "escalated": self.escalated,
            "referred_to_staff": self.referred_to_staff,
            "budget_exhausted": self.budget_exhausted,
            "budget_stop_reason": self.budget_stop_reason,
            "adaptation_hint": self.adaptation_hint,
            "error": self.error,
        }
