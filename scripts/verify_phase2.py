"""Phase 2 live end-to-end check: ComplexityEstimator -> GraphPlanner -> GraphExecutor."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import get_groq_api_key
from src.estimator import ComplexityEstimator
from src.executor import GraphExecutor
from src.llm_client import GroqLLMClient
from src.planner import GraphPlanner

TEST_QUERIES = [
    "Hi! What can this student helpdesk help me with?",
    "When is the library open on weekends?",
    "If the late hostel fee is $25 per day, how much do I owe for 6 days?",
    "I missed my final exam due to hospitalization and want to file a medical appeal while avoiding academic probation.",
]


def main() -> int:
    api_key = get_groq_api_key()
    if not api_key or api_key == "your_groq_api_key_here":
        print("GROQ_API_KEY is not set in .env.")
        return 1

    llm = GroqLLMClient(api_key=api_key)
    estimator = ComplexityEstimator(llm_client=llm, use_llm=True)
    planner = GraphPlanner()
    executor = GraphExecutor(llm_client=llm)

    for idx, query in enumerate(TEST_QUERIES, start=1):
        print("=" * 72)
        print(f"Query {idx}: {query}")
        estimate = estimator.estimate(query)
        print("Estimate JSON:", json.dumps(estimate.to_dict(), indent=2))
        graph = planner.build_plan(query, estimate)
        print("Planned DAG:", graph.plan_summary)
        result = executor.execute(graph)
        print("Path Taken :", " -> ".join(result.path_taken))
        print(
            f"Telemetry  : tokens={result.total_tokens} | "
            f"latency={result.total_latency_ms} ms | cost=${result.total_cost_usd:.6f}"
        )
        print("Answer     :", result.answer[:280].replace("\n", " "))
        if result.error:
            print("Error      :", result.error)
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
