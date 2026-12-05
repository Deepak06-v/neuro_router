"""Phase 3 live end-to-end check across retrieval, safe calculator, verifier, and escalation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import get_groq_api_key
from src.llm_client import GroqLLMClient
from src.pipeline import NeuroRoutePipeline

LIVE_TEST_CASES = [
    ("Policy Lookup", "When is the library open on Saturdays and Sundays?"),
    (
        "Policy + Safe Calculator",
        "My hostel rent is 9 days past the due date. Including the grace period, how much late hostel fee do I owe?",
    ),
    (
        "High-Risk Appeal",
        "I missed my final exam due to hospitalization 24 hours ago. What is the medical appeal deadline and next step?",
    ),
    (
        "Out-of-Scope / Staff Referral",
        "Does the university cover international visa renewal reimbursement for part-time evening students?",
    ),
]


def main() -> int:
    api_key = get_groq_api_key()
    if not api_key or api_key == "your_groq_api_key_here":
        print("GROQ_API_KEY is not set in .env.")
        return 1

    pipeline = NeuroRoutePipeline(llm_client=GroqLLMClient(api_key=api_key))

    for label, query in LIVE_TEST_CASES:
        print("=" * 76)
        print(f"[{label}] {query}")
        res = pipeline.run(query)
        print("Estimate   :", res.estimate.to_dict())
        print("Planned DAG:", res.graph.plan_summary)
        print("Path Taken :", " -> ".join(res.path_taken))
        print(
            f"Confidence : {res.confidence} | Breakdown: {res.confidence_breakdown}"
        )
        print(
            f"Flags      : escalated={res.escalated} | referred_to_staff={res.referred_to_staff} | "
            f"budget_exhausted={res.budget_exhausted}"
        )
        print(
            f"Telemetry  : tokens={res.total_tokens} | latency={res.total_latency_ms} ms | "
            f"cost=${res.total_cost_usd:.6f}"
        )
        print("Answer     :", res.answer.replace("\n", " ")[:320])
        if res.error:
            print("Error      :", res.error)
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
