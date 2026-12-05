"""CLI script to execute the 40-query NeuroRoute vs Always-Large benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import get_groq_api_key
from src.evaluator import run_evaluation


def main() -> int:
    api_key = get_groq_api_key()
    if not api_key or api_key == "your_groq_api_key_here":
        print("GROQ_API_KEY is not set in .env.")
        return 1

    def _on_progress(idx: int, total: int, rec: dict) -> None:
        nr = rec["neuroroute"]
        bl = rec["always_large"]
        print(
            f"[{idx:02d}/{total:02d}] {rec['id']} ({rec['category']}) | "
            f"NR={'PASS' if nr['correct'] else 'FAIL'} (${nr['cost_usd']:.5f}, {nr['latency_ms']:.0f}ms) | "
            f"Large={'PASS' if bl['correct'] else 'FAIL'} (${bl['cost_usd']:.5f}, {bl['latency_ms']:.0f}ms)"
        )

    payload = run_evaluation(
        inter_query_delay_s=1.2,
        rate_limit_cooldown_s=15.0,
        progress_callback=_on_progress,
    )
    print("\n=== BENCHMARK SUMMARY ===")
    print(json.dumps(payload["summary"], indent=2))
    print(f"\nSaved chart to: {payload['chart_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
