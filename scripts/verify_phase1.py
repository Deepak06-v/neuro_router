"""Phase 1 live verification script for Groq API key and model availability."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repo root is importable when running `python scripts/verify_phase1.py`.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import MODELS, get_groq_api_key
from src.llm_client import GroqLLMClient


def main() -> int:
    api_key = get_groq_api_key()
    if not api_key or api_key == "your_groq_api_key_here":
        print("GROQ_API_KEY is not set.")
        print("Create a .env file in the project root with:")
        print("  GROQ_API_KEY=your_real_key")
        print("Then re-run: python scripts/verify_phase1.py")
        return 1

    client = GroqLLMClient(api_key=api_key)

    print("1) Checking model availability on your Groq account...")
    availability = client.check_configured_models()
    all_available = True
    for tier, info in availability.items():
        status = "AVAILABLE" if info["available"] else f"UNAVAILABLE ({info['error'] or 'not in account model list'})"
        print(f"   - {tier} ({info['model_id']}): {status}")
        if not info["available"]:
            all_available = False

    print("\n2) Running live test completion on each configured model...")
    test_messages = [
        {"role": "system", "content": "You are a concise university helpdesk assistant."},
        {"role": "user", "content": "Reply with one short sentence confirming you are online."},
    ]

    all_calls_ok = True
    for tier, cfg in MODELS.items():
        resp = client.chat(tier, test_messages, max_completion_tokens=256, reasoning_effort="low")
        if resp.ok:
            print(
                f"   - {tier} ({cfg.model_id}): OK | "
                f"tokens={resp.total_tokens} (in={resp.prompt_tokens}, out={resp.completion_tokens}) | "
                f"latency={resp.latency_ms} ms | cost=${resp.cost_usd:.6f}"
            )
            print(f"     reply: {resp.text}")
        else:
            all_calls_ok = False
            print(f"   - {tier} ({cfg.model_id}): FAILED ({resp.error_type}: {resp.error})")

    return 0 if (all_available and all_calls_ok) else 2


if __name__ == "__main__":
    raise SystemExit(main())
