"""Central configuration for NeuroRoute.

Keeps model IDs, token pricing, safety/budget limits, and file paths
in one place so nothing is scattered or hardcoded across modules.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Paths
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
SAMPLE_DOCS_DIR: Path = DATA_DIR / "sample_policies"
DB_PATH: Path = BASE_DIR / "neuroroute.db"

# Load environment variables from .env (if present) without overriding OS env vars.
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


def get_groq_api_key() -> str:
    """Return the Groq API key from the environment, or an empty string if unset."""
    return os.getenv("GROQ_API_KEY", "").strip()


def is_public_deployment() -> bool:
    """Return True when running in a public/hosted deployment environment."""
    flag = os.getenv("NEUROROUTE_PUBLIC_DEPLOYMENT", "").strip().lower()
    if flag in {"1", "true", "yes"}:
        return True
    if flag in {"0", "false", "no"}:
        return False
    if os.getenv("STREAMLIT_SHARING_MODE") or os.getenv("IS_STREAMLIT_CLOUD"):
        return True
    return "/mount/src/" in BASE_DIR.as_posix()


@dataclass(frozen=True)
class ModelConfig:
    """Configuration and pricing metadata for a single Groq LLM."""

    tier: str
    model_id: str
    display_name: str
    input_cost_per_1m: float
    output_cost_per_1m: float
    context_window: int
    default_max_completion_tokens: int
    default_temperature: float
    default_reasoning_effort: str


# Pricing below is in USD per 1,000,000 tokens (configurable here if Groq updates rates).
# Reference: Groq Console pricing for OpenAI GPT-OSS models.
MODELS: dict[str, ModelConfig] = {
    "small": ModelConfig(
        tier="small",
        model_id="openai/gpt-oss-20b",
        display_name="GPT-OSS 20B (Small)",
        input_cost_per_1m=0.17,
        output_cost_per_1m=0.36,
        context_window=131_072,
        default_max_completion_tokens=1536,
        default_temperature=0.2,
        default_reasoning_effort="low",
    ),
    "large": ModelConfig(
        tier="large",
        model_id="openai/gpt-oss-120b",
        display_name="GPT-OSS 120B (Large)",
        input_cost_per_1m=0.33,
        output_cost_per_1m=0.71,
        context_window=131_072,
        default_max_completion_tokens=2048,
        default_temperature=0.2,
        default_reasoning_effort="medium",
    ),
}

MODEL_BY_ID: dict[str, ModelConfig] = {cfg.model_id: cfg for cfg in MODELS.values()}


def resolve_model(model_key_or_id: str) -> ModelConfig:
    """Resolve either a tier name ('small'/'large') or a full model ID to ModelConfig."""
    if model_key_or_id in MODELS:
        return MODELS[model_key_or_id]
    if model_key_or_id in MODEL_BY_ID:
        return MODEL_BY_ID[model_key_or_id]
    raise ValueError(
        f"Unknown model '{model_key_or_id}'. Expected one of "
        f"{list(MODELS.keys()) + list(MODEL_BY_ID.keys())}."
    )


@dataclass(frozen=True)
class BudgetConfig:
    """Execution guardrails and API retry settings."""

    max_steps: int = 6
    max_cost_usd: float = 0.02
    max_time_seconds: float = 20.0
    confidence_threshold: float = 0.72
    request_timeout_seconds: float = 20.0
    max_retries: int = 3
    retry_base_delay_seconds: float = 1.0


BUDGET = BudgetConfig()
