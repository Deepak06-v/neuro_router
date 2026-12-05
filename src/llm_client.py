"""Groq API client wrapper with token/cost tracking and resilient error handling."""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from typing import Any

import groq
from groq import Groq

from config import BUDGET, MODELS, ModelConfig, get_groq_api_key, resolve_model

RETRYABLE_ERRORS = (
    groq.RateLimitError,
    groq.APITimeoutError,
    groq.APIConnectionError,
    groq.InternalServerError,
)


@dataclass
class ModelResponse:
    """Structured result returned by every LLM call."""

    ok: bool
    text: str
    model_id: str
    tier: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    cost_usd: float
    retry_wait_ms: float = 0.0
    reasoning: str | None = None
    error: str | None = None
    error_type: str | None = None
    attempts: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


def compute_cost_usd(
    model_cfg: ModelConfig, prompt_tokens: int, completion_tokens: int
) -> float:
    """Calculate call cost in USD from token counts and configured 1M-token rates."""
    input_cost = (max(0, prompt_tokens) / 1_000_000.0) * model_cfg.input_cost_per_1m
    output_cost = (max(0, completion_tokens) / 1_000_000.0) * model_cfg.output_cost_per_1m
    return round(input_cost + output_cost, 8)


class GroqLLMClient:
    """Thin, safe wrapper around the official Groq Python SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        client: Any | None = None,
        max_retries: int = BUDGET.max_retries,
        retry_base_delay: float = BUDGET.retry_base_delay_seconds,
        timeout: float = BUDGET.request_timeout_seconds,
    ) -> None:
        self.api_key = (api_key if api_key is not None else get_groq_api_key()).strip()
        self._injected_client = client
        self._client: Any | None = client
        self.max_retries = max(1, max_retries)
        self.retry_base_delay = max(0.0, retry_base_delay)
        self.timeout = timeout

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key or self.api_key == "your_groq_api_key_here":
            raise ValueError(
                "GROQ_API_KEY is missing or still set to the placeholder value. "
                "Add a valid key to your .env file."
            )
        # We manage retries ourselves so we can log attempt counts and rate-limit waits cleanly.
        self._client = Groq(api_key=self.api_key, timeout=self.timeout, max_retries=0)
        return self._client

    def list_available_models(self) -> tuple[set[str], str | None]:
        """Fetch all model IDs currently accessible to this Groq API key."""
        try:
            client = self._get_client()
            response = client.models.list()
            model_ids = {item.id for item in getattr(response, "data", []) if getattr(item, "id", None)}
            return model_ids, None
        except Exception as exc:  # noqa: BLE001
            return set(), f"{type(exc).__name__}: {exc}"

    def check_configured_models(self) -> dict[str, dict[str, Any]]:
        """Check whether the small and large models in config.py are available on Groq."""
        available_ids, err = self.list_available_models()
        report: dict[str, dict[str, Any]] = {}
        for tier, cfg in MODELS.items():
            report[tier] = {
                "model_id": cfg.model_id,
                "display_name": cfg.display_name,
                "available": cfg.model_id in available_ids if err is None else False,
                "error": err,
            }
        return report

    def chat(
        self,
        model_key_or_id: str,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_completion_tokens: int | None = None,
        reasoning_effort: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ModelResponse:
        """Run a chat completion call with retries, latency timing, and cost accounting."""
        cfg = resolve_model(model_key_or_id)
        temp = cfg.default_temperature if temperature is None else temperature
        max_tokens = (
            cfg.default_max_completion_tokens
            if max_completion_tokens is None
            else max_completion_tokens
        )
        effort = cfg.default_reasoning_effort if reasoning_effort is None else reasoning_effort

        try:
            client = self._get_client()
        except Exception as exc:  # noqa: BLE001
            return ModelResponse(
                ok=False,
                text="",
                model_id=cfg.model_id,
                tier=cfg.tier,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                latency_ms=0.0,
                cost_usd=0.0,
                error=str(exc),
                error_type=type(exc).__name__,
                attempts=0,
            )

        kwargs: dict[str, Any] = {
            "model": cfg.model_id,
            "messages": messages,
            "temperature": temp,
            "max_completion_tokens": max_tokens,
            "reasoning_effort": effort,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        start_time = time.perf_counter()
        total_sleep_s = 0.0
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                completion = client.chat.completions.create(**kwargs)
                total_wall_ms = (time.perf_counter() - start_time) * 1000.0
                retry_wait_ms = round(total_sleep_s * 1000.0, 2)
                elapsed_ms = round(max(0.0, total_wall_ms - retry_wait_ms), 2)

                choice = completion.choices[0]
                message = choice.message
                content = (getattr(message, "content", None) or "").strip()
                reasoning = getattr(message, "reasoning", None)

                usage = getattr(completion, "usage", None)
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                total_tokens = int(
                    getattr(usage, "total_tokens", prompt_tokens + completion_tokens)
                    or (prompt_tokens + completion_tokens)
                )
                cost_usd = compute_cost_usd(cfg, prompt_tokens, completion_tokens)

                return ModelResponse(
                    ok=True,
                    text=content,
                    model_id=cfg.model_id,
                    tier=cfg.tier,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    latency_ms=elapsed_ms,
                    cost_usd=cost_usd,
                    retry_wait_ms=retry_wait_ms,
                    reasoning=reasoning,
                    attempts=attempt,
                )
            except RETRYABLE_ERRORS as exc:
                last_exc = exc
                if attempt < self.max_retries and self.retry_base_delay > 0:
                    backoff = self.retry_base_delay * (2 ** (attempt - 1))
                    jitter = random.uniform(0.0, 0.25 * backoff)
                    wait_s = backoff + jitter
                    time.sleep(wait_s)
                    total_sleep_s += wait_s
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                break

        total_wall_ms = (time.perf_counter() - start_time) * 1000.0
        retry_wait_ms = round(total_sleep_s * 1000.0, 2)
        elapsed_ms = round(max(0.0, total_wall_ms - retry_wait_ms), 2)
        return ModelResponse(
            ok=False,
            text="",
            model_id=cfg.model_id,
            tier=cfg.tier,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            latency_ms=elapsed_ms,
            cost_usd=0.0,
            retry_wait_ms=retry_wait_ms,
            error=str(last_exc) if last_exc else "Unknown Groq API error",
            error_type=type(last_exc).__name__ if last_exc else "UnknownError",
            attempts=attempt if "attempt" in locals() else 1,
        )
