"""Unit tests for Phase 1: config, cost calculation, and GroqLLMClient."""

from __future__ import annotations

from types import SimpleNamespace

import groq
import httpx
import pytest

from config import MODELS, resolve_model
from src.llm_client import GroqLLMClient, compute_cost_usd


def _make_fake_completion(
    content: str = "Hello student!",
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
    reasoning: str | None = None,
):
    message = SimpleNamespace(content=content, reasoning=reasoning)
    choice = SimpleNamespace(message=message)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(choices=[choice], usage=usage)


def _make_rate_limit_error() -> groq.RateLimitError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, request=request)
    return groq.RateLimitError("Rate limit exceeded", response=response, body=None)


class _FakeCompletions:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeModels:
    def __init__(self, model_ids: list[str]) -> None:
        self._model_ids = model_ids

    def list(self):
        return SimpleNamespace(data=[SimpleNamespace(id=mid) for mid in self._model_ids])


class _FakeGroqSDK:
    def __init__(self, outcomes: list[object] | None = None, model_ids: list[str] | None = None) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(outcomes or []))
        self.models = _FakeModels(model_ids or [])


def test_resolve_model_by_tier_and_id():
    assert resolve_model("small").model_id == "openai/gpt-oss-20b"
    assert resolve_model("large").model_id == "openai/gpt-oss-120b"
    assert resolve_model("openai/gpt-oss-20b").tier == "small"
    assert resolve_model("openai/gpt-oss-120b").tier == "large"

    with pytest.raises(ValueError):
        resolve_model("unknown/model")


def test_compute_cost_usd():
    small_cfg = MODELS["small"]
    # 1,000,000 input + 1,000,000 output should equal input_cost_per_1m + output_cost_per_1m
    cost = compute_cost_usd(small_cfg, prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert cost == pytest.approx(small_cfg.input_cost_per_1m + small_cfg.output_cost_per_1m)


def test_chat_success_tracks_tokens_cost_and_latency():
    fake_sdk = _FakeGroqSDK(
        outcomes=[_make_fake_completion("Library closes at 10 PM.", prompt_tokens=200, completion_tokens=40)]
    )
    client = GroqLLMClient(client=fake_sdk, retry_base_delay=0.0)

    resp = client.chat("small", [{"role": "user", "content": "When does library close?"}])

    assert resp.ok is True
    assert resp.text == "Library closes at 10 PM."
    assert resp.model_id == "openai/gpt-oss-20b"
    assert resp.tier == "small"
    assert resp.prompt_tokens == 200
    assert resp.completion_tokens == 40
    assert resp.total_tokens == 240
    assert resp.latency_ms >= 0.0
    assert resp.cost_usd > 0.0
    assert resp.attempts == 1


def test_chat_missing_api_key_returns_structured_error():
    client = GroqLLMClient(api_key="")
    resp = client.chat("small", [{"role": "user", "content": "Hi"}])

    assert resp.ok is False
    assert resp.error_type == "ValueError"
    assert "GROQ_API_KEY" in (resp.error or "")
    assert resp.cost_usd == 0.0


def test_chat_retries_on_rate_limit_then_succeeds():
    fake_sdk = _FakeGroqSDK(
        outcomes=[
            _make_rate_limit_error(),
            _make_fake_completion("Recovered after retry.", prompt_tokens=50, completion_tokens=10),
        ]
    )
    client = GroqLLMClient(client=fake_sdk, max_retries=3, retry_base_delay=0.05)

    resp = client.chat("large", [{"role": "user", "content": "Test retry"}])

    assert resp.ok is True
    assert resp.text == "Recovered after retry."
    assert resp.attempts == 2
    assert resp.model_id == "openai/gpt-oss-120b"
    assert resp.retry_wait_ms >= 40.0
    assert resp.latency_ms < resp.retry_wait_ms


def test_chat_stops_immediately_on_non_retryable_error():
    fake_sdk = _FakeGroqSDK(outcomes=[RuntimeError("Unexpected bad payload")])
    client = GroqLLMClient(client=fake_sdk, max_retries=3, retry_base_delay=0.0)

    resp = client.chat("small", [{"role": "user", "content": "Hi"}])

    assert resp.ok is False
    assert resp.attempts == 1
    assert resp.error_type == "RuntimeError"


def test_check_configured_models():
    fake_sdk = _FakeGroqSDK(model_ids=["openai/gpt-oss-20b", "llama-3.3-70b-versatile"])
    client = GroqLLMClient(client=fake_sdk)

    report = client.check_configured_models()

    assert report["small"]["available"] is True
    assert report["large"]["available"] is False
