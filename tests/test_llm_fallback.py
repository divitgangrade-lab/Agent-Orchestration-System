"""LLM router: provider retries, fallback to the other vendor, and exhausted errors."""

from __future__ import annotations

import logging

import pytest

from app.config import AgentModelConfig, AgentModelTable
from app.llm import FallbackLLMRouter, LLMUnavailableError
from tests.fakes import StubProvider


def _router(primary: StubProvider, fallback: StubProvider, *, max_retries: int = 1):
    table = AgentModelTable(
        defaults=AgentModelConfig(
            provider="openai",
            model="primary-model",
            fallback_provider="anthropic",
            fallback_model="fallback-model",
        )
    )
    return FallbackLLMRouter(
        table=table,
        providers={"openai": primary, "anthropic": fallback},
        max_retries=max_retries,
        retry_backoff_seconds=0.0,
        logger=logging.getLogger("test.llm"),
    )


def test_primary_retries_then_falls_back_to_other_provider():
    primary = StubProvider("openai", fail_times=5)
    fallback = StubProvider("anthropic", fail_times=0, content="fallback answer")
    router = _router(primary, fallback, max_retries=1)

    response = router.complete(agent="researcher", messages=[{"role": "user", "content": "hi"}])

    assert response.content == "fallback answer"
    assert response.provider == "anthropic"
    assert response.model == "fallback-model"
    assert len(primary.calls) == 2  # one retry after the first failure
    assert fallback.calls[0]["model"] == "fallback-model"


def test_primary_recovers_on_retry_without_fallback():
    primary = StubProvider("openai", fail_times=1, content="primary answer")
    fallback = StubProvider("anthropic", fail_times=0, content="fallback answer")
    router = _router(primary, fallback, max_retries=1)

    response = router.complete(agent="writer", messages=[{"role": "user", "content": "hi"}])

    assert response.content == "primary answer"
    assert response.provider == "openai"
    assert len(primary.calls) == 2
    assert fallback.calls == []


def test_all_providers_failing_raises_transient_error():
    primary = StubProvider("openai", fail_times=5)
    fallback = StubProvider("anthropic", fail_times=5)
    router = _router(primary, fallback, max_retries=1)

    with pytest.raises(LLMUnavailableError):
        router.complete(agent="coder", messages=[{"role": "user", "content": "hi"}])
    assert len(primary.calls) == 2
    assert len(fallback.calls) == 2
