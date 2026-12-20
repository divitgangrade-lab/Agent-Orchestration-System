"""Per-agent provider selection, retries and provider fallback."""

from __future__ import annotations

import logging
import time
from typing import Any

from app.config import AgentModelConfig, AgentModelTable
from app.llm.base import LLMClient, LLMResponse, LLMUnavailableError, Provider, ProviderError
from app.logging import log_event


class UnavailableProvider(Provider):
    def __init__(self, name: str, reason: str) -> None:
        self.name = name
        self._reason = reason

    def generate(self, **kwargs: Any) -> LLMResponse:
        raise ProviderError(self._reason)


class FallbackLLMRouter(LLMClient):
    def __init__(
        self,
        *,
        table: AgentModelTable,
        providers: dict[str, Provider],
        max_retries: int,
        retry_backoff_seconds: float,
        logger: logging.Logger,
    ) -> None:
        self._table = table
        self._providers = providers
        self._max_retries = max_retries
        self._retry_backoff_seconds = retry_backoff_seconds
        self._logger = logger

    def config_for(self, agent: str) -> AgentModelConfig:
        return self._table.for_agent(agent)

    def complete(
        self,
        *,
        agent: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> LLMResponse:
        config = self._table.for_agent(agent)
        attempts = [
            (config.provider, config.model),
            (config.fallback_provider, config.fallback_model),
        ]
        last_error: Exception | None = None

        for route_index, (provider_name, model) in enumerate(attempts):
            provider = self._providers.get(provider_name)
            if provider is None:
                provider = UnavailableProvider(provider_name, f"Provider '{provider_name}' is not configured")

            for retry_index in range(self._max_retries + 1):
                attempt_number = retry_index + 1
                started = time.monotonic()
                try:
                    response = provider.generate(
                        model=model,
                        messages=messages,
                        tools=tools,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    log_event(
                        self._logger,
                        "llm_call_completed",
                        agent=agent,
                        provider=provider_name,
                        model=model,
                        attempt=attempt_number,
                        duration_ms=round((time.monotonic() - started) * 1000, 2),
                    )
                    return LLMResponse(
                        content=response.content,
                        tool_calls=response.tool_calls,
                        provider=provider_name,
                        model=model,
                    )
                except Exception as exc:
                    last_error = exc
                    log_event(
                        self._logger,
                        "llm_call_failed",
                        level=logging.WARNING,
                        agent=agent,
                        provider=provider_name,
                        model=model,
                        attempt=attempt_number,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    if retry_index < self._max_retries:
                        delay = self._retry_backoff_seconds * (2**retry_index)
                        if delay > 0:
                            time.sleep(delay)

            if route_index == 0:
                log_event(
                    self._logger,
                    "llm_fallback_started",
                    level=logging.WARNING,
                    agent=agent,
                    provider=config.fallback_provider,
                    model=config.fallback_model,
                    error=str(last_error),
                )

        raise LLMUnavailableError(
            f"No LLM provider succeeded for agent '{agent}'. Last error: {last_error}"
        )
