"""LLM providers and router construction."""

from __future__ import annotations

from app.config import Settings
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import (
    LLMClient,
    LLMResponse,
    LLMUnavailableError,
    MalformedModelOutputError,
    Provider,
    ProviderError,
    ToolCall,
)
from app.llm.openai_provider import OpenAIProvider
from app.llm.router import FallbackLLMRouter, UnavailableProvider
from app.logging import get_logger

__all__ = [
    "AnthropicProvider",
    "FallbackLLMRouter",
    "LLMClient",
    "LLMResponse",
    "LLMUnavailableError",
    "MalformedModelOutputError",
    "OpenAIProvider",
    "Provider",
    "ProviderError",
    "ToolCall",
    "UnavailableProvider",
    "build_llm",
]


def build_llm(settings: Settings) -> FallbackLLMRouter:
    providers: dict[str, Provider] = {}
    if settings.openai_api_key:
        providers["openai"] = OpenAIProvider(
            api_key=settings.openai_api_key,
            timeout_seconds=settings.llm_timeout_seconds,
            base_url=settings.openai_base_url or None,
        )
    else:
        providers["openai"] = UnavailableProvider("openai", "OPENAI_API_KEY is not set")

    if settings.anthropic_api_key:
        providers["anthropic"] = AnthropicProvider(
            api_key=settings.anthropic_api_key, timeout_seconds=settings.llm_timeout_seconds
        )
    else:
        providers["anthropic"] = UnavailableProvider("anthropic", "ANTHROPIC_API_KEY is not set")

    return FallbackLLMRouter(
        table=settings.agent_models(),
        providers=providers,
        max_retries=settings.llm_max_retries,
        retry_backoff_seconds=settings.llm_retry_backoff_seconds,
        logger=get_logger("app.llm"),
    )
