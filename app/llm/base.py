"""Provider-neutral message and response types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.errors import TransientRunError


class ProviderError(Exception):
    """A single provider call failed."""


class LLMUnavailableError(TransientRunError):
    """Every configured provider failed for an agent call."""


class MalformedModelOutputError(TransientRunError):
    """A supervisor response was not valid JSON even after one repair attempt."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    provider: str = ""
    model: str = ""


class Provider(ABC):
    """One vendor SDK behind a single generate method."""

    name: str = ""

    @abstractmethod
    def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        raise NotImplementedError


class LLMClient(ABC):
    """Agent-addressed client used by the orchestration code."""

    @abstractmethod
    def complete(
        self,
        *,
        agent: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> LLMResponse:
        raise NotImplementedError

    @abstractmethod
    def config_for(self, agent: str):
        """Return the resolved provider/model settings for logging or tests."""
        raise NotImplementedError
