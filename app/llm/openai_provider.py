"""OpenAI adapter for the thin provider abstraction."""

from __future__ import annotations

import json
from typing import Any

from openai import OpenAI

from app.llm.base import LLMResponse, Provider, ProviderError, ToolCall


class OpenAIProvider(Provider):
    name = "openai"

    def __init__(
        self, *, api_key: str, timeout_seconds: float, base_url: str | None = None
    ) -> None:
        self._api_key = api_key
        # Retries belong to FallbackLLMRouter so both providers behave the same way.
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": timeout_seconds,
            "max_retries": 0,
        }
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = OpenAI(**client_kwargs)

    def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        if not self._api_key:
            raise ProviderError("OPENAI_API_KEY is not set")

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": _openai_messages(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool["description"],
                        "parameters": tool["parameters"],
                    },
                }
                for tool in tools
            ]

        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise ProviderError(f"OpenAI request failed: {type(exc).__name__}: {exc}") from exc

        if not response.choices:
            raise ProviderError("OpenAI returned no choices")
        message = response.choices[0].message
        tool_calls: list[ToolCall] = []
        for call in message.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=_parse_arguments(call.function.arguments),
                )
            )
        return LLMResponse(
            content=message.content or "",
            tool_calls=tool_calls,
            provider=self.name,
            model=model,
        )


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
    except (TypeError, json.JSONDecodeError):
        return {"__raw__": raw}
    return value if isinstance(value, dict) else {"__raw__": raw}


def _openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        if role == "assistant":
            item: dict[str, Any] = {
                "role": "assistant",
                "content": message.get("content") or None,
            }
            if message.get("tool_calls"):
                item["tool_calls"] = [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call.get("arguments") or {}),
                        },
                    }
                    for call in message["tool_calls"]
                ]
            converted.append(item)
        elif role == "tool":
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": message["tool_call_id"],
                    "content": str(message.get("content", "")),
                }
            )
        else:
            converted.append({"role": role, "content": str(message.get("content", ""))})
    return converted
