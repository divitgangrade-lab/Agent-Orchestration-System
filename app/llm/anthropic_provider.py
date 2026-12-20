"""Anthropic adapter for the thin provider abstraction."""

from __future__ import annotations

from typing import Any

from anthropic import Anthropic

from app.llm.base import LLMResponse, Provider, ProviderError, ToolCall


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self, *, api_key: str, timeout_seconds: float) -> None:
        self._api_key = api_key
        self._client = Anthropic(api_key=api_key, timeout=timeout_seconds, max_retries=0)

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
            raise ProviderError("ANTHROPIC_API_KEY is not set")

        system_text, anthropic_messages = _anthropic_messages(messages)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": anthropic_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system_text:
            kwargs["system"] = system_text
        if tools:
            kwargs["tools"] = [
                {
                    "name": tool["name"],
                    "description": tool["description"],
                    "input_schema": tool["parameters"],
                }
                for tool in tools
            ]

        try:
            response = self._client.messages.create(**kwargs)
        except Exception as exc:
            raise ProviderError(f"Anthropic request failed: {type(exc).__name__}: {exc}") from exc

        texts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content or []:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                texts.append(getattr(block, "text", "") or "")
            elif block_type == "tool_use":
                arguments = getattr(block, "input", {})
                tool_calls.append(
                    ToolCall(
                        id=getattr(block, "id", ""),
                        name=getattr(block, "name", ""),
                        arguments=arguments if isinstance(arguments, dict) else {},
                    )
                )
        return LLMResponse(
            content="".join(texts),
            tool_calls=tool_calls,
            provider=self.name,
            model=model,
        )


def _anthropic_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    converted: list[dict[str, Any]] = []

    for message in messages:
        role = message["role"]
        if role == "system":
            system_parts.append(str(message.get("content", "")))
        elif role == "user":
            converted.append({"role": "user", "content": str(message.get("content", ""))})
        elif role == "assistant":
            blocks: list[dict[str, Any]] = []
            if message.get("content"):
                blocks.append({"type": "text", "text": str(message["content"])})
            for call in message.get("tool_calls") or []:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["name"],
                        "input": call.get("arguments") or {},
                    }
                )
            converted.append({"role": "assistant", "content": blocks or [{"type": "text", "text": " "}]})
        elif role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message["tool_call_id"],
                "content": str(message.get("content", "")),
            }
            previous = converted[-1] if converted else None
            if (
                previous
                and previous["role"] == "user"
                and isinstance(previous["content"], list)
                and all(part.get("type") == "tool_result" for part in previous["content"])
            ):
                previous["content"].append(block)
            else:
                converted.append({"role": "user", "content": [block]})

    return "\n\n".join(part for part in system_parts if part), converted
