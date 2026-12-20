"""Tool registry with typed arguments, timeouts and structured errors."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ValidationError


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[[Any], Any]

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.args_model.model_json_schema(),
        }


@dataclass
class ToolResult:
    tool: str
    ok: bool
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0

    def as_content(self) -> str:
        payload = {"ok": self.ok}
        if self.ok:
            payload["output"] = self.output
        else:
            payload["error"] = self.error
        return json.dumps(payload, default=str)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool '{spec.name}' is already registered")
        self._tools[spec.name] = spec

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name]

    def schemas(self, names: tuple[str, ...] | list[str]) -> list[dict[str, Any]]:
        return [self.get(name).schema() for name in names]

    def execute(
        self, name: str, arguments: Any, *, timeout_seconds: float = 10.0
    ) -> ToolResult:
        started = time.monotonic()

        def elapsed() -> float:
            return round((time.monotonic() - started) * 1000, 2)

        try:
            spec = self.get(name)
        except KeyError:
            return ToolResult(
                tool=name,
                ok=False,
                error=f"Unknown tool: {name}",
                duration_ms=elapsed(),
            )

        if not isinstance(arguments, dict):
            return ToolResult(
                tool=name,
                ok=False,
                error="Tool arguments must be a JSON object",
                duration_ms=elapsed(),
            )

        try:
            typed_args = spec.args_model.model_validate(arguments)
        except ValidationError as exc:
            details = exc.errors(include_url=False)
            return ToolResult(
                tool=name,
                ok=False,
                error=f"Invalid arguments: {json.dumps(details, default=str)[:800]}",
                duration_ms=elapsed(),
            )

        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"tool-{name}")
        future = executor.submit(spec.func, typed_args)
        try:
            output = future.result(timeout=timeout_seconds)
        except FutureTimeoutError:
            # shortcut: Python cannot kill a running thread; in-process tools should stay
            # quick. Move a slow tool into a subprocess if it needs a hard stop.
            return ToolResult(
                tool=name,
                ok=False,
                error=f"Tool '{name}' timed out after {timeout_seconds}s",
                duration_ms=elapsed(),
            )
        except Exception as exc:  # tool code is untrusted input to this boundary
            return ToolResult(
                tool=name,
                ok=False,
                error=f"Tool '{name}' failed: {type(exc).__name__}: {exc}",
                duration_ms=elapsed(),
            )
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        return ToolResult(tool=name, ok=True, output=output, duration_ms=elapsed())


TOOL_REGISTRY = ToolRegistry()


def register_tool(
    name: str,
    description: str,
    args_model: type[BaseModel],
    registry: ToolRegistry | None = None,
) -> Callable[[Callable[[Any], Any]], Callable[[Any], Any]]:
    def decorator(func: Callable[[Any], Any]) -> Callable[[Any], Any]:
        (registry or TOOL_REGISTRY).register(
            ToolSpec(name=name, description=description, args_model=args_model, func=func)
        )
        return func

    return decorator
