"""Tool registry: typed inputs, safe execution, structured errors and timeout handling."""

from __future__ import annotations

import time

from pydantic import BaseModel

from app.tools import TOOL_REGISTRY, ToolRegistry, ToolSpec, register_tool


def test_builtin_calculator_and_word_count():
    result = TOOL_REGISTRY.execute("calculator", {"expression": "50 * 0.40 + 2**3"})
    assert result.ok is True
    assert result.output["result"] == 28.0

    counted = TOOL_REGISTRY.execute("word_count", {"text": "One two three."})
    assert counted.ok is True
    assert counted.output["words"] == 3
    assert counted.output["characters"] == len("One two three.")


def test_tool_validation_unknown_tool_and_failure_are_structured():
    unknown = TOOL_REGISTRY.execute("nope", {})
    assert unknown.ok is False
    assert "Unknown tool" in unknown.error

    bad_args = TOOL_REGISTRY.execute("calculator", {"wrong": "1 + 1"})
    assert bad_args.ok is False
    assert "Invalid arguments" in bad_args.error

    not_a_dict = TOOL_REGISTRY.execute("calculator", ["1 + 1"])
    assert not_a_dict.ok is False
    assert "JSON object" in not_a_dict.error

    unsafe = TOOL_REGISTRY.execute("calculator", {"expression": "__import__('os').system('echo x')"})
    assert unsafe.ok is False
    assert "failed" in unsafe.error

    division = TOOL_REGISTRY.execute("calculator", {"expression": "1 / 0"})
    assert division.ok is False
    assert "ZeroDivisionError" in division.error


def test_tool_timeout_returns_error():
    registry = ToolRegistry()

    class SlowArgs(BaseModel):
        seconds: float = 0.2

    @register_tool("slow", "Sleep for a test.", SlowArgs, registry=registry)
    def slow(args: SlowArgs) -> str:
        time.sleep(args.seconds)
        return "done"

    result = registry.execute("slow", {"seconds": 0.2}, timeout_seconds=0.01)
    assert result.ok is False
    assert "timed out" in result.error


def test_tool_schema_is_generated_from_pydantic():
    schema = TOOL_REGISTRY.get("calculator").schema()
    assert schema["name"] == "calculator"
    assert "expression" in schema["parameters"]["properties"]
    assert schema["parameters"]["required"] == ["expression"]
