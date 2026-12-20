"""Built-in tools. Each one validates a typed Pydantic input and is safe to run in-process."""

from __future__ import annotations

import ast
import math
import operator
import re
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field

from app.tools.registry import TOOL_REGISTRY, register_tool


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CalculatorArgs(ToolArgs):
    expression: str = Field(
        min_length=1,
        max_length=200,
        description="Arithmetic expression with numbers, + - * / // % ** and parentheses.",
    )


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_number(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_number(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_number(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_number(node.left)
        right = _eval_number(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 20 or abs(left) > 1_000_000):
            raise ValueError("Exponent or base is too large")
        return _BIN_OPS[type(node.op)](left, right)
    raise ValueError("Unsupported expression element")


@register_tool(
    "calculator",
    "Evaluate a small arithmetic expression. Supports + - * / // % ** and parentheses.",
    CalculatorArgs,
)
def calculator(args: CalculatorArgs) -> dict[str, Any]:
    expression = args.expression.strip().replace("^", "**")
    tree = ast.parse(expression, mode="eval")
    value = _eval_number(tree)
    if isinstance(value, complex) or not math.isfinite(float(value)):
        raise ValueError("Result is not a finite real number")
    result: int | float = int(value) if isinstance(value, int) else float(value)
    return {"expression": args.expression, "result": result}


class WordCountArgs(ToolArgs):
    text: str = Field(min_length=1, max_length=50_000)


@register_tool(
    "word_count",
    "Count words and characters in text and estimate reading time.",
    WordCountArgs,
)
def word_count(args: WordCountArgs) -> dict[str, Any]:
    words = re.findall(r"\b[\w'-]+\b", args.text, flags=re.UNICODE)
    return {
        "words": len(words),
        "characters": len(args.text),
        "reading_time_minutes": round(len(words) / 200, 2),
    }


class CurrentTimeArgs(ToolArgs):
    timezone_name: str = Field(
        default="UTC",
        alias="timezone",
        min_length=1,
        max_length=64,
        description="IANA timezone name, for example UTC or Europe/Berlin.",
    )


@register_tool(
    "current_time",
    "Return the current date and time in an IANA timezone.",
    CurrentTimeArgs,
)
def current_time(args: CurrentTimeArgs) -> dict[str, str]:
    try:
        zone = ZoneInfo(args.timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone: {args.timezone_name}") from exc
    now = datetime.now(timezone.utc).astimezone(zone)
    return {"timezone": args.timezone_name, "iso": now.isoformat(timespec="seconds")}
