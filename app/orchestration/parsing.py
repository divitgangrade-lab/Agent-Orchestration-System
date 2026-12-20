"""Helpers for JSON-only supervisor replies and specialist replies."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class SpecialistAnswer:
    output: str
    confidence: float
    handoff_question: str | None
    unresolved_tool_failure: bool


def extract_json_object(text: str | None) -> dict[str, Any] | None:
    """Accept a bare JSON object, a fenced block, or an object surrounded by prose."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None

    candidates = [stripped]
    for match in _FENCE_RE.finditer(stripped):
        candidates.append(match.group(1).strip())
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])

    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    return None


def _as_confidence(raw: Any) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _as_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in {"true", "yes", "1"}
    return bool(raw)


def parse_specialist_answer(text: str | None) -> SpecialistAnswer | None:
    obj = extract_json_object(text)
    if obj is None:
        return None
    output = obj.get("output")
    if not isinstance(output, str) or not output.strip():
        return None
    question = obj.get("handoff_question")
    clean_question = question.strip() if isinstance(question, str) and question.strip() else None
    return SpecialistAnswer(
        output=output.strip(),
        confidence=_as_confidence(obj.get("confidence", 0.0)),
        handoff_question=clean_question[:2000] if clean_question else None,
        unresolved_tool_failure=_as_bool(obj.get("unresolved_tool_failure", False)),
    )
