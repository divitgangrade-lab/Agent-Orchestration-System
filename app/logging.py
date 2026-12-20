"""JSON logging with a small, fixed set of trace fields."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

TRACE_FIELDS = (
    "run_id",
    "agent",
    "subtask_id",
    "handoff_id",
    "provider",
    "model",
    "attempt",
    "duration_ms",
    "channel",
    "status",
    "count",
    "error",
)

_trace_run_id: ContextVar[str | None] = ContextVar("trace_run_id", default=None)


def set_trace_run_id(run_id: str | None) -> None:
    """Attach the current run to logs that do not pass run_id explicitly (for example LLM calls)."""
    _trace_run_id.set(run_id)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for key in TRACE_FIELDS:
            value = getattr(record, key, None)
            if value is None and key == "run_id":
                value = _trace_run_id.get()
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    if not any(isinstance(handler.formatter, JsonFormatter) for handler in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        root.handlers = [handler]
    root.setLevel(level.upper())


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    exc_info: bool = False,
    **fields: Any,
) -> None:
    logger.log(level, event, extra=fields, exc_info=exc_info)
