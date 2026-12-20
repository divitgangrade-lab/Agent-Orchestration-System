"""Memory service construction."""

from __future__ import annotations

import logging
from typing import Any

import chromadb

from app.config import Settings
from app.logging import get_logger, log_event
from app.memory.store import MemoryItem, MemoryStore, NullMemory


def build_memory(settings: Settings) -> MemoryStore | NullMemory:
    logger = get_logger("app.memory")
    try:
        client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port, ssl=False)
        client.heartbeat()
        return MemoryStore(client, settings.chroma_collection, logger=logger)
    except Exception as exc:
        # Memory is useful but not required to answer. Keep the API and workers usable.
        log_event(
            logger,
            "memory_unavailable",
            level=logging.WARNING,
            error=f"{type(exc).__name__}: {exc}",
        )
        return NullMemory(reason=f"{type(exc).__name__}: {exc}")


def scope_id_for(user_id: str, scope: str, memory_key: str | None) -> str:
    return user_id if scope == "user" else str(memory_key or "")


__all__ = ["MemoryItem", "MemoryStore", "NullMemory", "build_memory", "scope_id_for"]
