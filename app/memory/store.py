"""ChromaDB long-term memory with user or task scope."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from app.logging import log_event

VALID_SCOPES = ("user", "task")


@dataclass
class MemoryItem:
    id: str
    text: str
    metadata: dict[str, Any]
    distance: float | None = None


def _check_scope(scope: str, scope_id: str) -> None:
    if scope not in VALID_SCOPES:
        raise ValueError(f"scope must be one of {VALID_SCOPES}")
    if not scope_id or not str(scope_id).strip():
        raise ValueError("scope_id is required")


class MemoryStore:
    """Writes final answers after successful runs and reads them before planning."""

    def __init__(
        self,
        client: Any,
        collection_name: str,
        logger: logging.Logger | None = None,
        embedding_function: Any | None = None,
    ):
        kwargs: dict[str, Any] = {"metadata": {"hnsw:space": "cosine"}}
        if embedding_function is not None:
            kwargs["embedding_function"] = embedding_function
        self._collection = client.get_or_create_collection(name=collection_name, **kwargs)
        self._logger = logger or logging.getLogger("app.memory")

    def remember(
        self,
        *,
        text: str,
        user_id: str,
        scope: str,
        scope_id: str,
        run_id: str,
        kind: str = "final_answer",
    ) -> str:
        _check_scope(scope, scope_id)
        clean = text.strip()
        if not clean:
            raise ValueError("memory text is empty")
        memory_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"agent-memory:{run_id}:{scope}:{scope_id}:{kind}"))
        metadata = {
            "user_id": user_id,
            "scope": scope,
            "scope_id": scope_id,
            "run_id": run_id,
            "kind": kind,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._collection.upsert(ids=[memory_id], documents=[clean], metadatas=[metadata])
        log_event(self._logger, "memory_written", run_id=run_id, count=1)
        return memory_id

    def retrieve(
        self,
        *,
        query: str,
        user_id: str,
        scope: str,
        scope_id: str,
        k: int = 4,
    ) -> list[MemoryItem]:
        _check_scope(scope, scope_id)
        if not query.strip() or self._collection.count() == 0:
            return []
        where = {
            "$and": [
                {"user_id": user_id},
                {"scope": scope},
                {"scope_id": scope_id},
            ]
        }
        result = self._collection.query(
            query_texts=[query],
            n_results=max(1, k),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        ids = (result.get("ids") or [[]])[0]
        items: list[MemoryItem] = []
        for index, document in enumerate(documents):
            items.append(
                MemoryItem(
                    id=ids[index] if index < len(ids) else "",
                    text=document or "",
                    metadata=dict(metadatas[index] or {}) if index < len(metadatas) else {},
                    distance=float(distances[index]) if index < len(distances) else None,
                )
            )
        log_event(self._logger, "memory_retrieved", count=len(items))
        return items


class NullMemory:
    """Used when ChromaDB is unreachable. Runs continue without long-term memory."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        self._logger = logging.getLogger("app.memory")

    def remember(self, **kwargs: Any) -> str:
        log_event(self._logger, "memory_write_skipped", level=logging.WARNING, error=self.reason)
        return ""

    def retrieve(self, **kwargs: Any) -> list[MemoryItem]:
        log_event(self._logger, "memory_read_skipped", level=logging.WARNING, error=self.reason)
        return []
