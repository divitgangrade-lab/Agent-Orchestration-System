"""Redis list queue that carries chat handoff notifications between worker and chat API."""

from __future__ import annotations

import json
from typing import Any

import redis


def handoff_key(conversation_id: str) -> str:
    return f"agent:handoffs:{conversation_id}"


class HandoffQueue:
    def __init__(self, redis_url: str) -> None:
        self._redis = redis.Redis.from_url(redis_url, decode_responses=True)

    def publish(self, conversation_id: str, handoff: dict[str, Any]) -> None:
        key = handoff_key(conversation_id)
        pipe = self._redis.pipeline()
        pipe.lpush(key, json.dumps(handoff, default=str))
        # A chat notification is transient; the durable copy lives in PostgreSQL.
        pipe.expire(key, 86_400)
        pipe.execute()

    def pop(self, conversation_id: str, timeout: int) -> dict[str, Any] | None:
        item = self._redis.brpop(handoff_key(conversation_id), timeout=max(1, int(timeout)))
        if item is None:
            return None
        return json.loads(item[1])

    def ping(self) -> bool:
        return bool(self._redis.ping())
