"""In-memory test doubles. They mirror the repository, queue, memory and LLM interfaces."""

from __future__ import annotations

import copy
import json
import re
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable

from app.llm.base import LLMClient, LLMResponse, ToolCall
from app.memory.store import MemoryItem


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class InMemoryRepository:
    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}
        self.handoffs: dict[str, dict[str, Any]] = {}
        self.outputs: list[dict[str, Any]] = []
        self.audit: list[dict[str, Any]] = []
        self._output_id = 0
        self._audit_id = 0

    def create_run(
        self,
        *,
        run_id: str,
        task_id: str,
        prompt: str,
        user_id: str,
        channel: str,
        conversation_id: str | None,
        memory_scope: str,
        memory_key: str | None,
    ) -> dict[str, Any]:
        now = _now()
        self.runs[run_id] = {
            "id": run_id,
            "status": "queued",
            "task": prompt,
            "user_id": user_id,
            "channel": channel,
            "conversation_id": conversation_id,
            "memory_scope": memory_scope,
            "memory_key": memory_key,
            "final_answer": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
            "completed_at": None,
        }
        return copy.deepcopy(self.runs[run_id])

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        run = self.runs.get(run_id)
        return copy.deepcopy(run) if run else None

    def update_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        final_answer: Any = "__unset__",
        error: Any = "__unset__",
        completed: bool = False,
    ) -> None:
        run = self.runs[run_id]
        if status is not None:
            run["status"] = status
        if final_answer != "__unset__":
            run["final_answer"] = final_answer
        if error != "__unset__":
            run["error"] = error
        if completed:
            run["completed_at"] = _now()
        run["updated_at"] = _now()

    def create_handoff(self, **fields: Any) -> tuple[dict[str, Any], bool]:
        handoff_id = fields["handoff_id"]
        if handoff_id in self.handoffs:
            return copy.deepcopy(self.handoffs[handoff_id]), False
        handoff = {
            "id": handoff_id,
            "run_id": fields["run_id"],
            "subtask_id": fields["subtask_id"],
            "specialist": fields["specialist"],
            "question": fields["question"],
            "reason": fields["reason"],
            "confidence": fields.get("confidence"),
            "context": copy.deepcopy(fields.get("context") or {}),
            "status": "pending",
            "response": None,
            "created_at": _now(),
            "answered_at": None,
        }
        self.handoffs[handoff_id] = handoff
        return copy.deepcopy(handoff), True

    def get_handoff(self, handoff_id: str) -> dict[str, Any] | None:
        handoff = self.handoffs.get(handoff_id)
        return copy.deepcopy(handoff) if handoff else None

    def list_handoffs(
        self, *, status: str | None = None, run_id: str | None = None
    ) -> list[dict[str, Any]]:
        values = list(self.handoffs.values())
        if status is not None:
            values = [item for item in values if item["status"] == status]
        if run_id is not None:
            values = [item for item in values if item["run_id"] == run_id]
        values.sort(key=lambda item: (item["created_at"], item["id"]))
        return copy.deepcopy(values)

    def answer_handoff(self, handoff_id: str, response: str) -> dict[str, Any] | None:
        handoff = self.handoffs.get(handoff_id)
        if handoff is None or handoff["status"] != "pending":
            return None
        handoff.update(status="answered", response=response, answered_at=_now())
        return copy.deepcopy(handoff)

    def reopen_handoff(self, handoff_id: str) -> None:
        handoff = self.handoffs.get(handoff_id)
        if handoff and handoff["status"] == "answered":
            handoff.update(status="pending", response=None, answered_at=None)

    def save_agent_output(
        self,
        *,
        run_id: str,
        subtask_id: str,
        specialist: str,
        attempt: int,
        output: str,
        confidence: float | None,
        tool_calls: list[dict[str, Any]],
    ) -> None:
        for existing in self.outputs:
            if (
                existing["run_id"] == run_id
                and existing["subtask_id"] == subtask_id
                and existing["attempt"] == attempt
            ):
                existing.update(
                    specialist=specialist,
                    output=output,
                    confidence=confidence,
                    tool_calls=copy.deepcopy(tool_calls),
                )
                return
        self._output_id += 1
        self.outputs.append(
            {
                "id": self._output_id,
                "run_id": run_id,
                "subtask_id": subtask_id,
                "specialist": specialist,
                "attempt": attempt,
                "output": output,
                "confidence": confidence,
                "tool_calls": copy.deepcopy(tool_calls),
                "created_at": _now(),
            }
        )

    def list_agent_outputs(self, run_id: str) -> list[dict[str, Any]]:
        return copy.deepcopy([item for item in self.outputs if item["run_id"] == run_id])

    def add_audit(
        self, run_id: str, event: str, *, actor: str = "system", data: dict[str, Any] | None = None
    ) -> None:
        self._audit_id += 1
        self.audit.append(
            {
                "id": self._audit_id,
                "run_id": run_id,
                "event": event,
                "actor": actor,
                "data": copy.deepcopy(data or {}),
                "created_at": _now(),
            }
        )

    def list_audit(self, run_id: str) -> list[dict[str, Any]]:
        return copy.deepcopy([item for item in self.audit if item["run_id"] == run_id])


class InMemoryQueue:
    def __init__(self) -> None:
        self.items: dict[str, deque[dict[str, Any]]] = {}
        self.published: list[tuple[str, dict[str, Any]]] = []
        self.fail_publish = False

    def publish(self, conversation_id: str, handoff: dict[str, Any]) -> None:
        if self.fail_publish:
            raise ConnectionError("queue unavailable")
        self.published.append((conversation_id, copy.deepcopy(handoff)))
        self.items.setdefault(conversation_id, deque()).append(copy.deepcopy(handoff))

    def pop(self, conversation_id: str, timeout: int) -> dict[str, Any] | None:
        queue = self.items.get(conversation_id)
        if not queue:
            return None
        return queue.popleft()

    def ping(self) -> bool:
        return True


class FakeDB:
    def ping(self) -> bool:
        return True


class FakeMemory:
    def __init__(self, items: list[dict[str, Any]] | None = None) -> None:
        self.items: list[dict[str, Any]] = list(items or [])
        self.writes: list[dict[str, Any]] = []
        self.retrieve_calls: list[dict[str, Any]] = []
        self.fail_retrieve = False
        self.fail_write = False

    def preload(
        self,
        text: str,
        *,
        user_id: str = "alice",
        scope: str = "user",
        scope_id: str | None = None,
        run_id: str = "seed-run",
        kind: str = "final_answer",
    ) -> None:
        self.items.append(
            {
                "id": f"mem-{uuid.uuid4().hex[:8]}",
                "text": text,
                "metadata": {
                    "user_id": user_id,
                    "scope": scope,
                    "scope_id": scope_id or user_id,
                    "run_id": run_id,
                    "kind": kind,
                },
            }
        )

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
        if self.fail_write:
            raise RuntimeError("memory write failed")
        record = {
            "text": text,
            "user_id": user_id,
            "scope": scope,
            "scope_id": scope_id,
            "run_id": run_id,
            "kind": kind,
        }
        self.writes.append(record)
        self.items.append(
            {
                "id": f"mem-{uuid.uuid4().hex[:8]}",
                "text": text,
                "metadata": {
                    "user_id": user_id,
                    "scope": scope,
                    "scope_id": scope_id,
                    "run_id": run_id,
                    "kind": kind,
                },
            }
        )
        return f"mem-{len(self.items)}"

    def retrieve(
        self,
        *,
        query: str,
        user_id: str,
        scope: str,
        scope_id: str,
        k: int = 4,
    ) -> list[MemoryItem]:
        if self.fail_retrieve:
            raise RuntimeError("memory read failed")
        self.retrieve_calls.append(
            {"query": query, "user_id": user_id, "scope": scope, "scope_id": scope_id, "k": k}
        )
        tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        candidates = []
        for index, item in enumerate(self.items):
            meta = item["metadata"]
            if (
                meta["user_id"] == user_id
                and meta["scope"] == scope
                and meta["scope_id"] == scope_id
            ):
                doc_tokens = set(re.findall(r"[a-z0-9]+", item["text"].lower()))
                overlap = len(tokens & doc_tokens) / max(1, len(tokens))
                candidates.append((-overlap, index, item))
        candidates.sort(key=lambda row: (row[0], row[1]))
        return [
            MemoryItem(
                id=item["id"],
                text=item["text"],
                metadata=dict(item["metadata"]),
                distance=round(1 - (-score), 4),
            )
            for score, _, item in candidates[:k]
        ]


class StubProvider:
    """Provider stub that fails a fixed number of calls before returning a response."""

    def __init__(self, name: str, *, fail_times: int = 0, content: str = "ok") -> None:
        self.name = name
        self.fail_times = fail_times
        self.content = content
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> LLMResponse:
        self.calls.append(kwargs)
        if len(self.calls) <= self.fail_times:
            from app.llm.base import ProviderError

            raise ProviderError(f"{self.name} boom")
        return LLMResponse(content=self.content, provider=self.name, model=kwargs["model"])


def json_response(obj: dict[str, Any]) -> LLMResponse:
    return LLMResponse(content=json.dumps(obj))


def tool_response(name: str, arguments: dict[str, Any], call_id: str = "call-1") -> LLMResponse:
    return LLMResponse(content="", tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)])


class ScriptedLLM(LLMClient):
    def __init__(
        self,
        table: Any,
        handlers: dict[str, Callable[[list[dict[str, Any]], Any], Any] | list[Any]],
    ) -> None:
        self.table = table
        self.handlers = handlers
        self.calls: list[dict[str, Any]] = []

    def config_for(self, agent: str):
        return self.table.for_agent(agent)

    def complete(
        self,
        *,
        agent: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls.append(
            {
                "agent": agent,
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        handler = self.handlers[agent]
        if isinstance(handler, list):
            if not handler:
                raise AssertionError(f"Unexpected extra LLM call for {agent}")
            result = handler.pop(0)
        else:
            result = handler(messages, tools)
        if isinstance(result, LLMResponse):
            return result
        if isinstance(result, str):
            return LLMResponse(content=result)
        raise TypeError(f"Unsupported scripted response: {result!r}")

    def calls_for(self, agent: str) -> list[dict[str, Any]]:
        return [call for call in self.calls if call["agent"] == agent]
