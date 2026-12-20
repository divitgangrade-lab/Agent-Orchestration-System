"""Small builders shared by tests."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from app.config import Settings
from app.orchestration import RunEngine
from app.tools import TOOL_REGISTRY
from tests.fakes import FakeMemory, InMemoryQueue, InMemoryRepository, ScriptedLLM


@dataclass
class EngineBundle:
    engine: RunEngine
    llm: ScriptedLLM
    repo: InMemoryRepository
    memory: FakeMemory
    queue: InMemoryQueue
    checkpointer: InMemorySaver
    run_id: str


def make_bundle(
    settings: Settings,
    handlers: dict[str, Any],
    *,
    task: str = "Write a short launch note.",
    user_id: str = "alice",
    channel: str = "api",
    conversation_id: str | None = None,
    memory_scope: str = "user",
    memory_key: str | None = None,
    repo: InMemoryRepository | None = None,
    memory: FakeMemory | None = None,
    queue: InMemoryQueue | None = None,
    checkpointer: InMemorySaver | None = None,
) -> EngineBundle:
    repo = repo or InMemoryRepository()
    memory = memory or FakeMemory()
    queue = queue or InMemoryQueue()
    checkpointer = checkpointer or InMemorySaver()
    llm = ScriptedLLM(settings.agent_models(), handlers)
    run_id = str(uuid.uuid4())
    repo.create_run(
        run_id=run_id,
        task_id=str(uuid.uuid4()),
        prompt=task,
        user_id=user_id,
        channel=channel,
        conversation_id=conversation_id,
        memory_scope=memory_scope,
        memory_key=memory_key,
    )
    engine = RunEngine(
        settings=settings,
        repo=repo,
        llm=llm,
        memory=memory,
        tools=TOOL_REGISTRY,
        checkpointer=checkpointer,
        queue=queue,
    )
    return EngineBundle(
        engine=engine,
        llm=llm,
        repo=repo,
        memory=memory,
        queue=queue,
        checkpointer=checkpointer,
        run_id=run_id,
    )
