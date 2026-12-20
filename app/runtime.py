"""Process-level wiring for API and Celery worker processes."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row

from app.config import Settings, get_settings
from app.db import Database
from app.llm import build_llm
from app.logging import configure_logging, get_logger, log_event
from app.memory import build_memory
from app.orchestration import RunEngine
from app.queue import HandoffQueue
from app.repository import PostgresRepository
from app.service import OrchestrationService
from app.tools import TOOL_REGISTRY

logger = get_logger("app.runtime")


class CeleryDispatcher:
    def __call__(self, run_id: str, resume_text: str | None = None) -> None:
        # Local import avoids a module cycle: tasks -> runtime -> service -> dispatcher -> tasks.
        from app.tasks import execute_run_task

        execute_run_task.apply_async(args=[run_id, resume_text])


@dataclass
class Runtime:
    settings: Settings
    db: Database
    repo: PostgresRepository
    memory: Any
    tools: Any
    llm: Any
    queue: HandoffQueue
    engine: RunEngine
    service: OrchestrationService
    checkpointer_connection: Any = None

    def close(self) -> None:
        if self.checkpointer_connection is not None:
            try:
                self.checkpointer_connection.close()
            except Exception:
                pass
        self.db.close()


_runtime: Runtime | None = None
_runtime_lock = threading.Lock()


def build_runtime(settings: Settings) -> Runtime:
    configure_logging(settings.log_level)
    llm = build_llm(settings)
    memory = build_memory(settings)
    db = Database(
        settings.database_url,
        min_size=settings.database_pool_min_size,
        max_size=settings.database_pool_max_size,
    )
    checkpointer_connection = None
    try:
        db.init_schema()
        checkpointer_connection = psycopg.connect(
            settings.database_url,
            autocommit=True,
            prepare_threshold=0,
            row_factory=dict_row,
        )
        checkpointer = PostgresSaver(checkpointer_connection)
        checkpointer.setup()
        repo = PostgresRepository(db)
        queue = HandoffQueue(settings.redis_url)
        engine = RunEngine(
            settings=settings,
            repo=repo,
            llm=llm,
            memory=memory,
            tools=TOOL_REGISTRY,
            checkpointer=checkpointer,
            queue=queue,
        )
        service = OrchestrationService(
            settings=settings, repo=repo, queue=queue, dispatcher=CeleryDispatcher()
        )
        return Runtime(
            settings=settings,
            db=db,
            repo=repo,
            memory=memory,
            tools=TOOL_REGISTRY,
            llm=llm,
            queue=queue,
            engine=engine,
            service=service,
            checkpointer_connection=checkpointer_connection,
        )
    except Exception:
        if checkpointer_connection is not None:
            checkpointer_connection.close()
        db.close()
        raise


def get_runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        with _runtime_lock:
            if _runtime is None:
                _runtime = build_runtime(get_settings())
    return _runtime


def close_runtime() -> None:
    global _runtime
    with _runtime_lock:
        if _runtime is not None:
            _runtime.close()
            _runtime = None
