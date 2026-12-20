"""Core API facade. Every interaction surface calls these methods or the HTTP API over them."""

from __future__ import annotations

import uuid
from typing import Any, Callable

from app.config import Settings
from app.errors import (
    ConflictError,
    DispatchError,
    NotFoundError,
    ServiceUnavailableError,
)
from app.logging import get_logger, log_event
from app.repository import PostgresRepository

Dispatcher = Callable[[str, str | None], None]

logger = get_logger("app.service")


class OrchestrationService:
    def __init__(
        self,
        *,
        settings: Settings,
        repo: PostgresRepository,
        queue: Any,
        dispatcher: Dispatcher,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.queue = queue
        self.dispatcher = dispatcher

    def submit_task(
        self,
        *,
        task: str,
        user_id: str,
        channel: str = "api",
        conversation_id: str | None = None,
        memory_scope: str = "user",
        memory_key: str | None = None,
    ) -> dict[str, Any]:
        clean_task = task.strip()
        if not clean_task:
            raise ValueError("task must not be empty")
        if not user_id.strip():
            raise ValueError("user_id must not be empty")
        if memory_scope not in {"user", "task"}:
            raise ValueError("memory_scope must be 'user' or 'task'")
        if memory_scope == "task" and not (memory_key and memory_key.strip()):
            raise ValueError("memory_key is required when memory_scope is 'task'")
        if memory_scope == "user":
            memory_key = None
        if channel == "chat" and not (conversation_id and conversation_id.strip()):
            raise ValueError("conversation_id is required for the chat channel")

        run_id = str(uuid.uuid4())
        task_id = str(uuid.uuid4())
        clean_key = memory_key.strip() if memory_key else None
        clean_conversation = conversation_id.strip() if conversation_id else None
        self.repo.create_run(
            run_id=run_id,
            task_id=task_id,
            prompt=clean_task,
            user_id=user_id.strip(),
            channel=channel,
            conversation_id=clean_conversation,
            memory_scope=memory_scope,
            memory_key=clean_key,
        )
        self.repo.add_audit(
            run_id,
            "run_submitted",
            data={
                "channel": channel,
                "user_id": user_id.strip(),
                "memory_scope": memory_scope,
                "memory_key": clean_key,
            },
        )
        try:
            self.dispatcher(run_id, None)
        except Exception as exc:
            error = f"Dispatch failed: {type(exc).__name__}: {exc}"
            self.repo.update_run(run_id, status="failed", error=error)
            self.repo.add_audit(run_id, "dispatch_failed", data={"error": error})
            log_event(logger, "dispatch_failed", level=30, run_id=run_id, error=error)
            raise DispatchError(error) from exc

        log_event(
            logger,
            "run_submitted",
            run_id=run_id,
            channel=channel,
            status="queued",
        )
        return {"run_id": run_id, "status": "queued"}

    def get_run(self, run_id: str) -> dict[str, Any]:
        run = self.repo.get_run(run_id)
        if run is None:
            raise NotFoundError(f"Run {run_id} not found")
        run["handoffs"] = self.repo.list_handoffs(run_id=run_id)
        run["outputs"] = self.repo.list_agent_outputs(run_id)
        return run

    def list_handoffs(
        self, *, status: str | None = None, run_id: str | None = None
    ) -> list[dict[str, Any]]:
        if status is not None and status not in {"pending", "answered"}:
            raise ValueError("status must be 'pending' or 'answered'")
        if run_id is not None and self.repo.get_run(run_id) is None:
            raise NotFoundError(f"Run {run_id} not found")
        return self.repo.list_handoffs(status=status, run_id=run_id)

    def get_handoff(self, handoff_id: str) -> dict[str, Any]:
        handoff = self.repo.get_handoff(handoff_id)
        if handoff is None:
            raise NotFoundError(f"Handoff {handoff_id} not found")
        return handoff

    def respond(self, handoff_id: str, response: str) -> dict[str, Any]:
        clean = response.strip()
        if not clean:
            raise ValueError("response must not be empty")
        handoff = self.repo.answer_handoff(handoff_id, clean)
        if handoff is None:
            existing = self.repo.get_handoff(handoff_id)
            if existing is None:
                raise NotFoundError(f"Handoff {handoff_id} not found")
            raise ConflictError(f"Handoff {handoff_id} is already {existing['status']}")

        self.repo.add_audit(
            handoff["run_id"],
            "handoff_answered",
            actor="human",
            data={"handoff_id": handoff_id, "response": clean},
        )
        log_event(
            logger,
            "handoff_answered",
            run_id=handoff["run_id"],
            handoff_id=handoff_id,
            agent=handoff["specialist"],
            status="answered",
        )
        try:
            self.dispatcher(handoff["run_id"], clean)
        except Exception as exc:
            self.repo.reopen_handoff(handoff_id)
            error = f"Resume dispatch failed: {type(exc).__name__}: {exc}"
            self.repo.add_audit(
                handoff["run_id"],
                "handoff_resume_dispatch_failed",
                data={"handoff_id": handoff_id, "error": error},
            )
            log_event(
                logger,
                "handoff_resume_dispatch_failed",
                level=30,
                run_id=handoff["run_id"],
                handoff_id=handoff_id,
                error=error,
            )
            raise DispatchError(error) from exc
        return handoff

    def next_chat_handoff(
        self, conversation_id: str, timeout: int | None = None
    ) -> dict[str, Any] | None:
        wait = timeout if timeout is not None else self.settings.chat_long_poll_seconds
        try:
            return self.queue.pop(conversation_id, wait)
        except Exception as exc:
            raise ServiceUnavailableError(
                f"Chat handoff queue unavailable: {type(exc).__name__}: {exc}"
            ) from exc

    def get_trace(self, run_id: str) -> list[dict[str, Any]]:
        if self.repo.get_run(run_id) is None:
            raise NotFoundError(f"Run {run_id} not found")
        return self.repo.list_audit(run_id)
