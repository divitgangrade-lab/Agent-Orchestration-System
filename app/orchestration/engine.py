"""Run engine: starts or resumes a durable LangGraph run and persists every transition."""

from __future__ import annotations

import logging
import time
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from app.config import Settings
from app.errors import NotFoundError, RunStateError
from app.llm import LLMClient
from app.logging import log_event, set_trace_run_id
from app.memory import scope_id_for
from app.orchestration.graph import Orchestrator, OrchestrationState, _clip
from app.repository import PostgresRepository
from app.tools import ToolRegistry

logger = logging.getLogger("app.engine")


class RunEngine:
    def __init__(
        self,
        *,
        settings: Settings,
        repo: PostgresRepository,
        llm: LLMClient,
        memory: Any,
        tools: ToolRegistry,
        checkpointer: BaseCheckpointSaver,
        queue: Any,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.memory = memory
        self.queue = queue
        self.orchestrator = Orchestrator(
            settings=settings, llm=llm, memory=memory, repo=repo, tools=tools
        )
        self.graph = self.orchestrator.build(checkpointer)

    def run_until_pause(self, run_id: str, resume_text: str | None = None) -> dict[str, Any]:
        set_trace_run_id(run_id)
        run = self.repo.get_run(run_id)
        if run is None:
            raise NotFoundError(f"Run {run_id} not found")
        if run["status"] == "completed":
            log_event(logger, "run_skip_completed", run_id=run_id, status="completed")
            return self._view(run_id, run)
        if resume_text is not None and not resume_text.strip():
            raise ValueError("resume_text must not be empty")

        previous_status = run["status"]
        event = (
            "run_resumed"
            if resume_text is not None
            else ("run_retrying" if previous_status == "failed" else "run_started")
        )
        self.repo.update_run(run_id, status="running", error=None)
        self.repo.add_audit(
            run_id,
            event,
            data={"previous_status": previous_status, "has_resume_text": resume_text is not None},
        )
        log_event(
            logger,
            event,
            run_id=run_id,
            channel=run.get("channel"),
            status="running",
        )
        config = {"configurable": {"thread_id": run_id}}
        started = time.monotonic()

        try:
            snapshot = self.graph.get_state(config)
            if snapshot.interrupts:
                payload = self._interrupt_value(snapshot.interrupts[0])
                if resume_text is None:
                    handoff = self._handle_interrupt(run, payload)
                    if handoff["status"] == "answered" and handoff.get("response"):
                        # The human answered before a worker could resume. Use it now.
                        log_event(
                            logger,
                            "handoff_resume_recovered",
                            run_id=run_id,
                            handoff_id=handoff["id"],
                            agent=handoff["specialist"],
                        )
                        result = self.graph.invoke(
                            Command(resume=handoff["response"]), config
                        )
                    else:
                        return self._view(run_id, run)
                else:
                    result = self.graph.invoke(Command(resume=resume_text), config)
            elif snapshot.values and snapshot.values.get("final_answer"):
                self._finalize(run, snapshot.values)
                return self._view(run_id, run)
            elif snapshot.values:
                # A worker stopped after the graph advanced but before the run was finalized.
                if resume_text is not None:
                    log_event(
                        logger,
                        "duplicate_resume_ignored",
                        level=logging.WARNING,
                        run_id=run_id,
                        status="running",
                    )
                result = self.graph.invoke(None, config)
            else:
                if resume_text is not None:
                    raise RunStateError(f"Run {run_id} has no paused checkpoint to resume")
                initial: OrchestrationState = {
                    "run_id": run_id,
                    "user_id": run["user_id"],
                    "task": run["task"],
                    "memory_scope": run["memory_scope"],
                    "memory_key": run["memory_key"],
                    "memory_context": [],
                    "plan": [],
                    "results": [],
                    "current_index": 0,
                    "review_rounds": 0,
                    "last_result": None,
                    "pending_handoff": None,
                    "human_reply": None,
                    "final_answer": None,
                }
                result = self.graph.invoke(initial, config)

            return self._handle_result(run, result, started)
        except Exception as exc:
            self._mark_failed(run_id, exc)
            raise

    def _handle_result(
        self, run: dict[str, Any], result: Any, started: float
    ) -> dict[str, Any]:
        run_id = run["id"]
        interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
        if interrupts:
            self._handle_interrupt(run, self._interrupt_value(interrupts[0]))
            return self._view(run_id, run)

        final_answer = result.get("final_answer") if isinstance(result, dict) else None
        if not final_answer:
            raise RunStateError(f"Graph stopped without a final answer or interrupt for run {run_id}")

        self._finalize(run, result)
        log_event(
            logger,
            "run_finished",
            run_id=run_id,
            status="completed",
            duration_ms=round((time.monotonic() - started) * 1000, 2),
        )
        return self._view(run_id, run)

    def _view(self, run_id: str, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
        run = self.repo.get_run(run_id) or fallback
        if run is None:
            raise NotFoundError(f"Run {run_id} not found")
        run["handoffs"] = self.repo.list_handoffs(run_id=run_id)
        run["outputs"] = self.repo.list_agent_outputs(run_id)
        return run

    @staticmethod
    def _interrupt_value(value: Any) -> dict[str, Any]:
        payload = getattr(value, "value", value)
        if not isinstance(payload, dict):
            raise RunStateError("Interrupt payload is not a dictionary")
        return payload

    def _handle_interrupt(self, run: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        run_id = run["id"]
        handoff, created = self.repo.create_handoff(
            handoff_id=payload["handoff_id"],
            run_id=run_id,
            subtask_id=payload["subtask_id"],
            specialist=payload["specialist"],
            question=payload["question"],
            reason=payload["reason"],
            confidence=payload.get("confidence"),
            context=payload.get("context") or {},
        )
        self.repo.update_run(run_id, status="waiting_human")
        if created:
            self.repo.add_audit(
                run_id,
                "handoff_requested",
                actor=payload["specialist"],
                data={
                    "handoff_id": handoff["id"],
                    "subtask_id": payload["subtask_id"],
                    "reason": payload["reason"],
                    "confidence": payload.get("confidence"),
                    "question": _clip(str(payload["question"]), 1000),
                },
            )
            log_event(
                logger,
                "handoff_requested",
                run_id=run_id,
                agent=payload["specialist"],
                subtask_id=payload["subtask_id"],
                handoff_id=handoff["id"],
                status="waiting_human",
            )
        else:
            log_event(
                logger,
                "handoff_already_persisted",
                run_id=run_id,
                agent=payload["specialist"],
                handoff_id=handoff["id"],
                status=handoff["status"],
            )

        conversation_id = run.get("conversation_id")
        if run.get("channel") == "chat" and conversation_id and handoff["status"] == "pending":
            try:
                self.queue.publish(conversation_id, handoff)
                self.repo.add_audit(
                    run_id,
                    "chat_handoff_queued",
                    data={"handoff_id": handoff["id"], "conversation_id": conversation_id},
                )
            except Exception as exc:
                # The handoff is durable. Chat can fall back to the run's pending handoffs.
                self.repo.add_audit(
                    run_id,
                    "chat_handoff_queue_failed",
                    data={"error": f"{type(exc).__name__}: {exc}"},
                )
                log_event(
                    logger,
                    "chat_handoff_queue_failed",
                    level=logging.WARNING,
                    run_id=run_id,
                    handoff_id=handoff["id"],
                    error=f"{type(exc).__name__}: {exc}",
                )
        return handoff

    def _finalize(self, run: dict[str, Any], state: dict[str, Any]) -> None:
        run_id = run["id"]
        answer = str(state["final_answer"]).strip()
        memory_saved = False
        try:
            self.memory.remember(
                text=f"Task: {run['task']}\nFinal answer: {answer}",
                user_id=run["user_id"],
                scope=run["memory_scope"],
                scope_id=scope_id_for(
                    run["user_id"], run["memory_scope"], run.get("memory_key")
                ),
                run_id=run_id,
                kind="final_answer",
            )
            memory_saved = True
        except Exception as exc:
            self.repo.add_audit(
                run_id,
                "memory_write_failed",
                data={"error": f"{type(exc).__name__}: {exc}"},
            )
            log_event(
                logger,
                "memory_write_failed",
                level=logging.WARNING,
                run_id=run_id,
                error=f"{type(exc).__name__}: {exc}",
            )

        self.repo.update_run(
            run_id,
            status="completed",
            final_answer=answer,
            error=None,
            completed=True,
        )
        self.repo.add_audit(
            run_id,
            "run_completed",
            data={"memory_saved": memory_saved, "answer_chars": len(answer)},
        )

    def _mark_failed(self, run_id: str, exc: Exception) -> None:
        error = f"{type(exc).__name__}: {exc}"[:2000]
        try:
            self.repo.update_run(run_id, status="failed", error=error)
            self.repo.add_audit(run_id, "run_failed", data={"error": error})
        except Exception:
            log_event(
                logger,
                "failed_to_mark_run_failed",
                level=logging.ERROR,
                run_id=run_id,
                error=error,
                exc_info=True,
            )
        log_event(logger, "run_failed", level=logging.ERROR, run_id=run_id, error=error)
