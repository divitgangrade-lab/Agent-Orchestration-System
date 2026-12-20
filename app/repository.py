"""PostgreSQL repository for tasks, runs, outputs, handoffs and the audit trail."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from psycopg.types.json import Jsonb

from app.db import Database

_UNSET = object()


def _iso(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _run_view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "status": row["status"],
        "task": row["task"],
        "user_id": row["user_id"],
        "channel": row["channel"],
        "conversation_id": row["conversation_id"],
        "memory_scope": row["memory_scope"],
        "memory_key": row["memory_key"],
        "final_answer": row["final_answer"],
        "error": row["error"],
        "created_at": _iso(row["created_at"]),
        "updated_at": _iso(row["updated_at"]),
        "completed_at": _iso(row["completed_at"]),
    }


def _handoff_view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "run_id": row["run_id"],
        "subtask_id": row["subtask_id"],
        "specialist": row["specialist"],
        "question": row["question"],
        "reason": row["reason"],
        "confidence": row["confidence"],
        "context": row["context"] or {},
        "status": row["status"],
        "response": row["response"],
        "created_at": _iso(row["created_at"]),
        "answered_at": _iso(row["answered_at"]),
    }


def _output_view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "run_id": row["run_id"],
        "subtask_id": row["subtask_id"],
        "specialist": row["specialist"],
        "attempt": row["attempt"],
        "output": row["output"],
        "confidence": row["confidence"],
        "tool_calls": row["tool_calls"] or [],
        "created_at": _iso(row["created_at"]),
    }


def _audit_view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "run_id": row["run_id"],
        "event": row["event"],
        "actor": row["actor"],
        "data": row["data"] or {},
        "created_at": _iso(row["created_at"]),
    }


class PostgresRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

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
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO tasks (id, user_id, prompt, channel, conversation_id, memory_scope, memory_key)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (task_id, user_id, prompt, channel, conversation_id, memory_scope, memory_key),
            )
            conn.execute(
                "INSERT INTO runs (id, task_id, status) VALUES (%s, %s, 'queued')",
                (run_id, task_id),
            )
        run = self.get_run(run_id)
        assert run is not None
        return run

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._db.connection() as conn:
            row = conn.execute(
                """
                SELECT r.id, r.status, r.final_answer, r.error, r.created_at, r.updated_at,
                       r.completed_at, t.prompt AS task, t.user_id, t.channel,
                       t.conversation_id, t.memory_scope, t.memory_key
                FROM runs r
                JOIN tasks t ON t.id = r.task_id
                WHERE r.id = %s
                """,
                (run_id,),
            ).fetchone()
        return _run_view(row) if row else None

    def update_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        final_answer: str | None | object = _UNSET,
        error: str | None | object = _UNSET,
        completed: bool = False,
    ) -> None:
        sets = ["updated_at = now()"]
        params: list[Any] = []
        if status is not None:
            sets.append("status = %s")
            params.append(status)
        if final_answer is not _UNSET:
            sets.append("final_answer = %s")
            params.append(final_answer)
        if error is not _UNSET:
            sets.append("error = %s")
            params.append(error)
        if completed:
            sets.append("completed_at = now()")
        params.append(run_id)
        with self._db.connection() as conn:
            conn.execute(f"UPDATE runs SET {', '.join(sets)} WHERE id = %s", params)

    def create_handoff(
        self,
        *,
        handoff_id: str,
        run_id: str,
        subtask_id: str,
        specialist: str,
        question: str,
        reason: str,
        confidence: float | None,
        context: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        with self._db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO handoffs
                    (id, run_id, subtask_id, specialist, question, reason, confidence, context)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO NOTHING
                RETURNING *
                """,
                (
                    handoff_id,
                    run_id,
                    subtask_id,
                    specialist,
                    question,
                    reason,
                    confidence,
                    Jsonb(context),
                ),
            ).fetchone()
            if row:
                return _handoff_view(row), True
            row = conn.execute("SELECT * FROM handoffs WHERE id = %s", (handoff_id,)).fetchone()
        if row is None:  # pragma: no cover - only possible with manual data changes
            raise RuntimeError(f"Handoff {handoff_id} disappeared during create")
        return _handoff_view(row), False

    def get_handoff(self, handoff_id: str) -> dict[str, Any] | None:
        with self._db.connection() as conn:
            row = conn.execute("SELECT * FROM handoffs WHERE id = %s", (handoff_id,)).fetchone()
        return _handoff_view(row) if row else None

    def list_handoffs(
        self, *, status: str | None = None, run_id: str | None = None
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = %s")
            params.append(status)
        if run_id is not None:
            clauses.append("run_id = %s")
            params.append(run_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._db.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM handoffs {where} ORDER BY created_at ASC, id ASC", params
            ).fetchall()
        return [_handoff_view(row) for row in rows]

    def answer_handoff(self, handoff_id: str, response: str) -> dict[str, Any] | None:
        with self._db.connection() as conn:
            row = conn.execute(
                """
                UPDATE handoffs
                SET status = 'answered', response = %s, answered_at = now()
                WHERE id = %s AND status = 'pending'
                RETURNING *
                """,
                (response, handoff_id),
            ).fetchone()
        return _handoff_view(row) if row else None

    def reopen_handoff(self, handoff_id: str) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                UPDATE handoffs
                SET status = 'pending', response = NULL, answered_at = NULL
                WHERE id = %s AND status = 'answered'
                """,
                (handoff_id,),
            )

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
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO agent_outputs
                    (run_id, subtask_id, specialist, attempt, output, confidence, tool_calls)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (run_id, subtask_id, attempt) DO UPDATE
                SET specialist = EXCLUDED.specialist,
                    output = EXCLUDED.output,
                    confidence = EXCLUDED.confidence,
                    tool_calls = EXCLUDED.tool_calls,
                    created_at = now()
                """,
                (
                    run_id,
                    subtask_id,
                    specialist,
                    attempt,
                    output,
                    confidence,
                    Jsonb(tool_calls),
                ),
            )

    def list_agent_outputs(self, run_id: str) -> list[dict[str, Any]]:
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_outputs WHERE run_id = %s ORDER BY id ASC", (run_id,)
            ).fetchall()
        return [_output_view(row) for row in rows]

    def add_audit(
        self, run_id: str, event: str, *, actor: str = "system", data: dict[str, Any] | None = None
    ) -> None:
        with self._db.connection() as conn:
            conn.execute(
                "INSERT INTO audit_log (run_id, event, actor, data) VALUES (%s, %s, %s, %s)",
                (run_id, event, actor, Jsonb(data or {})),
            )

    def list_audit(self, run_id: str) -> list[dict[str, Any]]:
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_log WHERE run_id = %s ORDER BY id ASC", (run_id,)
            ).fetchall()
        return [_audit_view(row) for row in rows]
