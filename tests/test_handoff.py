"""Human handoff: pause with a durable interrupt, answer, resume after a fresh graph build."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.errors import ConflictError
from app.orchestration import RunEngine
from app.service import OrchestrationService
from app.tools import TOOL_REGISTRY
from tests.fakes import (
    FakeMemory,
    InMemoryQueue,
    InMemoryRepository,
    ScriptedLLM,
    json_response,
    tool_response,
)
from tests.helpers import make_bundle


def _supervisor(messages, tools):
    system = messages[0]["content"]
    if system.startswith("You are the supervisor reviewing"):
        return json_response({"decision": "finish", "reason": "Note is complete."})
    if system.startswith("You are the supervisor. Write"):
        return json_response(
            {"answer": "Annual plans can be refunded within 14 days. Analytics costs $20 per month for 50 users."}
        )
    return json_response(
        {
            "subtasks": [
                {
                    "description": "Draft a launch note that states the annual-plan refund window.",
                    "specialist": "writer",
                }
            ]
        }
    )


def test_low_confidence_handoff_pauses_and_resumes_from_checkpoint(settings):
    repo = InMemoryRepository()
    memory = FakeMemory()
    queue = InMemoryQueue()
    saver = InMemorySaver()
    writer_calls = {"count": 0}
    synthesis_prompts = []

    def writer(messages, tools):
        writer_calls["count"] += 1
        user_text = "\n".join(m["content"] for m in messages if m["role"] == "user")
        if writer_calls["count"] == 1:
            return json_response(
                {
                    "output": "Draft: annual plans have a refund window, but I do not know how long it is.",
                    "confidence": 0.35,
                    "handoff_question": None,
                    "unresolved_tool_failure": False,
                }
            )
        assert "Human clarification (authoritative)" in user_text
        assert "Refund within 14 days." in user_text
        return json_response(
            {
                "output": "Annual plans can be refunded within 14 days.",
                "confidence": 0.98,
                "handoff_question": None,
                "unresolved_tool_failure": False,
            }
        )

    def supervisor(messages, tools):
        if messages[0]["content"].startswith("You are the supervisor. Write"):
            synthesis_prompts.append(messages[1]["content"])
        return _supervisor(messages, tools)

    handlers = {"supervisor": supervisor, "writer": writer}
    table = settings.agent_models()

    run_id = "run-handoff-1"
    repo.create_run(
        run_id=run_id,
        task_id="task-handoff-1",
        prompt="Write a launch note with the annual-plan refund window.",
        user_id="alice",
        channel="chat",
        conversation_id="conversation-1",
        memory_scope="user",
        memory_key=None,
    )
    engine_one = RunEngine(
        settings=settings,
        repo=repo,
        llm=ScriptedLLM(table, handlers),
        memory=memory,
        tools=TOOL_REGISTRY,
        checkpointer=saver,
        queue=queue,
    )

    paused = engine_one.run_until_pause(run_id)
    assert paused["status"] == "waiting_human"
    handoffs = repo.list_handoffs(run_id=run_id)
    assert len(handoffs) == 1
    handoff = handoffs[0]
    assert handoff["status"] == "pending"
    assert handoff["specialist"] == "writer"
    assert handoff["reason"] == "low_confidence"
    assert handoff["confidence"] == 0.35
    assert "35% confident" in handoff["question"]
    assert "missing details" in handoff["question"]
    assert "Draft: annual plans" in handoff["context"]["draft_output"]
    assert len(queue.published) == 1
    assert queue.published[0][0] == "conversation-1"
    assert queue.published[0][1]["id"] == handoff["id"]

    # The worker can die here. Build a new graph on the same checkpoint store.
    engine_two = RunEngine(
        settings=settings,
        repo=repo,
        llm=ScriptedLLM(table, handlers),
        memory=memory,
        tools=TOOL_REGISTRY,
        checkpointer=saver,
        queue=queue,
    )
    snapshot = engine_two.graph.get_state({"configurable": {"thread_id": run_id}})
    assert len(snapshot.interrupts) == 1
    assert snapshot.interrupts[0].value["question"] == handoff["question"]

    dispatches: list[tuple[str, str | None]] = []
    service = OrchestrationService(
        settings=settings,
        repo=repo,
        queue=queue,
        dispatcher=lambda rid, text: dispatches.append((rid, text)),
    )
    answered = service.respond(handoff["id"], "Refund within 14 days.")
    assert answered["status"] == "answered"
    assert dispatches == [(run_id, "Refund within 14 days.")]

    with pytest.raises(ConflictError):
        service.respond(handoff["id"], "Second answer should conflict.")

    resumed = engine_two.run_until_pause(run_id, resume_text="Refund within 14 days.")
    assert resumed["status"] == "completed"
    assert resumed["error"] is None
    assert "14 days" in resumed["final_answer"]
    assert repo.get_handoff(handoff["id"])["status"] == "answered"
    assert repo.get_handoff(handoff["id"])["response"] == "Refund within 14 days."

    outputs = repo.list_agent_outputs(run_id)
    assert [(item["specialist"], item["attempt"]) for item in outputs] == [
        ("writer", 1),
        ("writer", 2),
    ]
    assert outputs[1]["output"] == "Annual plans can be refunded within 14 days."
    assert writer_calls["count"] == 2
    assert "Human clarification: Refund within 14 days." in synthesis_prompts[0]
    assert len(memory.writes) == 1
    assert "Annual plans can be refunded within 14 days." in memory.writes[0]["text"]

    events = [entry["event"] for entry in repo.list_audit(run_id)]
    for expected in (
        "handoff_requested",
        "chat_handoff_queued",
        "handoff_answered",
        "run_resumed",
        "handoff_resolved",
        "run_completed",
    ):
        assert expected in events

    # Celery can deliver the same completed run again; it must be a no-op.
    again = engine_two.run_until_pause(run_id)
    assert again["status"] == "completed"
    assert writer_calls["count"] == 2


def test_unresolved_tool_failure_requests_human_input(settings):
    coder_calls = {"count": 0}

    def supervisor(messages, tools):
        system = messages[0]["content"]
        if system.startswith("You are the supervisor reviewing"):
            return json_response({"decision": "finish"})
        if system.startswith("You are the supervisor. Write"):
            return json_response({"answer": "The required tool was unavailable; the human confirmed the value is 42."})
        return json_response(
            {
                "subtasks": [
                    {"description": "Get the value from the required tool.", "specialist": "coder"}
                ]
            }
        )

    def coder(messages, tools):
        coder_calls["count"] += 1
        if coder_calls["count"] == 1:
            return tool_response("calculator", {"expression": "42 +"}, "bad-call")
        if coder_calls["count"] == 2:
            return json_response(
                {
                    "output": "Could not compute the value because the calculator rejected the expression.",
                    "confidence": 0.9,
                    "handoff_question": None,
                    "unresolved_tool_failure": True,
                }
            )
        assert any("The value is 42." in m["content"] for m in messages if m["role"] == "user")
        return json_response(
            {
                "output": "The value is 42.",
                "confidence": 0.99,
                "handoff_question": None,
                "unresolved_tool_failure": False,
            }
        )

    bundle = make_bundle(settings, {"supervisor": supervisor, "coder": coder})
    paused = bundle.engine.run_until_pause(bundle.run_id)
    assert paused["status"] == "waiting_human"
    handoff = paused["handoffs"][0]
    assert handoff["reason"] == "unresolved_tool_failure"
    assert "tool required" in handoff["question"]
    assert handoff["context"]["tool_calls"][0]["ok"] is False
    assert coder_calls["count"] == 2

    resumed = bundle.engine.run_until_pause(bundle.run_id, resume_text="The value is 42.")
    assert resumed["status"] == "completed"
    assert coder_calls["count"] == 3
    outputs = bundle.repo.list_agent_outputs(bundle.run_id)
    assert outputs[-1]["output"] == "The value is 42."
