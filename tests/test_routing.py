"""Supervisor planning, routing, follow-up work and specialist registration."""

from __future__ import annotations

from app.agents import SpecialistDefinition, register_specialist
from app.agents.registry import _SPECIALISTS
from tests.fakes import FakeMemory, json_response, tool_response
from tests.helpers import make_bundle


def test_supervisor_routes_subtasks_tools_followup_and_memory(settings):
    memory = FakeMemory()
    memory.preload(
        "Refund policy: annual plans are refunded within 14 days of purchase.",
        user_id="alice",
        run_id="earlier-run",
    )
    review_calls = {"count": 0}

    def supervisor(messages, tools):
        system = messages[0]["content"]
        if system.startswith("You are the supervisor reviewing"):
            review_calls["count"] += 1
            if review_calls["count"] == 1:
                return json_response(
                    {
                        "decision": "more_work",
                        "reason": "Verify the total with the coder.",
                        "additional_subtasks": [
                            {
                                "description": "Double-check 50 * 0.40 and show the arithmetic.",
                                "specialist": "coder",
                            }
                        ],
                    }
                )
            return json_response({"decision": "finish", "reason": "Cost, copy and arithmetic are present."})
        if system.startswith("You are the supervisor. Write"):
            user = messages[1]["content"]
            assert "50 users * $0.40 = $20.00 per month." in user
            assert "Draft launch note: reliable analytics for a flat $20.00 per month." in user
            return json_response(
                {"answer": "Launch note: reliable analytics for 50 users at $20.00 per month."}
            )
        return json_response(
            {
                "subtasks": [
                    {
                        "description": "Compute the projected monthly cost for 50 users at $0.40 each.",
                        "specialist": "researcher",
                    },
                    {
                        "description": "Draft a one-sentence launch note using the projected cost.",
                        "specialist": "writer",
                    },
                ]
            }
        )

    def researcher(messages, tools):
        if tools:
            return tool_response("calculator", {"expression": "50 * 0.40"}, "calc-1")
        return json_response(
            {
                "output": "50 users * $0.40 = $20.00 per month.",
                "confidence": 0.97,
                "handoff_question": None,
                "unresolved_tool_failure": False,
            }
        )

    def writer(messages, tools):
        return json_response(
            {
                "output": "Draft launch note: reliable analytics for a flat $20.00 per month.",
                "confidence": 0.93,
                "handoff_question": None,
                "unresolved_tool_failure": False,
            }
        )

    def coder(messages, tools):
        return json_response(
            {
                "output": "50 * 0.40 = 20.00 exactly.",
                "confidence": 0.99,
                "handoff_question": None,
                "unresolved_tool_failure": False,
            }
        )

    bundle = make_bundle(
        settings,
        {"supervisor": supervisor, "researcher": researcher, "writer": writer, "coder": coder},
        memory=memory,
    )
    run = bundle.engine.run_until_pause(bundle.run_id)

    assert run["status"] == "completed"
    assert run["error"] is None
    assert run["final_answer"] == "Launch note: reliable analytics for 50 users at $20.00 per month."
    assert run["handoffs"] == []

    outputs = bundle.repo.list_agent_outputs(bundle.run_id)
    assert [item["specialist"] for item in outputs] == ["researcher", "writer", "coder"]
    assert [item["subtask_id"] for item in outputs] == ["s1", "s2", "s3"]
    assert outputs[0]["tool_calls"][0]["name"] == "calculator"
    assert outputs[0]["tool_calls"][0]["output"]["result"] == 20.0
    assert review_calls["count"] == 2

    # Memory was read before planning and written after completion.
    assert len(memory.retrieve_calls) == 1
    assert memory.retrieve_calls[0]["user_id"] == "alice"
    assert memory.retrieve_calls[0]["scope"] == "user"
    assert len(memory.writes) == 1
    assert memory.writes[0]["run_id"] == bundle.run_id
    assert "Launch note" in memory.writes[0]["text"]
    plan_user_prompt = bundle.llm.calls_for("supervisor")[0]["messages"][1]["content"]
    assert "annual plans are refunded within 14 days" in plan_user_prompt
    plan_system_prompt = bundle.llm.calls_for("supervisor")[0]["messages"][0]["content"]
    assert "- researcher:" in plan_system_prompt
    assert "- writer:" in plan_system_prompt
    assert "- coder:" in plan_system_prompt

    events = [entry["event"] for entry in bundle.repo.list_audit(bundle.run_id)]
    for expected in (
        "memory_retrieved",
        "plan_created",
        "tool_call",
        "review_requested_more_work",
        "run_completed",
    ):
        assert expected in events


def test_registered_specialist_joins_roster_without_supervisor_changes(settings):
    register_specialist(
        SpecialistDefinition(
            name="editor",
            description="Tightens copy and fixes grammar. Use for final prose edits.",
            system_prompt="You are the editor. Tighten the supplied copy without adding facts.",
        )
    )
    captured = {}

    def supervisor(messages, tools):
        system = messages[0]["content"]
        if system.startswith("You are the supervisor reviewing"):
            return json_response({"decision": "finish", "reason": "Edited copy is ready."})
        if system.startswith("You are the supervisor. Write"):
            return json_response({"answer": "Tightened launch note."})
        captured["system"] = system
        return json_response(
            {
                "subtasks": [
                    {"description": "Tighten the launch note.", "specialist": "editor"}
                ]
            }
        )

    def editor(messages, tools):
        return json_response(
            {
                "output": "Tightened launch note.",
                "confidence": 0.95,
                "handoff_question": None,
                "unresolved_tool_failure": False,
            }
        )

    try:
        bundle = make_bundle(settings, {"supervisor": supervisor, "editor": editor})
        run = bundle.engine.run_until_pause(bundle.run_id)
        assert run["status"] == "completed"
        assert "- editor: Tightens copy and fixes grammar." in captured["system"]
        assert [item["specialist"] for item in bundle.repo.list_agent_outputs(bundle.run_id)] == [
            "editor"
        ]
    finally:
        _SPECIALISTS.pop("editor", None)


def test_unknown_specialist_is_safely_routed_to_default(settings):
    def supervisor(messages, tools):
        system = messages[0]["content"]
        if system.startswith("You are the supervisor reviewing"):
            return json_response({"decision": "finish"})
        if system.startswith("You are the supervisor. Write"):
            return json_response({"answer": "Handled by the fallback specialist."})
        return json_response(
            {
                "subtasks": [
                    {"description": "Handle the whole task.", "specialist": "not_registered"}
                ]
            }
        )

    def researcher(messages, tools):
        return json_response(
            {
                "output": "Fallback specialist handled it.",
                "confidence": 0.9,
                "handoff_question": None,
                "unresolved_tool_failure": False,
            }
        )

    bundle = make_bundle(settings, {"supervisor": supervisor, "researcher": researcher})
    run = bundle.engine.run_until_pause(bundle.run_id)
    assert run["status"] == "completed"
    outputs = bundle.repo.list_agent_outputs(bundle.run_id)
    assert [item["specialist"] for item in outputs] == ["researcher"]
