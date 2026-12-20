"""Malformed model output: one repair attempt, then either continue or ask a human."""

from __future__ import annotations

from app.llm import LLMResponse
from tests.fakes import json_response
from tests.helpers import make_bundle


def test_invalid_supervisor_plan_is_repaired_once(settings):
    plan_calls = {"count": 0}

    def supervisor(messages, tools):
        system = messages[0]["content"]
        if system.startswith("You are the supervisor reviewing"):
            return json_response({"decision": "finish"})
        if system.startswith("You are the supervisor. Write"):
            return json_response({"answer": "Plan recovered after JSON repair."})
        plan_calls["count"] += 1
        if plan_calls["count"] == 1:
            return LLMResponse(content="Sure, I will write a plan in prose instead of JSON.")
        assert "not valid JSON" in messages[-1]["content"]
        return json_response(
            {"subtasks": [{"description": "Write the note.", "specialist": "writer"}]}
        )

    def writer(messages, tools):
        return json_response(
            {
                "output": "Recovered note.",
                "confidence": 0.95,
                "handoff_question": None,
                "unresolved_tool_failure": False,
            }
        )

    bundle = make_bundle(settings, {"supervisor": supervisor, "writer": writer})
    run = bundle.engine.run_until_pause(bundle.run_id)
    assert run["status"] == "completed"
    assert run["final_answer"] == "Plan recovered after JSON repair."
    assert plan_calls["count"] == 2


def test_malformed_specialist_output_twice_becomes_human_handoff(settings):
    writer_responses = [
        LLMResponse(content="This is prose, not the requested JSON object."),
        LLMResponse(content="Still prose after the repair request."),
        json_response(
            {
                "output": "Resolved note using the human's guidance.",
                "confidence": 0.97,
                "handoff_question": None,
                "unresolved_tool_failure": False,
            }
        ),
    ]

    def supervisor(messages, tools):
        system = messages[0]["content"]
        if system.startswith("You are the supervisor reviewing"):
            return json_response({"decision": "finish"})
        if system.startswith("You are the supervisor. Write"):
            return json_response({"answer": "Resolved note using the human's guidance."})
        return json_response(
            {"subtasks": [{"description": "Write the note.", "specialist": "writer"}]}
        )

    def writer(messages, tools):
        return writer_responses.pop(0)

    bundle = make_bundle(settings, {"supervisor": supervisor, "writer": writer})
    paused = bundle.engine.run_until_pause(bundle.run_id)
    assert paused["status"] == "waiting_human"
    handoff = paused["handoffs"][0]
    assert handoff["reason"] == "malformed_output"
    assert handoff["confidence"] == 0.0
    assert "malformed output" in handoff["question"]
    assert handoff["context"]["draft_output"].startswith("This is prose")

    resumed = bundle.engine.run_until_pause(
        bundle.run_id, resume_text="Ignore the formatting issue and write the note."
    )
    assert resumed["status"] == "completed"
    assert resumed["final_answer"] == "Resolved note using the human's guidance."
    assert writer_responses == []
