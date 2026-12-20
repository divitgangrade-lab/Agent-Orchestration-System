"""API adapter: auth, CORS, chat queue handoff delivery, respond and run retrieval."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from app.api import create_app
from app.config import get_settings
from app.errors import ConfigurationError
from app.orchestration import RunEngine
from app.service import OrchestrationService
from app.tools import TOOL_REGISTRY
from tests.fakes import (
    FakeDB,
    FakeMemory,
    InMemoryQueue,
    InMemoryRepository,
    ScriptedLLM,
    json_response,
)


def _make_stack(settings):
    repo = InMemoryRepository()
    memory = FakeMemory()
    queue = InMemoryQueue()
    writer_calls = {"count": 0}

    def supervisor(messages, tools):
        system = messages[0]["content"]
        if system.startswith("You are the supervisor reviewing"):
            return json_response({"decision": "finish"})
        if system.startswith("You are the supervisor. Write"):
            return json_response({"answer": "Refund window confirmed: 14 days."})
        return json_response(
            {
                "subtasks": [
                    {"description": "Draft the refund note.", "specialist": "writer"}
                ]
            }
        )

    def writer(messages, tools):
        writer_calls["count"] += 1
        if writer_calls["count"] == 1:
            return json_response(
                {
                    "output": "Draft refund note with an unknown window.",
                    "confidence": 0.4,
                    "handoff_question": "What is the annual-plan refund window?",
                    "unresolved_tool_failure": False,
                }
            )
        return json_response(
            {
                "output": "Annual plans can be refunded within 14 days.",
                "confidence": 0.97,
                "handoff_question": None,
                "unresolved_tool_failure": False,
            }
        )

    llm = ScriptedLLM(settings.agent_models(), {"supervisor": supervisor, "writer": writer})
    engine = RunEngine(
        settings=settings,
        repo=repo,
        llm=llm,
        memory=memory,
        tools=TOOL_REGISTRY,
        checkpointer=InMemorySaver(),
        queue=queue,
    )
    dispatches: list[tuple[str, str | None]] = []
    service = OrchestrationService(
        settings=settings,
        repo=repo,
        queue=queue,
        dispatcher=lambda run_id, text: dispatches.append((run_id, text)),
    )
    runtime = SimpleNamespace(settings=settings, service=service, db=FakeDB(), queue=queue)
    return SimpleNamespace(
        repo=repo,
        memory=memory,
        queue=queue,
        engine=engine,
        service=service,
        dispatches=dispatches,
        writer_calls=writer_calls,
        runtime=runtime,
    )


def test_chat_handoff_round_trip_through_api_and_cors(settings):
    stack = _make_stack(settings)
    app = create_app(stack.runtime)
    auth = {"Authorization": "Bearer test-token"}
    origin_headers = {
        "Origin": "chrome-extension://abcdefghijklmnop",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type",
    }

    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200

        # Preflight for the browser extension origin.
        preflight = client.options("/v1/runs", headers=origin_headers)
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == "chrome-extension://abcdefghijklmnop"
        blocked = client.options(
            "/v1/runs",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        assert blocked.status_code == 400
        assert "access-control-allow-origin" not in blocked.headers

        # Auth is required on every /v1 route.
        unauthenticated = client.post(
            "/v1/runs",
            json={"task": "Write a note", "user_id": "alice", "channel": "api"},
        )
        assert unauthenticated.status_code == 401

        invalid_scope = client.post(
            "/v1/runs",
            headers={**auth, "Origin": "chrome-extension://abcdefghijklmnop"},
            json={
                "task": "Write a note",
                "user_id": "alice",
                "channel": "api",
                "memory_scope": "task",
            },
        )
        assert invalid_scope.status_code == 422
        assert invalid_scope.headers["access-control-allow-origin"] == "chrome-extension://abcdefghijklmnop"

        submitted = client.post(
            "/v1/runs",
            headers=auth,
            json={
                "task": "Write a refund note.",
                "user_id": "alice",
                "channel": "chat",
                "conversation_id": "conv-api",
            },
        )
        assert submitted.status_code == 202
        run_id = submitted.json()["run_id"]
        assert stack.dispatches == [(run_id, None)]

        # Background worker runs until the handoff interrupt and publishes to the chat queue.
        paused = stack.engine.run_until_pause(run_id)
        assert paused["status"] == "waiting_human"
        assert len(stack.queue.published) == 1

        next_message = client.get("/v1/chat/conv-api/next?timeout=1", headers=auth)
        assert next_message.status_code == 200
        handoff = next_message.json()
        assert handoff["run_id"] == run_id
        assert handoff["status"] == "pending"
        assert handoff["question"] == "What is the annual-plan refund window?"
        assert client.get("/v1/chat/conv-api/next?timeout=1", headers=auth).status_code == 204

        # Batch and CLI read the same pending handoff from PostgreSQL (here the fake repo).
        pending = client.get("/v1/handoffs?status=pending", headers=auth)
        assert pending.status_code == 200
        assert [item["id"] for item in pending.json()] == [handoff["id"]]
        run_view = client.get(f"/v1/runs/{run_id}", headers=auth).json()
        assert run_view["status"] == "waiting_human"
        assert run_view["handoffs"][0]["context"]["draft_output"].startswith("Draft refund note")
        assert run_view["outputs"][0]["specialist"] == "writer"

        answered = client.post(
            f"/v1/handoffs/{handoff['id']}/respond",
            headers=auth,
            json={"response": "It is 14 days."},
        )
        assert answered.status_code == 202
        assert answered.json()["status"] == "answered"
        assert stack.dispatches[-1] == (run_id, "It is 14 days.")

        duplicate = client.post(
            f"/v1/handoffs/{handoff['id']}/respond",
            headers=auth,
            json={"response": "Again."},
        )
        assert duplicate.status_code == 409

        # The resume task continues from the checkpoint in a fresh call.
        completed = stack.engine.run_until_pause(run_id, resume_text="It is 14 days.")
        assert completed["status"] == "completed"

        final = client.get(f"/v1/runs/{run_id}", headers=auth)
        assert final.status_code == 200
        body = final.json()
        assert body["status"] == "completed"
        assert body["final_answer"] == "Refund window confirmed: 14 days."
        assert body["handoffs"][0]["response"] == "It is 14 days."
        assert body["completed_at"] is not None

        trace = client.get(f"/v1/runs/{run_id}/audit", headers=auth)
        assert trace.status_code == 200
        trace_events = [entry["event"] for entry in trace.json()]
        assert "handoff_requested" in trace_events
        assert "handoff_answered" in trace_events
        assert "run_completed" in trace_events

        missing = client.get("/v1/runs/does-not-exist", headers=auth)
        assert missing.status_code == 404
        assert stack.writer_calls["count"] == 2


def _all_routes(routes):
    for route in routes:
        if getattr(route, "path", None):
            yield route
        nested = getattr(route, "original_router", None)
        if nested is not None:
            yield from _all_routes(nested.routes)


def test_every_v1_route_requires_bearer_token(settings):
    stack = _make_stack(settings)
    app = create_app(stack.runtime)
    v1_routes = [
        route for route in _all_routes(app.routes) if route.path.startswith("/v1/")
    ]
    assert len(v1_routes) >= 7

    with TestClient(app) as client:
        for route in v1_routes:
            path = re.sub(r"\{[^}]+\}", "sample-id", route.path)
            for method in sorted((route.methods or set()) - {"HEAD", "OPTIONS"}):
                kwargs: dict[str, object] = {}
                if method == "POST" and path.endswith("/respond"):
                    kwargs["json"] = {"response": "ok"}
                elif method == "POST":
                    kwargs["json"] = {"task": "Write a note", "user_id": "alice"}
                for headers in ({}, {"Authorization": "Bearer wrong-token"}):
                    response = client.request(method, path, headers=headers, **kwargs)
                    assert response.status_code == 401, (method, path, response.status_code)


def test_v1_rejects_missing_authorization_header(settings):
    stack = _make_stack(settings)
    app = create_app(stack.runtime)
    with TestClient(app) as client:
        response = client.post(
            "/v1/runs",
            json={"task": "Write a note", "user_id": "alice", "channel": "api"},
        )
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.json()["detail"] == "Invalid or missing bearer token"


def test_v1_rejects_wrong_bearer_scheme(settings):
    stack = _make_stack(settings)
    app = create_app(stack.runtime)
    payload = {"task": "Write a note", "user_id": "alice", "channel": "api"}
    with TestClient(app) as client:
        for header in ("Basic test-token", "Token test-token", "Bearer", "bearer"):
            response = client.post(
                "/v1/runs", headers={"Authorization": header}, json=payload
            )
            assert response.status_code == 401, header
            assert response.headers["www-authenticate"] == "Bearer"


def test_weak_token_is_rejected_at_startup(monkeypatch):
    monkeypatch.setenv("API_AUTH_TOKEN", "change-me")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost:5432/test")
    get_settings.cache_clear()
    try:
        with pytest.raises(ConfigurationError, match="API_AUTH_TOKEN"):
            create_app()
    finally:
        get_settings.cache_clear()


def test_healthz_is_public_without_authorization(settings):
    stack = _make_stack(settings)
    app = create_app(stack.runtime)
    with TestClient(app) as client:
        for headers in ({}, {"Authorization": "Bearer wrong-token"}):
            response = client.get("/healthz", headers=headers)
            assert response.status_code == 200
            assert response.json() == {
                "status": "ok",
                "checks": {"postgres": "ok", "redis": "ok"},
            }


def test_request_fields_are_trimmed_by_validators():
    from app.api import CreateRunRequest, HandoffRespondRequest

    request = CreateRunRequest(task="  Write a note  ", user_id="  alice  ")
    assert request.task == "Write a note"
    assert request.user_id == "alice"
    assert HandoffRespondRequest(response="  yes  ").response == "yes"
    for field in ("task", "user_id"):
        payload = {"task": "ok", "user_id": "alice", field: "   "}
        try:
            CreateRunRequest(**payload)
        except ValueError:
            pass
        else:
            raise AssertionError(f"blank {field} was accepted")
