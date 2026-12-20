"""Scripted OpenAI-compatible chat-completions server for the end-to-end check.

This file is only imported by the E2E runner. It lets the real API and Celery worker
use the production OpenAI provider without API keys or network access.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

STUB_API_KEY = "e2e-local-key"
PRIOR_TASK_MARKER = "Remember this for the next note:"
FOLLOWUP_TASK_MARKER = "Using what I told you about the audience"
HANDOFF_QUESTION = "What is the refund window for annual plans?"
HUMAN_REPLY = "Annual plans can be refunded within 14 days of purchase. Keep the note under 75 words."
AUDIENCE_ANSWER = (
    "Noted. The audience is operations leads, and they prefer short, practical notes with concrete numbers."
)
FINAL_ANSWER = (
    "Launch note: our analytics add-on costs $20.00 per month for 50 users. "
    "Annual plans can be refunded within 14 days of purchase. Written for operations leads."
)
RESEARCHER_OUTPUT = "Projected monthly cost for 50 users at $0.40 per user is $20.00."
WRITER_DRAFT = "Draft: analytics costs $20.00 per month for 50 users. The refund window still needs confirmation."
WRITER_FINAL = (
    "Launch note: analytics costs $20.00 per month for 50 users. "
    "Annual plans can be refunded within 14 days of purchase. Written for operations leads."
)


class StubScriptError(RuntimeError):
    """Raised when the application asks the stub for something the scenario does not expect."""


def _require(text: str, needle: str, context: str) -> None:
    if needle not in text:
        raise StubScriptError(f"{context}: missing {needle!r}")


def _json_content(payload: dict[str, Any]) -> str:
    return json.dumps(payload)


def _completion(
    model: str,
    *,
    number: int,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    finish_reason = "stop"
    if tool_calls:
        finish_reason = "tool_calls"
        message["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
            }
            for call in tool_calls
        ]
    return {
        "id": f"chatcmpl-e2e-{number}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }


class ScriptedChat:
    """Deterministic model replies for the memory, tool, handoff and resume flow."""

    def __init__(self) -> None:
        self.request_count = 0
        self.errors: list[str] = []
        self._lock = threading.Lock()

    def record_error(self, message: str) -> None:
        with self._lock:
            self.errors.append(message)

    def response(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.request_count += 1
            number = self.request_count
        try:
            content, tool_calls = self._reply(body, number)
        except StubScriptError as exc:
            with self._lock:
                self.errors.append(str(exc))
            raise
        return _completion(
            str(body.get("model") or "gpt-e2e"),
            number=number,
            content=content,
            tool_calls=tool_calls,
        )

    def _reply(
        self, body: dict[str, Any], number: int
    ) -> tuple[str | None, list[dict[str, Any]] | None]:
        messages = body.get("messages")
        if not isinstance(messages, list):
            raise StubScriptError("request has no messages list")
        system = "\n".join(
            str(message.get("content") or "")
            for message in messages
            if isinstance(message, dict) and message.get("role") == "system"
        )
        user_text = "\n".join(
            str(message.get("content") or "")
            for message in messages
            if isinstance(message, dict) and message.get("role") == "user"
        )

        if system.startswith("You are the supervisor of a multi-agent system."):
            return self._plan(user_text), None
        if system.startswith("You are the supervisor reviewing specialist results."):
            return _json_content({"decision": "finish", "reason": "The results cover the task."}), None
        if system.startswith("You are the supervisor. Write the final answer"):
            return self._synthesize(user_text), None
        if system.startswith("You are the researcher specialist."):
            return self._researcher(messages, body, number)
        if system.startswith("You are the writer specialist."):
            return self._writer(user_text), None
        raise StubScriptError(f"unexpected system prompt: {system[:160]!r}")

    def _plan(self, user_text: str) -> str:
        if FOLLOWUP_TASK_MARKER in user_text:
            # The second run must retrieve the memory written after the first run.
            _require(user_text, "operations leads", "second supervisor plan did not receive memory")
            return _json_content(
                {
                    "subtasks": [
                        {
                            "description": (
                                "Calculate the projected monthly cost for 50 users at $0.40 per user "
                                "using the calculator."
                            ),
                            "specialist": "researcher",
                        },
                        {
                            "description": (
                                "Write a launch note of about 70 words for operations leads. Include "
                                "the projected monthly cost and the refund window for annual plans. "
                                "If the refund window is unknown, ask the human."
                            ),
                            "specialist": "writer",
                        },
                    ]
                }
            )
        if PRIOR_TASK_MARKER in user_text:
            return _json_content(
                {
                    "subtasks": [
                        {
                            "description": "Acknowledge the audience note and confirm that it is remembered.",
                            "specialist": "writer",
                        }
                    ]
                }
            )
        raise StubScriptError(f"unexpected task in plan prompt: {user_text[:160]!r}")

    def _researcher(
        self, messages: list[dict[str, Any]], body: dict[str, Any], number: int
    ) -> tuple[str | None, list[dict[str, Any]] | None]:
        tool_events = [
            message for message in messages if isinstance(message, dict) and message.get("role") == "tool"
        ]
        if not tool_events:
            tool_names = {
                str(tool.get("function", {}).get("name"))
                for tool in body.get("tools") or []
                if isinstance(tool, dict)
            }
            if "calculator" not in tool_names:
                raise StubScriptError("researcher request did not offer the calculator tool")
            return None, [
                {
                    "id": f"call_e2e_calc_{number}",
                    "name": "calculator",
                    "arguments": {"expression": "50 * 0.40"},
                }
            ]
        try:
            payload = json.loads(str(tool_events[-1].get("content") or ""))
        except ValueError as exc:
            raise StubScriptError(f"researcher tool result is not JSON: {exc}") from exc
        output = payload.get("output") if isinstance(payload, dict) else None
        if not payload.get("ok") or not isinstance(output, dict) or float(output.get("result", 0)) != 20.0:
            raise StubScriptError(f"calculator tool did not return 20.0: {payload!r}")
        return (
            _json_content(
                {
                    "output": RESEARCHER_OUTPUT,
                    "confidence": 0.97,
                    "handoff_question": None,
                    "unresolved_tool_failure": False,
                }
            ),
            None,
        )

    def _writer(self, user_text: str) -> str:
        if FOLLOWUP_TASK_MARKER not in user_text:
            if PRIOR_TASK_MARKER in user_text:
                return _json_content(
                    {
                        "output": AUDIENCE_ANSWER,
                        "confidence": 0.99,
                        "handoff_question": None,
                        "unresolved_tool_failure": False,
                    }
                )
            raise StubScriptError(f"unexpected task in writer prompt: {user_text[:160]!r}")
        if "Human clarification (authoritative):" in user_text:
            _require(user_text, HUMAN_REPLY, "resumed writer did not receive the exact human reply")
            return _json_content(
                {
                    "output": WRITER_FINAL,
                    "confidence": 0.98,
                    "handoff_question": None,
                    "unresolved_tool_failure": False,
                }
            )
        return _json_content(
            {
                "output": WRITER_DRAFT,
                "confidence": 0.35,
                "handoff_question": HANDOFF_QUESTION,
                "unresolved_tool_failure": False,
            }
        )

    def _synthesize(self, user_text: str) -> str:
        if FOLLOWUP_TASK_MARKER not in user_text:
            return _json_content({"answer": AUDIENCE_ANSWER})
        _require(user_text, "Human clarification:", "synthesis ran without a human clarification")
        _require(user_text, HUMAN_REPLY, "synthesis did not receive the exact human reply")
        return _json_content({"answer": FINAL_ANSWER})


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "E2EOpenAIStub/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        return

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _error(self, status: int, message: str) -> None:
        self._send(
            status,
            {
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "stub_error",
                }
            },
        )

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        if self.path.split("?", 1)[0].rstrip("/") == "/healthz":
            self._send(200, {"ok": True})
        else:
            self._error(404, "not found")

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        if self.path.split("?", 1)[0] != "/v1/chat/completions":
            self._error(404, "not found")
            return
        if self.headers.get("Authorization") != f"Bearer {STUB_API_KEY}":
            self._error(401, "missing or wrong bearer token")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, OSError) as exc:
            self._error(400, f"invalid JSON request: {exc}")
            return
        script: ScriptedChat = self.server.script  # type: ignore[attr-defined]
        try:
            payload = script.response(body)
        except StubScriptError as exc:
            self._error(500, str(exc))
            return
        except Exception as exc:  # make stub failures visible through the API logs
            script.record_error(f"{type(exc).__name__}: {exc}")
            self._error(500, f"{type(exc).__name__}: {exc}")
            return
        self._send(200, payload)


class StubServer:
    """Runs the stub on an ephemeral localhost port in a background thread."""

    def __init__(self) -> None:
        self.script = ScriptedChat()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.daemon_threads = True
        self._httpd.script = self.script  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._started = False

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def errors(self) -> list[str]:
        with self.script._lock:  # noqa: SLF001 - local test helper
            return list(self.script.errors)

    @property
    def request_count(self) -> int:
        with self.script._lock:  # noqa: SLF001 - local test helper
            return self.script.request_count

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self) -> None:
        if not self._started:
            self._thread.start()
            self._started = True

    def stop(self) -> None:
        if self._started:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._thread.join(timeout=5)
            self._started = False
