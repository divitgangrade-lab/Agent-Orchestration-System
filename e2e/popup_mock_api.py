"""Mock API and static file server for the popup browser test.

Serves the real files from ``extension/`` plus a small stateful fake of the
orchestration API. It needs no PostgreSQL, Redis, ChromaDB, or extension APIs.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_DIR = ROOT / "extension"

TOKEN = "test-token"
HANDOFF_QUESTION = "What is the refund window for annual plans?"
FINAL_ANSWER = (
    "Launch note: our analytics add-on costs $20.00 per month for 50 users. "
    "Annual plans can be refunded within 14 days of purchase. Written for operations leads."
)
FAILED_ERROR = "The mock provider failed this run."
DIRECT_ANSWER = "Direct answer without a handoff."
DRAFT = "Draft: analytics costs $20.00 per month for 50 users. The refund window still needs confirmation."

# Timeline in seconds. The popup polls at 250 ms after submit, then 900/1400 ms,
# so these phases produce visible queued/running states before the handoff.
QUEUED_SECONDS = 0.3
HANDOFF_SECONDS = 0.8
RESUME_SECONDS = 0.4

STATIC_FILES = {
    "/": ("popup.html", "text/html; charset=utf-8"),
    "/popup.html": ("popup.html", "text/html; charset=utf-8"),
    "/popup.css": ("popup.css", "text/css; charset=utf-8"),
    "/popup.js": ("popup.js", "application/javascript; charset=utf-8"),
}


def _now() -> float:
    return time.time()


class PopupMockServer:
    """Ephemeral localhost server used by ``popup_browser.py``."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.runs: dict[str, dict[str, Any]] = {}
        self.handoffs: dict[str, dict[str, Any]] = {}
        self.run_gets = 0
        self.requests: list[tuple[str, str, int]] = []
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.daemon_threads = True
        self._httpd.mock = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._started = False

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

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

    def record_request(self, method: str, path: str, status: int) -> None:
        with self.lock:
            self.requests.append((method, path, status))

    def _make_handoff(self, run: dict[str, Any]) -> dict[str, Any]:
        task = run["task"]
        long = "long" in task.lower()
        question = HANDOFF_QUESTION
        if long:
            question = (
                "Before I write the final note, please confirm the refund window for annual plans, "
                "the exact wording required for exceptions on enterprise contracts, and whether "
                "partners should follow the same policy in their own materials. "
            ) * 3
            question = question.strip()
        context: dict[str, Any] = {
            "task": task,
            "subtask": (
                "Write a launch note of about 70 words for operations leads. Include the projected "
                "monthly cost and the refund window for annual plans."
            ),
            "draft_output": DRAFT,
            "memory": [
                "Task: Remember this for the next note. Final answer: operations leads prefer "
                "short, practical notes with concrete numbers."
            ],
            "previous_results": [
                {
                    "specialist": "researcher",
                    "output": "Projected monthly cost for 50 users at $0.40 per user is $20.00.",
                }
            ],
            "tool_calls": [
                {
                    "name": "calculator",
                    "ok": True,
                    "arguments": {"expression": "50 * 0.40"},
                    "output": {"result": 20.0},
                }
            ],
        }
        if long:
            context["draft_output"] = "Draft: " + (
                "analytics costs $20.00 per month for 50 users; the refund window still needs confirmation. "
                * 8
            ).strip()
            context["memory"] = context["memory"] * 4
        return {
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"mock-handoff:{run['id']}")),
            "run_id": run["id"],
            "subtask_id": "s2",
            "specialist": "writer",
            "question": question,
            "reason": "explicit_question",
            "confidence": 0.35,
            "context": context,
            "status": "pending",
            "response": None,
            "created_at": _now(),
            "answered_at": None,
        }

    def create_run(self, task: str, user_id: str) -> dict[str, Any]:
        lower = task.lower()
        kind = "handoff"
        if lower.startswith("fail"):
            kind = "fail"
        elif lower.startswith("complete") or lower.startswith("no handoff"):
            kind = "complete"
        run_id = str(uuid.uuid4())
        run: dict[str, Any] = {
            "id": run_id,
            "task": task,
            "user_id": user_id,
            "kind": kind,
            "created_at": _now(),
            "resumed_at": None,
            "handoff": None,
        }
        with self.lock:
            if kind == "handoff":
                handoff = self._make_handoff(run)
                run["handoff"] = handoff
                self.handoffs[handoff["id"]] = handoff
            self.runs[run_id] = run
        return run

    def run_view(self, run_id: str) -> dict[str, Any] | None:
        with self.lock:
            run = self.runs.get(run_id)
            if run is None:
                return None
            t = _now()
            elapsed = t - run["created_at"]
            kind = run["kind"]
            handoff = run.get("handoff")
            view: dict[str, Any] = {
                "id": run["id"],
                "status": "queued",
                "task": run["task"],
                "user_id": run["user_id"],
                "channel": "extension",
                "conversation_id": None,
                "memory_scope": "user",
                "memory_key": None,
                "final_answer": None,
                "error": None,
                "created_at": run["created_at"],
                "updated_at": t,
                "completed_at": None,
                "handoffs": [],
                "outputs": [],
            }
            if kind == "fail":
                if elapsed < 0.5:
                    view["status"] = "running"
                else:
                    view["status"] = "failed"
                    view["error"] = FAILED_ERROR
                return view
            if kind == "complete":
                if elapsed < 0.5:
                    view["status"] = "running"
                else:
                    view["status"] = "completed"
                    view["final_answer"] = DIRECT_ANSWER
                    view["completed_at"] = t
                return view
            if run.get("resumed_at") is not None:
                since = t - run["resumed_at"]
                if since < RESUME_SECONDS:
                    view["status"] = "running"
                else:
                    view["status"] = "completed"
                    view["final_answer"] = FINAL_ANSWER
                    view["completed_at"] = t
                if handoff:
                    answered = dict(handoff)
                    answered["status"] = "answered"
                    view["handoffs"] = [answered]
                return view
            if elapsed < QUEUED_SECONDS:
                view["status"] = "queued"
            elif elapsed < HANDOFF_SECONDS:
                view["status"] = "running"
            else:
                view["status"] = "waiting_human"
                if handoff:
                    view["handoffs"] = [dict(handoff)]
            return view

    def respond(self, handoff_id: str, response: str) -> tuple[int, dict[str, Any]]:
        with self.lock:
            handoff = self.handoffs.get(handoff_id)
            if handoff is None:
                return 404, {"detail": "Handoff not found"}
            if not response:
                return 422, {"detail": "response is required"}
            if handoff["status"] == "answered":
                return 409, {"detail": "Handoff already answered"}
            run = self.runs[handoff["run_id"]]
            handoff["status"] = "answered"
            handoff["response"] = response
            handoff["answered_at"] = _now()
            run["resumed_at"] = _now()
            return 202, {
                "handoff_id": handoff_id,
                "run_id": run["id"],
                "status": "answered",
            }


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "PopupMockAPI/1.0"

    @property
    def mock(self) -> PopupMockServer:
        return self.server.mock  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        return

    def _send(self, status: int, payload: Any, content_type: str = "application/json") -> None:
        if isinstance(payload, (dict, list)):
            raw = json.dumps(payload).encode("utf-8")
        elif isinstance(payload, bytes):
            raw = payload
        else:
            raw = str(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        if raw:
            self.wfile.write(raw)
        path = urlparse(self.path).path
        if not path.startswith(("/popup", "/favicon")) and path != "/":
            self.mock.record_request(self.command, path, status)

    def _error(self, status: int, detail: str) -> None:
        self._send(status, {"detail": detail})

    def _authorized(self) -> bool:
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            self._error(401, "Invalid or missing bearer token")
            return False
        return True

    def _json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, OSError):
            return {}
        return body if isinstance(body, dict) else {}

    def do_OPTIONS(self) -> None:  # noqa: N802 - stdlib naming
        self._send(204, b"")

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        path = urlparse(self.path).path
        if path == "/healthz":
            self._send(200, {"status": "ok"})
            return
        if path in STATIC_FILES:
            filename, content_type = STATIC_FILES[path]
            file_path = EXTENSION_DIR / filename
            if not file_path.is_file():
                self._error(404, "not found")
                return
            self._send(200, file_path.read_bytes(), content_type)
            return
        if path == "/favicon.ico":
            self._send(204, b"")
            return
        if path.startswith("/v1/runs/"):
            with self.mock.lock:
                self.mock.run_gets += 1
            if not self._authorized():
                return
            run_id = path.split("/")[3]
            view = self.mock.run_view(run_id)
            if view is None:
                self._error(404, "Run not found")
                return
            self._send(200, view)
            return
        self._error(404, "Not found")

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        path = urlparse(self.path).path
        # Always consume the body first so HTTP/1.1 keep-alive connections stay
        # in sync when auth fails before the endpoint handles the request.
        body = self._json_body()
        if path == "/v1/runs":
            if not self._authorized():
                return
            task = str(body.get("task") or "").strip()
            if not task:
                self._error(422, "task is required")
                return
            run = self.mock.create_run(task, str(body.get("user_id") or "extension-user"))
            self._send(202, {"run_id": run["id"], "status": "queued"})
            return
        if path.startswith("/v1/handoffs/") and path.endswith("/respond"):
            if not self._authorized():
                return
            handoff_id = path.split("/")[3]
            status, payload = self.mock.respond(handoff_id, str(body.get("response") or "").strip())
            self._send(status, payload)
            return
        self._error(404, "Not found")
