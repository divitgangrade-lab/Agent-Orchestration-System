"""End-to-end chat handoff check against real services.

This runner is separate from the fast pytest suite. It expects PostgreSQL, Redis and
ChromaDB to be reachable (normally from ``docker compose up -d``) and starts these
real processes itself:

- a local OpenAI-compatible stub server (no API keys or internet calls),
- the FastAPI app with uvicorn,
- a Celery worker on the real Redis broker and PostgreSQL checkpointer.

The real chat client then runs two turns: memory is written, read by the second run,
the researcher calls the calculator, the writer pauses on a handoff, and the reply
resumes the checkpoint to completion.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
import psycopg
import redis

from app.config import Settings
from app.surfaces.client import ApiClient, ApiError
from e2e.openai_stub import (
    AUDIENCE_ANSWER,
    FINAL_ANSWER,
    HANDOFF_QUESTION,
    HUMAN_REPLY,
    STUB_API_KEY,
    StubServer,
)

PRIOR_TASK = (ROOT / "examples/prior_memory_task.txt").read_text(encoding="utf-8").strip()
MAIN_TASK = (ROOT / "examples/task.txt").read_text(encoding="utf-8").strip()
COLLECTION_PREFIX = "e2e_chat_handoff_"
API_START_TIMEOUT = 30.0
WORKER_START_TIMEOUT = 30.0
CHAT_TIMEOUT = 120.0
RUN_ID_PATTERN = re.compile(
    r"\[run\] ([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}) queued asynchronously"
)


class E2EError(RuntimeError):
    pass


def _check_postgres(dsn: str) -> None:
    with psycopg.connect(dsn, connect_timeout=3) as conn:
        row = conn.execute("SELECT 1").fetchone()
        if not row or row[0] != 1:
            raise RuntimeError("SELECT 1 returned no usable row")


def _check_redis(url: str) -> None:
    client = redis.Redis.from_url(url, socket_connect_timeout=3, socket_timeout=3)
    try:
        if not client.ping():
            raise RuntimeError("PING returned false")
    finally:
        client.close()


def _check_chroma(host: str, port: int) -> None:
    response = httpx.get(f"http://{host}:{port}/api/v2/heartbeat", timeout=3.0)
    response.raise_for_status()


def preflight(settings: Settings) -> None:
    checks = (
        ("PostgreSQL", lambda: _check_postgres(settings.database_url)),
        ("Redis", lambda: _check_redis(settings.redis_url)),
        ("ChromaDB", lambda: _check_chroma(settings.chroma_host, settings.chroma_port)),
    )
    for name, check in checks:
        try:
            check()
        except Exception as exc:
            raise E2EError(
                f"{name} is not reachable with the current settings: {type(exc).__name__}: {exc}. "
                "Start the services with 'docker compose up -d --wait' and check .env."
            ) from exc


def _build_env(
    settings: Settings,
    *,
    stub_base_url: str,
    collection: str,
    api_token: str,
) -> dict[str, str]:
    env = os.environ.copy()
    agent_config = Path(settings.agent_config_path)
    if not agent_config.is_absolute():
        agent_config = ROOT / agent_config
    pythonpath = env.get("PYTHONPATH", "")
    env.update(
        {
            "PYTHONPATH": str(ROOT) + (os.pathsep + pythonpath if pythonpath else ""),
            "PYTHONUNBUFFERED": "1",
            "DATABASE_URL": settings.database_url,
            "REDIS_URL": settings.redis_url,
            "CHROMA_HOST": settings.chroma_host,
            "CHROMA_PORT": str(settings.chroma_port),
            "CHROMA_COLLECTION": collection,
            "OPENAI_API_KEY": STUB_API_KEY,
            "OPENAI_BASE_URL": stub_base_url,
            # Never fall through to a real Anthropic key from the caller's environment.
            "ANTHROPIC_API_KEY": "",
            "API_AUTH_TOKEN": api_token,
            "AGENT_CONFIG_PATH": str(agent_config),
            "LOG_LEVEL": "INFO",
            "LLM_TIMEOUT_SECONDS": "20",
            "LLM_MAX_RETRIES": "0",
            "LLM_RETRY_BACKOFF_SECONDS": "0",
            "CELERY_MAX_RETRIES": "2",
            "CELERY_RETRY_BACKOFF_SECONDS": "1",
            "CHAT_LONG_POLL_SECONDS": "5",
        }
    )
    return env


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _tail(path: Path, line_count: int = 60) -> str:
    if not path.exists():
        return "(no log file)"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-line_count:]) if lines else "(log is empty)"


def _start_process(
    command: list[str], env: dict[str, str], log_path: Path, log_file: object
) -> subprocess.Popen[str]:
    return subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _stop_process(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _wait_for_api(
    proc: subprocess.Popen[str], base_url: str, log_path: Path, timeout: float = API_START_TIMEOUT
) -> None:
    deadline = time.monotonic() + timeout
    last_error = "no response yet"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise E2EError(f"API process exited early with code {proc.returncode}:\n{_tail(log_path)}")
        try:
            response = httpx.get(f"{base_url}/healthz", timeout=1.0)
            if response.status_code == 200:
                return
            last_error = f"HTTP {response.status_code}"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(0.25)
    raise E2EError(
        f"API did not become healthy within {timeout:.0f}s ({last_error}):\n{_tail(log_path)}"
    )


def _wait_for_worker(
    proc: subprocess.Popen[str],
    log_path: Path,
    timeout: float = WORKER_START_TIMEOUT,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise E2EError(
                f"Celery worker exited early with code {proc.returncode}:\n{_tail(log_path)}"
            )
        text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        if "ready." in text:
            return
        time.sleep(0.25)
    raise E2EError(f"Celery worker was not ready within {timeout:.0f}s:\n{_tail(log_path)}")


def _check_run_details(
    client: ApiClient,
    run_ids: list[str],
    *,
    reply: str,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    first = client.get_run(run_ids[0])
    second = client.get_run(run_ids[1])

    if first.get("status") != "completed":
        raise E2EError(f"first run did not complete: {first.get('status')} ({first.get('error')})")
    if first.get("final_answer") != AUDIENCE_ANSWER:
        raise E2EError(f"first run returned an unexpected answer: {first.get('final_answer')!r}")

    if second.get("status") != "completed":
        raise E2EError(f"second run did not complete: {second.get('status')} ({second.get('error')})")
    if second.get("final_answer") != FINAL_ANSWER:
        raise E2EError(f"second run returned an unexpected answer: {second.get('final_answer')!r}")

    handoffs = second.get("handoffs") or []
    if not isinstance(handoffs, list) or len(handoffs) != 1:
        raise E2EError(f"expected exactly one handoff on the second run, got {handoffs!r}")
    handoff = handoffs[0]
    if not isinstance(handoff, dict):
        raise E2EError("handoff has an unexpected shape")
    expected_handoff = {
        "status": "answered",
        "specialist": "writer",
        "reason": "explicit_question",
        "question": HANDOFF_QUESTION,
        "response": reply,
    }
    for key, expected in expected_handoff.items():
        if handoff.get(key) != expected:
            raise E2EError(
                f"handoff field {key!r} is {handoff.get(key)!r}, expected {expected!r}"
            )

    outputs = second.get("outputs") or []
    if not isinstance(outputs, list):
        raise E2EError("run outputs have an unexpected shape")
    writer_attempts = sorted(
        int(output.get("attempt", 0))
        for output in outputs
        if isinstance(output, dict) and output.get("specialist") == "writer"
    )
    if writer_attempts != [1, 2]:
        raise E2EError(f"expected writer attempts [1, 2], got {writer_attempts}")

    tool_calls = [
        call
        for output in outputs
        if isinstance(output, dict) and output.get("specialist") == "researcher"
        for call in (output.get("tool_calls") or [])
        if isinstance(call, dict)
    ]
    calculator_calls = [call for call in tool_calls if call.get("name") == "calculator"]
    if not calculator_calls:
        raise E2EError(f"researcher did not call calculator; tool calls: {tool_calls!r}")
    calculator = calculator_calls[0]
    calc_output = calculator.get("output")
    if (
        not calculator.get("ok")
        or not isinstance(calc_output, dict)
        or float(calc_output.get("result", 0)) != 20.0
    ):
        raise E2EError(f"calculator call did not succeed with 20.0: {calculator!r}")

    trace = client.trace(str(second["id"]))
    events = [str(item.get("event")) for item in trace if isinstance(item, dict)]
    required = [
        "run_submitted",
        "run_started",
        "memory_retrieved",
        "plan_created",
        "tool_call",
        "handoff_requested",
        "chat_handoff_queued",
        "handoff_answered",
        "run_resumed",
        "handoff_resolved",
        "run_completed",
    ]
    missing = [event for event in required if event not in events]
    if missing:
        raise E2EError(f"audit trace is missing events: {missing}; saw {events}")
    handoff_order = [
        "handoff_requested",
        "chat_handoff_queued",
        "handoff_answered",
        "run_resumed",
        "handoff_resolved",
        "run_completed",
    ]
    positions = [events.index(event) for event in handoff_order]
    if positions != sorted(positions):
        raise E2EError(f"handoff audit events are out of order: {events}")
    memory_events = [
        item
        for item in trace
        if isinstance(item, dict)
        and item.get("event") == "memory_retrieved"
        and int((item.get("data") or {}).get("count", 0)) >= 1
    ]
    if not memory_events:
        raise E2EError(f"second run did not retrieve prior memory; audit trace: {trace!r}")

    return first, second, handoff


def run_check() -> int:
    run_suffix = uuid.uuid4().hex[:12]
    token = f"e2e-token-{run_suffix}"
    settings = Settings(_env_file=ROOT / ".env", api_auth_token=token)
    user_id = f"e2e-user-{run_suffix}"
    conversation_id = f"e2e-conversation-{run_suffix}"
    collection = f"{COLLECTION_PREFIX}{run_suffix}"
    logs_dir = Path(tempfile.mkdtemp(prefix="agent-e2e-"))
    api_log = logs_dir / "api.log"
    worker_log = logs_dir / "worker.log"
    api_file = None
    worker_file = None
    api_proc: subprocess.Popen[str] | None = None
    worker_proc: subprocess.Popen[str] | None = None
    stub: StubServer | None = None
    passed = False

    try:
        preflight(settings)
        stub = StubServer()
        stub.start()

        api_port = _free_port()
        base_url = f"http://127.0.0.1:{api_port}"
        env = _build_env(
            settings, stub_base_url=stub.base_url, collection=collection, api_token=token
        )

        api_file = api_log.open("w", encoding="utf-8")
        api_proc = _start_process(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.api:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(api_port),
                "--log-level",
                "warning",
            ],
            env,
            api_log,
            api_file,
        )
        worker_file = worker_log.open("w", encoding="utf-8")
        worker_proc = _start_process(
            [
                sys.executable,
                "-m",
                "celery",
                "-A",
                "app.celery_app:celery_app",
                "worker",
                "--loglevel=INFO",
                "--pool=solo",
                "--concurrency=1",
                "-Q",
                "agent_runs",
                "--without-gossip",
                "--without-mingle",
                "--without-heartbeat",
            ],
            env,
            worker_log,
            worker_file,
        )
        _wait_for_api(api_proc, base_url, api_log)
        _wait_for_worker(worker_proc, worker_log)

        chat_command = [
            sys.executable,
            "-m",
            "app.surfaces.chat",
            "--api-url",
            base_url,
            "--token",
            token,
            "--user-id",
            user_id,
            "--conversation-id",
            conversation_id,
            "--long-poll",
            "5",
        ]
        chat_input = f"{PRIOR_TASK}\n{MAIN_TASK}\n{HUMAN_REPLY}\n"
        chat = subprocess.run(
            chat_command,
            cwd=ROOT,
            env=env,
            input=chat_input,
            capture_output=True,
            text=True,
            timeout=CHAT_TIMEOUT,
        )
        print(chat.stdout, end="" if chat.stdout.endswith("\n") else "\n")
        if chat.stderr.strip():
            print("--- chat stderr ---\n" + chat.stderr.strip(), file=sys.stderr)
        if chat.returncode != 0:
            raise E2EError(f"chat client exited with code {chat.returncode}")

        run_ids = RUN_ID_PATTERN.findall(chat.stdout)
        if len(run_ids) != 2:
            raise E2EError(
                f"expected two chat runs (memory turn and handoff turn), got {len(run_ids)}: {run_ids}"
            )
        if "[handoff] writer needs your input (question for you)" not in chat.stdout:
            raise E2EError("chat output did not show the writer handoff prompt")
        if f"Question: {HANDOFF_QUESTION}" not in chat.stdout:
            raise E2EError("chat output did not show the expected handoff question")
        if AUDIENCE_ANSWER not in chat.stdout:
            raise E2EError("chat output did not show the first answer (memory seed)")
        if FINAL_ANSWER not in chat.stdout:
            raise E2EError("chat output did not show the final resumed answer")

        client = ApiClient(base_url, token)
        try:
            first, second, handoff = _check_run_details(client, run_ids, reply=HUMAN_REPLY)
        except ApiError as exc:
            raise E2EError(f"API verification failed: {exc}") from exc
        finally:
            client.close()

        if stub.errors:
            raise E2EError("stub script errors: " + " | ".join(stub.errors))
        if stub.request_count < 9:
            raise E2EError(f"stub received only {stub.request_count} model calls; flow looks incomplete")

        print()
        print("PASS e2e chat handoff")
        print(f"  memory run: {first['id']} -> {str(first['final_answer'])[:60]}...")
        print(f"  handoff run: {second['id']}")
        print(f"  handoff: {handoff['id']} answered by the chat client; resumed and completed")
        print("  tool: calculator(50 * 0.40) returned 20.0")
        passed = True
        return 0
    except Exception as exc:
        print(f"FAIL e2e chat handoff: {type(exc).__name__}: {exc}", file=sys.stderr)
        if stub is not None and stub.errors:
            print("Stub script errors: " + " | ".join(stub.errors), file=sys.stderr)
        if api_log.exists():
            print("--- API log tail ---\n" + _tail(api_log), file=sys.stderr)
        if worker_log.exists():
            print("--- worker log tail ---\n" + _tail(worker_log), file=sys.stderr)
        print(f"Logs kept in: {logs_dir}", file=sys.stderr)
        return 1
    finally:
        _stop_process(worker_proc)
        _stop_process(api_proc)
        if api_file is not None:
            api_file.close()
        if worker_file is not None:
            worker_file.close()
        if stub is not None:
            stub.stop()
        if passed:
            shutil.rmtree(logs_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(run_check())
