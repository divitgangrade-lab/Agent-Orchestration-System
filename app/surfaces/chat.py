"""Chat adapter: submit a run, receive queued handoffs as messages, answer, and show the result."""

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from typing import Any, Callable, Sequence

from app.surfaces.client import ApiClient, ApiError, default_api_token, default_api_url

REASON_LABELS = {
    "low_confidence": "low confidence",
    "explicit_question": "question for you",
    "unresolved_tool_failure": "a tool failed",
    "malformed_output": "invalid model output",
}


def _read(prompt: str) -> str | None:
    try:
        return input(prompt)
    except EOFError:
        return None


def _show_handoff(handoff: dict[str, Any]) -> None:
    label = REASON_LABELS.get(handoff.get("reason", ""), handoff.get("reason", "needs input"))
    print(f"\n[handoff] {handoff['specialist']} needs your input ({label})")
    print(f"Question: {handoff['question']}")
    draft = (handoff.get("context") or {}).get("draft_output")
    if draft:
        print(f"Draft:\n{draft}")
    print()


def drive_run(
    client: ApiClient,
    *,
    run_id: str,
    conversation_id: str,
    long_poll_seconds: int,
    read_fn: Callable[[str], str | None] = _read,
    print_fn: Callable[[str], None] = print,
) -> None:
    last_status: str | None = None
    seen_handoffs: set[str] = set()

    while True:
        run = client.get_run(run_id)
        status = run["status"]
        if status == "waiting_human":
            pending_in_run = [h for h in run.get("handoffs", []) if h["status"] == "pending"]
            if not pending_in_run:
                # The human reply is persisted; a worker is picking it up. Do not print a
                # misleading second waiting_human status during this short transition.
                last_status = "running"
                time.sleep(0.4)
                continue

        if status != last_status:
            print_fn(f"[status] {status}")
            last_status = status

        if status == "completed":
            print_fn(f"\nAgent> {run.get('final_answer') or ''}\n")
            return
        if status == "failed":
            print_fn(f"\n[run failed] {run.get('error') or 'unknown error'}\n")
            return
        if status == "queued" or status == "running":
            time.sleep(0.5)
            continue

        if status == "waiting_human":
            handoff = client.next_chat_handoff(conversation_id, long_poll_seconds)
            if handoff is None:
                # The transient queue may be empty after a lost notification or restart.
                pending_in_run = [
                    h for h in client.get_run(run_id).get("handoffs", []) if h["status"] == "pending"
                ]
                if not pending_in_run:
                    continue
                handoff = pending_in_run[0]
            if handoff.get("run_id") != run_id or handoff["id"] in seen_handoffs:
                if handoff.get("run_id") != run_id:
                    # Single run per chat turn; another notification stays answerable in batch/CLI.
                    time.sleep(0.5)
                    continue
                continue
            fresh = client.get_handoff(handoff["id"])
            if fresh["status"] != "pending":
                seen_handoffs.add(handoff["id"])
                last_status = None
                continue
            seen_handoffs.add(handoff["id"])
            _show_handoff(fresh)
            reply = read_fn("You (handoff)> ")
            if reply is None:
                print_fn("[chat] input closed before the handoff was answered; the run stays paused.")
                return
            if not reply.strip():
                print_fn("[chat] empty reply ignored; the run stays paused.")
                continue
            accepted = client.respond_handoff(handoff["id"], reply.strip())
            print_fn(f"[handoff] answered; run {accepted['run_id']} is resuming.")
            last_status = None
            continue

        time.sleep(0.5)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chat with the multi-agent system.")
    parser.add_argument("--api-url", default=default_api_url())
    parser.add_argument("--token", default=default_api_token())
    parser.add_argument("--user-id", default=os.getenv("AGENT_USER_ID", "chat-user"))
    parser.add_argument("--conversation-id", default=None)
    parser.add_argument("--memory-scope", default="user", choices=["user", "task"])
    parser.add_argument("--memory-key", default=None)
    parser.add_argument("--long-poll", type=int, default=20)
    args = parser.parse_args(argv)

    conversation_id = args.conversation_id or f"chat-{uuid.uuid4().hex[:12]}"
    client = ApiClient(args.api_url, args.token)
    print(f"Conversation {conversation_id}. Type /quit to leave; handoffs pause until you answer.\n")
    try:
        while True:
            task = _read("You> ")
            if task is None:
                break
            task = task.strip()
            if not task:
                continue
            if task in {"/quit", "/exit"}:
                break
            try:
                submitted = client.submit_task(
                    task=task,
                    user_id=args.user_id,
                    channel="chat",
                    conversation_id=conversation_id,
                    memory_scope=args.memory_scope,
                    memory_key=args.memory_key,
                )
            except ApiError as exc:
                print(f"[submit failed] {exc}")
                continue
            print(f"[run] {submitted['run_id']} queued asynchronously")
            try:
                drive_run(
                    client,
                    run_id=submitted["run_id"],
                    conversation_id=conversation_id,
                    long_poll_seconds=args.long_poll,
                )
            except ApiError as exc:
                print(f"[chat error] {exc}. The run is still stored; inspect it by run ID.")
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        raise SystemExit(130)
