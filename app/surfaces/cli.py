"""Internal team CLI: submit, inspect, answer handoffs, and trace runs through the HTTP API."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Sequence

from app.surfaces.client import ApiClient, ApiError, default_api_token, default_api_url


def _common_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--api-url", default=default_api_url())
    common.add_argument("--token", default=default_api_token())
    return common


def _client(args: argparse.Namespace) -> ApiClient:
    return ApiClient(args.api_url, args.token)


def _print_pending(run: dict[str, Any]) -> None:
    pending = [h for h in run.get("handoffs", []) if h["status"] == "pending"]
    if pending:
        print("Pending handoffs:")
        for handoff in pending:
            print(
                f"  {handoff['id']}  [{handoff['specialist']}]  {handoff['question']}"
            )


def print_run(run: dict[str, Any], *, verbose: bool = False) -> None:
    print(f"run:       {run['id']}")
    print(f"status:    {run['status']}")
    print(f"channel:   {run['channel']}")
    print(f"user:      {run['user_id']}")
    print(f"task:      {run['task']}")
    if run.get("final_answer"):
        print(f"\nfinal answer:\n{run['final_answer']}")
    if run.get("error"):
        print(f"\nerror:\n{run['error']}")
    _print_pending(run)
    if verbose:
        handoffs = run.get("handoffs", [])
        if handoffs:
            print("\nhandoffs:")
            for handoff in handoffs:
                print(
                    f"  {handoff['id']}  {handoff['status']}  {handoff['specialist']}  "
                    f"confidence={handoff['confidence']}  reason={handoff['reason']}"
                )
                if handoff.get("response"):
                    print(f"    response: {handoff['response']}")
        outputs = run.get("outputs", [])
        if outputs:
            print("\nagent outputs:")
            for output in outputs:
                print(
                    f"  {output['subtask_id']}  {output['specialist']}  attempt={output['attempt']}  "
                    f"confidence={output['confidence']}  tools={len(output['tool_calls'])}"
                )


def wait_for_change(client: ApiClient, run_id: str, interval: float = 1.0) -> dict[str, Any]:
    last_status: str | None = None
    while True:
        run = client.get_run(run_id)
        if run["status"] != last_status:
            print(f"status: {run['status']}")
            last_status = run["status"]
        if run["status"] in {"completed", "failed", "waiting_human"}:
            return run
        time.sleep(interval)


def cmd_submit(args: argparse.Namespace) -> int:
    client = _client(args)
    try:
        result = client.submit_task(
            task=" ".join(args.task),
            user_id=args.user_id,
            channel=args.channel,
            memory_scope=args.memory_scope,
            memory_key=args.memory_key,
        )
        print(f"run:       {result['run_id']}")
        print(f"status:    {result['status']}")
        if args.wait:
            run = wait_for_change(client, result["run_id"])
            print_run(run, verbose=True)
    finally:
        client.close()
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    client = _client(args)
    try:
        print_run(client.get_run(args.run_id), verbose=True)
    finally:
        client.close()
    return 0


def cmd_handoffs(args: argparse.Namespace) -> int:
    client = _client(args)
    try:
        handoffs = client.list_handoffs(status=args.status, run_id=args.run_id)
        if not handoffs:
            print("No handoffs.")
            return 0
        for handoff in handoffs:
            print(
                f"{handoff['id']}  {handoff['status']:<8}  {handoff['specialist']:<10}  "
                f"run={handoff['run_id']}  reason={handoff['reason']}"
            )
            print(f"  {handoff['question']}")
    finally:
        client.close()
    return 0


def cmd_show_handoff(args: argparse.Namespace) -> int:
    client = _client(args)
    try:
        handoff = client.get_handoff(args.handoff_id)
        print(f"handoff:    {handoff['id']}")
        print(f"run:        {handoff['run_id']}")
        print(f"status:     {handoff['status']}")
        print(f"specialist: {handoff['specialist']}  ({handoff['reason']}, confidence={handoff['confidence']})")
        print(f"question:   {handoff['question']}")
        if handoff.get("response"):
            print(f"response:   {handoff['response']}")
        print("\ncontext:")
        print(json.dumps(handoff["context"], indent=2, default=str))
    finally:
        client.close()
    return 0


def cmd_respond(args: argparse.Namespace) -> int:
    client = _client(args)
    try:
        handoff = client.respond_handoff(args.handoff_id, " ".join(args.response))
        print(f"handoff {handoff['id']} answered; run {handoff['run_id']} queued to resume.")
        if args.wait:
            run = wait_for_change(client, handoff["run_id"])
            print_run(run, verbose=True)
    finally:
        client.close()
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    client = _client(args)
    try:
        for entry in client.trace(args.run_id):
            print(
                f"{entry['created_at']}  {entry['event']:<28}  {entry['actor']:<10}  "
                f"{json.dumps(entry['data'], default=str)}"
            )
    finally:
        client.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = _common_parser()
    parser = argparse.ArgumentParser(
        prog="agentctl", description="Internal CLI for the agent orchestration API."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    submit = sub.add_parser("submit", parents=[common], help="Submit a task")
    submit.add_argument("task", nargs="+", help="Task text")
    submit.add_argument("--user-id", default=os.getenv("AGENT_USER_ID", "cli-user"))
    submit.add_argument("--channel", default="cli", choices=["api", "cli", "extension"])
    submit.add_argument("--memory-scope", default="user", choices=["user", "task"])
    submit.add_argument("--memory-key", default=None)
    submit.add_argument("--wait", action="store_true", help="Wait for completion or a handoff")
    submit.set_defaults(func=cmd_submit)

    status_cmd = sub.add_parser("status", parents=[common], help="Show a run by ID")
    status_cmd.add_argument("run_id")
    status_cmd.set_defaults(func=cmd_status)

    handoffs = sub.add_parser("handoffs", parents=[common], help="List handoffs")
    handoffs.add_argument("--status", choices=["pending", "answered"], default=None)
    handoffs.add_argument("--run-id", default=None)
    handoffs.set_defaults(func=cmd_handoffs)

    show = sub.add_parser("show-handoff", parents=[common], help="Show handoff context")
    show.add_argument("handoff_id")
    show.set_defaults(func=cmd_show_handoff)

    respond = sub.add_parser("respond", parents=[common], help="Answer a handoff")
    respond.add_argument("handoff_id")
    respond.add_argument("response", nargs="+")
    respond.add_argument("--wait", action="store_true")
    respond.set_defaults(func=cmd_respond)

    trace = sub.add_parser("trace", parents=[common], help="Show the audit trail")
    trace.add_argument("run_id")
    trace.set_defaults(func=cmd_trace)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ApiError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
