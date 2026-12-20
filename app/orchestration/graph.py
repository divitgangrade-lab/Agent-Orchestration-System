"""LangGraph orchestration: supervisor, specialists, tools, memory and interrupt handoff."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents import all_specialists, get_specialist, specialist_names
from app.config import Settings
from app.errors import ConfigurationError, RunStateError
from app.llm import LLMClient, MalformedModelOutputError
from app.logging import log_event
from app.memory import scope_id_for
from app.orchestration.parsing import SpecialistAnswer, extract_json_object, parse_specialist_answer
from app.repository import PostgresRepository
from app.tools import ToolRegistry

logger = logging.getLogger("app.orchestration")


class OrchestrationState(TypedDict, total=False):
    run_id: str
    user_id: str
    task: str
    memory_scope: str
    memory_key: str | None
    memory_context: list[dict[str, Any]]
    plan: list[dict[str, Any]]
    results: list[dict[str, Any]]
    current_index: int
    review_rounds: int
    last_result: dict[str, Any] | None
    pending_handoff: dict[str, Any] | None
    human_reply: str | None
    final_answer: str | None


def _clip(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 20] + "\n...[truncated]..."


def _roster() -> str:
    lines = []
    for specialist in all_specialists():
        tools = ", ".join(specialist.tools) if specialist.tools else "none"
        lines.append(f"- {specialist.name}: {specialist.description} (tools: {tools})")
    return "\n".join(lines)


class Orchestrator:
    """Owns the graph nodes and their prompts. Dependencies are injected for tests."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm: LLMClient,
        memory: Any,
        repo: PostgresRepository,
        tools: ToolRegistry,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.memory = memory
        self.repo = repo
        self.tools = tools
        self._default_specialist = self._resolve_default_specialist()
        self._validate_tool_bindings()

    def _resolve_default_specialist(self) -> str:
        names = specialist_names()
        if not names:
            raise ConfigurationError("At least one specialist must be registered")
        if self.settings.default_specialist in names:
            return self.settings.default_specialist
        log_event(
            logger,
            "default_specialist_missing",
            level=logging.WARNING,
            error=f"default_specialist '{self.settings.default_specialist}' is not registered; using '{names[0]}'",
        )
        return names[0]

    def _validate_tool_bindings(self) -> None:
        for specialist in all_specialists():
            for tool_name in specialist.tools:
                try:
                    self.tools.get(tool_name)
                except KeyError as exc:
                    raise ConfigurationError(
                        f"Specialist '{specialist.name}' references unknown tool '{tool_name}'"
                    ) from exc

    # ------------------------------------------------------------------ graph
    def build(self, checkpointer: BaseCheckpointSaver) -> Any:
        builder = StateGraph(OrchestrationState)
        builder.add_node("retrieve_memory", self._retrieve_memory_node)
        builder.add_node("plan", self._plan_node)
        builder.add_node("specialist", self._specialist_node)
        builder.add_node("advance", self._advance_node)
        builder.add_node("handoff", self._handoff_node)
        builder.add_node("resolve_handoff", self._resolve_handoff_node)
        builder.add_node("review", self._review_node)
        builder.add_node("synthesize", self._synthesize_node)

        builder.add_edge(START, "retrieve_memory")
        builder.add_edge("retrieve_memory", "plan")
        builder.add_conditional_edges(
            "plan",
            self._next_step,
            {"specialist": "specialist", "review": "review"},
        )
        builder.add_conditional_edges(
            "specialist",
            self._after_specialist,
            {"handoff": "handoff", "advance": "advance"},
        )
        builder.add_edge("handoff", "resolve_handoff")
        builder.add_edge("resolve_handoff", "advance")
        builder.add_conditional_edges(
            "advance",
            self._next_step,
            {"specialist": "specialist", "review": "review"},
        )
        builder.add_conditional_edges(
            "review",
            self._after_review,
            {"specialist": "specialist", "synthesize": "synthesize"},
        )
        builder.add_edge("synthesize", END)
        return builder.compile(checkpointer=checkpointer)

    @staticmethod
    def _next_step(state: OrchestrationState) -> Literal["specialist", "review"]:
        if state.get("current_index", 0) < len(state.get("plan", [])):
            return "specialist"
        return "review"

    @staticmethod
    def _after_specialist(state: OrchestrationState) -> Literal["handoff", "advance"]:
        return "handoff" if state.get("pending_handoff") else "advance"

    @staticmethod
    def _after_review(state: OrchestrationState) -> Literal["specialist", "synthesize"]:
        if state.get("current_index", 0) < len(state.get("plan", [])):
            return "specialist"
        return "synthesize"

    # ------------------------------------------------------------------ memory
    def _retrieve_memory_node(self, state: OrchestrationState) -> dict[str, Any]:
        run_id = state["run_id"]
        scope = state.get("memory_scope", "user")
        scope_id = scope_id_for(state["user_id"], scope, state.get("memory_key"))
        try:
            items = self.memory.retrieve(
                query=state["task"],
                user_id=state["user_id"],
                scope=scope,
                scope_id=scope_id,
                k=self.settings.memory_top_k,
            )
            context = [
                {
                    "text": item.text,
                    "run_id": item.metadata.get("run_id"),
                    "distance": item.distance,
                }
                for item in items
            ]
            self.repo.add_audit(run_id, "memory_retrieved", data={"count": len(context)})
            log_event(logger, "memory_retrieved", run_id=run_id, count=len(context))
        except Exception as exc:
            context = []
            self.repo.add_audit(
                run_id,
                "memory_retrieval_failed",
                data={"error": f"{type(exc).__name__}: {exc}"},
            )
            log_event(
                logger,
                "memory_retrieval_failed",
                level=logging.WARNING,
                run_id=run_id,
                error=f"{type(exc).__name__}: {exc}",
            )
        return {"memory_context": context}

    # ------------------------------------------------------------------ supervisor
    def _call_supervisor_json(
        self,
        *,
        run_id: str,
        event: str,
        system: str,
        user: str,
        repair: str,
        max_tokens: int = 1800,
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        for attempt in (1, 2):
            response = self.llm.complete(
                agent="supervisor", messages=messages, tools=None, max_tokens=max_tokens
            )
            obj = extract_json_object(response.content)
            if obj is not None:
                return obj
            log_event(
                logger,
                "supervisor_invalid_json",
                level=logging.WARNING,
                run_id=run_id,
                agent="supervisor",
                attempt=attempt,
                error=_clip(response.content or "", 300),
            )
            if attempt == 1:
                messages.append({"role": "assistant", "content": response.content or "{}"})
                messages.append({"role": "user", "content": repair})
        raise MalformedModelOutputError(
            f"Supervisor returned invalid JSON for {event} after one repair attempt"
        )

    def _plan_node(self, state: OrchestrationState) -> dict[str, Any]:
        run_id = state["run_id"]
        log_event(logger, "supervisor_plan_started", run_id=run_id, agent="supervisor")
        system = (
            "You are the supervisor of a multi-agent system. Decompose the user's task into "
            "the smallest useful set of subtasks. Route each subtask to exactly one specialist.\n\n"
            f"Specialist roster:\n{_roster()}\n\n"
            "Rules:\n"
            f"- Use between 1 and {self.settings.max_subtasks_per_plan} subtasks.\n"
            "- Pick the specialist whose description best matches the work.\n"
            "- Do not add an aggregation or review subtask; you synthesize the final answer.\n"
            "- Make each subtask self-contained and state the output it should produce.\n"
            "- Do not ask the user questions here. Specialists request human help when unsure.\n\n"
            "Return only one JSON object:\n"
            '{"subtasks":[{"description":"...","specialist":"<name>"}]}'
        )
        user = (
            f"Task:\n{state['task']}\n\n"
            f"Relevant memory from earlier runs:\n{self._memory_block(state)}\n\n"
            "Return the JSON plan."
        )
        obj = self._call_supervisor_json(
            run_id=run_id,
            event="plan",
            system=system,
            user=user,
            repair="Your previous reply was not valid JSON. Return only the JSON plan object.",
        )
        existing_ids: set[str] = set()
        plan = self._validate_subtasks(
            obj.get("subtasks"), existing_ids, self.settings.max_subtasks_per_plan
        )
        if not plan:
            log_event(
                logger,
                "plan_fallback",
                level=logging.WARNING,
                run_id=run_id,
                agent="supervisor",
                error="Supervisor returned no valid subtasks; assigning the task to the default specialist",
            )
            plan = [
                {
                    "id": "s1",
                    "description": state["task"],
                    "specialist": self._default_specialist,
                }
            ]
        self.repo.add_audit(
            run_id,
            "plan_created",
            data={
                "subtasks": [
                    {
                        "id": item["id"],
                        "specialist": item["specialist"],
                        "description": _clip(item["description"], 300),
                    }
                    for item in plan
                ]
            },
        )
        log_event(
            logger,
            "supervisor_plan_completed",
            run_id=run_id,
            agent="supervisor",
            count=len(plan),
        )
        return {"plan": plan}

    def _validate_subtasks(
        self, raw: Any, existing_ids: set[str], limit: int
    ) -> list[dict[str, str]]:
        if not isinstance(raw, list) or limit <= 0:
            return []
        valid = set(specialist_names())
        result: list[dict[str, str]] = []
        reserved = set(existing_ids)
        for item in raw:
            if not isinstance(item, dict):
                continue
            description = item.get("description")
            if not isinstance(description, str) or not description.strip():
                continue
            requested = item.get("specialist")
            specialist = requested if isinstance(requested, str) else ""
            if specialist not in valid:
                log_event(
                    logger,
                    "unknown_specialist_routed_to_default",
                    level=logging.WARNING,
                    agent=str(requested),
                    error=f"Unknown specialist '{requested}'; using '{self._default_specialist}'",
                )
                specialist = self._default_specialist
            index = len(reserved) + 1
            while f"s{index}" in reserved:
                index += 1
            subtask_id = f"s{index}"
            reserved.add(subtask_id)
            result.append(
                {
                    "id": subtask_id,
                    "description": description.strip(),
                    "specialist": specialist,
                }
            )
            if len(result) >= limit:
                break
        return result

    def _review_node(self, state: OrchestrationState) -> dict[str, Any]:
        run_id = state["run_id"]
        results = state.get("results", [])
        if not results:
            return {}
        log_event(logger, "supervisor_review_started", run_id=run_id, agent="supervisor")
        rounds = state.get("review_rounds", 0)
        budget = min(
            self.settings.max_subtasks_per_plan,
            self.settings.max_total_subtasks - len(state.get("plan", [])),
        )
        can_add = rounds < self.settings.max_supervisor_rounds and budget > 0
        system = (
            "You are the supervisor reviewing specialist results.\n\n"
            f"Specialist roster:\n{_roster()}\n\n"
            "Decide whether the collected results are enough to answer the user's task.\n"
            '- "finish": the results are enough, or no further useful work is possible.\n'
            '- "more_work": a concrete gap remains; add the missing subtasks.\n'
            "Do not repeat existing work. Do not request more work only for polish.\n"
            f"{'You may add up to ' + str(budget) + ' subtasks.' if can_add else 'No more subtasks may be added now.'}\n\n"
            "Return only one JSON object:\n"
            '{"decision":"finish"|"more_work","reason":"...","additional_subtasks":[{"description":"...","specialist":"<name>"}]}'
        )
        user = (
            f"Task:\n{state['task']}\n\n"
            f"Relevant memory:\n{self._memory_block(state)}\n\n"
            f"Specialist results so far:\n{self._results_block(results)}\n\n"
            "Return the JSON review."
        )
        obj = self._call_supervisor_json(
            run_id=run_id,
            event="review",
            system=system,
            user=user,
            repair="Your previous reply was not valid JSON. Return only the JSON review object.",
        )
        decision = str(obj.get("decision", "finish")).strip().lower()
        added: list[dict[str, str]] = []
        if can_add and decision in {"more_work", "more", "continue"}:
            existing_ids = {item["id"] for item in state.get("plan", [])} | {
                result["subtask_id"] for result in results
            }
            added = self._validate_subtasks(obj.get("additional_subtasks"), existing_ids, budget)
        if added:
            plan = list(state.get("plan", [])) + added
            self.repo.add_audit(
                run_id,
                "review_requested_more_work",
                data={
                    "reason": _clip(str(obj.get("reason", "")), 500),
                    "subtasks": [
                        {"id": item["id"], "specialist": item["specialist"]} for item in added
                    ],
                },
            )
            log_event(
                logger,
                "supervisor_review_completed",
                run_id=run_id,
                agent="supervisor",
                status="more_work",
                count=len(added),
            )
            return {"plan": plan, "review_rounds": rounds + 1}

        log_event(
            logger,
            "supervisor_review_completed",
            run_id=run_id,
            agent="supervisor",
            status="finish",
        )
        return {}

    def _synthesize_node(self, state: OrchestrationState) -> dict[str, Any]:
        run_id = state["run_id"]
        log_event(logger, "supervisor_synthesis_started", run_id=run_id, agent="supervisor")
        system = (
            "You are the supervisor. Write the final answer to the user's task from the "
            "specialist results.\n"
            "- Follow every human clarification exactly.\n"
            "- Do not invent facts, figures, policies or sources absent from the results.\n"
            "- Match the requested format, length and tone.\n"
            "- Return a concise, directly usable answer.\n\n"
            "Return only one JSON object:\n"
            '{"answer":"..."}'
        )
        user = (
            f"Task:\n{state['task']}\n\n"
            f"Relevant memory:\n{self._memory_block(state)}\n\n"
            f"Specialist results:\n{self._results_block(state.get('results', []))}\n\n"
            "Return the JSON final answer."
        )
        obj = self._call_supervisor_json(
            run_id=run_id,
            event="synthesize",
            system=system,
            user=user,
            repair="Your previous reply was not valid JSON. Return only the JSON object with an 'answer' field.",
            max_tokens=2400,
        )
        answer = obj.get("answer") or obj.get("final_answer")
        if not isinstance(answer, str) or not answer.strip():
            raise MalformedModelOutputError(
                "Supervisor synthesis JSON did not contain a non-empty 'answer' string"
            )
        log_event(logger, "supervisor_synthesis_completed", run_id=run_id, agent="supervisor")
        return {"final_answer": answer.strip()}

    # ------------------------------------------------------------------ specialists
    def _specialist_node(self, state: OrchestrationState) -> dict[str, Any]:
        run_id = state["run_id"]
        current_index = state.get("current_index", 0)
        plan = state.get("plan", [])
        if current_index >= len(plan):
            raise RunStateError("No subtask is available at the current plan index")
        subtask = plan[current_index]
        previous = state.get("results", [])
        result = self._run_specialist(
            state=state,
            subtask=subtask,
            previous_results=previous,
            human=None,
            previous_output=None,
        )
        self.repo.save_agent_output(
            run_id=run_id,
            subtask_id=subtask["id"],
            specialist=subtask["specialist"],
            attempt=result["attempt"],
            output=result["output"],
            confidence=result["confidence"],
            tool_calls=result["tool_calls"],
        )
        results = previous + [result]
        pending = None
        if result["needs_handoff"]:
            pending = self._build_handoff_payload(state, subtask, result, previous)
        log_event(
            logger,
            "specialist_completed",
            run_id=run_id,
            agent=subtask["specialist"],
            subtask_id=subtask["id"],
            status="needs_handoff" if pending else "ok",
            count=len(result["tool_calls"]),
        )
        return {"results": results, "last_result": result, "pending_handoff": pending}

    def _resolve_handoff_node(self, state: OrchestrationState) -> dict[str, Any]:
        run_id = state["run_id"]
        pending = state.get("pending_handoff") or {}
        last_result = state.get("last_result")
        reply = state.get("human_reply")
        if not last_result or not reply:
            raise RunStateError("Handoff resume is missing the pending result or human reply")
        subtask_id = pending.get("subtask_id") or last_result["subtask_id"]
        subtask = next(
            (item for item in state.get("plan", []) if item["id"] == subtask_id), None
        )
        if subtask is None:
            subtask = {
                "id": subtask_id,
                "description": pending.get("context", {}).get("subtask", state["task"]),
                "specialist": last_result["specialist"],
            }
        previous = state.get("results", [])[:-1]
        result = self._run_specialist(
            state=state,
            subtask=subtask,
            previous_results=previous,
            human=reply,
            previous_output=last_result["output"],
        )
        # A human already answered. Never ask again for this subtask.
        result["needs_handoff"] = False
        result["handoff_reason"] = None
        result["handoff_question"] = None
        result["human_clarification"] = reply
        result["attempt"] = 2
        self.repo.save_agent_output(
            run_id=run_id,
            subtask_id=subtask["id"],
            specialist=subtask["specialist"],
            attempt=2,
            output=result["output"],
            confidence=result["confidence"],
            tool_calls=result["tool_calls"],
        )
        self.repo.add_audit(
            run_id,
            "handoff_resolved",
            data={
                "handoff_id": pending.get("handoff_id"),
                "subtask_id": subtask["id"],
                "specialist": subtask["specialist"],
                "confidence": result["confidence"],
            },
        )
        log_event(
            logger,
            "handoff_resolved",
            run_id=run_id,
            agent=subtask["specialist"],
            subtask_id=subtask["id"],
            handoff_id=pending.get("handoff_id"),
            status="resumed",
        )
        return {
            "results": previous + [result],
            "last_result": result,
            "pending_handoff": None,
            "human_reply": None,
        }

    def _run_specialist(
        self,
        *,
        state: OrchestrationState,
        subtask: dict[str, Any],
        previous_results: list[dict[str, Any]],
        human: str | None,
        previous_output: str | None,
    ) -> dict[str, Any]:
        run_id = state["run_id"]
        specialist = get_specialist(subtask["specialist"])
        threshold = self.settings.confidence_threshold
        attempt = 2 if human else 1
        log_event(
            logger,
            "specialist_started",
            run_id=run_id,
            agent=specialist.name,
            subtask_id=subtask["id"],
            attempt=attempt,
        )

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    f"You are the {specialist.name} specialist. {specialist.system_prompt}\n\n"
                    "Working rules:\n"
                    "- Complete only your assigned subtask using the supplied context and tools.\n"
                    "- Never invent facts, figures, policies, sources or quotes.\n"
                    "- If the result depends on information you do not have, ask the human.\n"
                    "- Read tool errors. If a required tool fails and you cannot finish without it, "
                    "set unresolved_tool_failure to true.\n"
                    f"- If human input is needed, put one specific question in handoff_question and "
                    f"set confidence below {threshold}. Otherwise set handoff_question to null and "
                    "confidence to your probability (0 to 1) that the output is correct and complete.\n\n"
                    "When you are done, return only one JSON object as your final message:\n"
                    '{"output":"<complete subtask result>","confidence":<number 0..1>,'
                    '"handoff_question":<string or null>,"unresolved_tool_failure":<true or false>}'
                ),
            },
            {
                "role": "user",
                "content": self._specialist_user_prompt(
                    state=state,
                    subtask=subtask,
                    previous_results=previous_results,
                    human=human,
                    previous_output=previous_output,
                ),
            },
        ]
        tools = self.tools.schemas(specialist.tools) if specialist.tools else None
        max_rounds = specialist.max_tool_rounds or self.settings.max_tool_rounds
        max_rounds = max(1, min(max_rounds, self.settings.max_tool_rounds))
        tool_history: list[dict[str, Any]] = []
        raw_content = ""

        for round_index in range(max_rounds + 1):
            offer_tools = tools if (tools and round_index < max_rounds) else None
            response = self.llm.complete(
                agent=specialist.name,
                messages=messages,
                tools=offer_tools,
                max_tokens=1800,
            )
            if response.tool_calls and offer_tools:
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.content,
                        "tool_calls": [
                            {"id": call.id, "name": call.name, "arguments": call.arguments}
                            for call in response.tool_calls
                        ],
                    }
                )
                for call in response.tool_calls:
                    result = self.tools.execute(
                        call.name,
                        call.arguments,
                        timeout_seconds=self.settings.tool_timeout_seconds,
                    )
                    tool_history.append(
                        {
                            "name": call.name,
                            "arguments": call.arguments,
                            "ok": result.ok,
                            "output": result.output,
                            "error": result.error,
                            "duration_ms": result.duration_ms,
                        }
                    )
                    self.repo.add_audit(
                        run_id,
                        "tool_call",
                        actor=specialist.name,
                        data={
                            "subtask_id": subtask["id"],
                            "tool": call.name,
                            "ok": result.ok,
                            "duration_ms": result.duration_ms,
                            "error": result.error,
                        },
                    )
                    log_event(
                        logger,
                        "tool_call_completed" if result.ok else "tool_call_failed",
                        level=logging.INFO if result.ok else logging.WARNING,
                        run_id=run_id,
                        agent=specialist.name,
                        subtask_id=subtask["id"],
                        duration_ms=result.duration_ms,
                        error=result.error,
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": result.as_content(),
                        }
                    )
                continue
            raw_content = response.content or ""
            break

        parsed = parse_specialist_answer(raw_content)
        if parsed is None:
            log_event(
                logger,
                "specialist_invalid_json",
                level=logging.WARNING,
                run_id=run_id,
                agent=specialist.name,
                subtask_id=subtask["id"],
                attempt=attempt,
            )
            messages.append({"role": "assistant", "content": raw_content or "{}"})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous reply was not valid JSON. Return only the JSON object with "
                        "keys output, confidence, handoff_question, unresolved_tool_failure."
                    ),
                }
            )
            try:
                repair_response = self.llm.complete(
                    agent=specialist.name, messages=messages, tools=None, max_tokens=1800
                )
                parsed = parse_specialist_answer(repair_response.content)
                if parsed is not None:
                    raw_content = repair_response.content or raw_content
            except Exception as exc:
                log_event(
                    logger,
                    "specialist_json_repair_failed",
                    level=logging.WARNING,
                    run_id=run_id,
                    agent=specialist.name,
                    subtask_id=subtask["id"],
                    error=f"{type(exc).__name__}: {exc}",
                )

        malformed_output = parsed is None
        if malformed_output:
            fallback_output = (previous_output or raw_content or "The specialist returned no usable output.").strip()
            answer = SpecialistAnswer(
                output=fallback_output,
                confidence=0.0,
                handoff_question=(
                    None
                    if human
                    else "The specialist returned malformed output. Please provide guidance on how to proceed."
                ),
                unresolved_tool_failure=False,
            )
        else:
            answer = parsed

        reason: str | None = None
        question: str | None = None
        if human is None:
            if malformed_output:
                reason = "malformed_output"
                question = answer.handoff_question or (
                    "The specialist returned malformed output. Please provide guidance on how to proceed."
                )
            elif answer.handoff_question:
                reason = "explicit_question"
                question = answer.handoff_question
            elif answer.unresolved_tool_failure:
                reason = "unresolved_tool_failure"
                question = (
                    answer.handoff_question
                    or "A tool required for this subtask failed and I could not resolve it. How should I proceed?"
                )
            elif answer.confidence < threshold:
                reason = "low_confidence"
                question = (
                    answer.handoff_question
                    or (
                        f"I am only {answer.confidence:.0%} confident in this result. "
                        "Please confirm or correct the missing details."
                    )
                )

        return {
            "subtask_id": subtask["id"],
            "specialist": specialist.name,
            "description": subtask["description"],
            "output": answer.output,
            "confidence": round(answer.confidence, 4),
            "needs_handoff": reason is not None,
            "handoff_reason": reason,
            "handoff_question": question,
            "tool_calls": tool_history,
            "attempt": attempt,
            "human_clarification": human,
        }

    def _specialist_user_prompt(
        self,
        *,
        state: OrchestrationState,
        subtask: dict[str, Any],
        previous_results: list[dict[str, Any]],
        human: str | None,
        previous_output: str | None,
    ) -> str:
        blocks = [
            f"Overall task:\n{state['task']}",
            f"Your subtask ({subtask['id']}):\n{subtask['description']}",
            f"Relevant memory from earlier runs:\n{self._memory_block(state)}",
            f"Prior specialist results:\n{self._results_block(previous_results)}",
        ]
        if human:
            blocks.append(
                "A human reviewed your earlier draft and answered.\n"
                f"Human clarification (authoritative):\n{human}\n\n"
                f"Your earlier draft:\n{_clip(previous_output or '', 3000)}\n\n"
                "Use the clarification. Do not request another handoff; produce your best final result now."
            )
        else:
            blocks.append("Complete the subtask now. Use tools first if you need them.")
        return "\n\n".join(blocks)

    def _memory_block(self, state: OrchestrationState) -> str:
        items = state.get("memory_context") or []
        if not items:
            return "No relevant memories."
        return "\n".join(f"- {_clip(str(item.get('text', '')), 1500)}" for item in items)

    @staticmethod
    def _results_block(results: list[dict[str, Any]]) -> str:
        if not results:
            return "No results yet."
        blocks = []
        for result in results:
            block = (
                f"### {result['subtask_id']} ({result['specialist']}, "
                f"confidence {result.get('confidence', 0):.2f})\n"
                f"{_clip(str(result.get('output', '')), 4000)}"
            )
            if result.get("human_clarification"):
                block += f"\nHuman clarification: {result['human_clarification']}"
            blocks.append(block)
        return "\n\n".join(blocks)

    # ------------------------------------------------------------------ handoff
    def _build_handoff_payload(
        self,
        state: OrchestrationState,
        subtask: dict[str, Any],
        result: dict[str, Any],
        previous_results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        handoff_id = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"handoff:{state['run_id']}:{subtask['id']}")
        )
        payload = {
            "handoff_id": handoff_id,
            "run_id": state["run_id"],
            "subtask_id": subtask["id"],
            "specialist": subtask["specialist"],
            "question": result["handoff_question"],
            "reason": result["handoff_reason"],
            "confidence": result["confidence"],
            "context": {
                "task": state["task"],
                "subtask": subtask["description"],
                "draft_output": _clip(result["output"], 4000),
                "memory": [
                    _clip(str(item.get("text", "")), 1000)
                    for item in (state.get("memory_context") or [])
                ],
                "previous_results": [
                    {
                        "subtask_id": item["subtask_id"],
                        "specialist": item["specialist"],
                        "output": _clip(str(item.get("output", "")), 2500),
                    }
                    for item in previous_results
                ],
                "tool_calls": [
                    {
                        "name": call["name"],
                        "ok": call["ok"],
                        "error": call["error"],
                    }
                    for call in result.get("tool_calls", [])
                ],
                "attempt": result["attempt"],
            },
        }
        return payload

    def _handoff_node(self, state: OrchestrationState) -> dict[str, Any]:
        payload = state.get("pending_handoff")
        if not payload:
            raise RunStateError("Handoff node reached without a pending handoff payload")
        # On resume, LangGraph re-runs this node from the top and interrupt() returns the reply.
        reply = interrupt(payload)
        clean = str(reply).strip() if reply is not None else ""
        if not clean:
            raise RunStateError("A handoff cannot resume with an empty response")
        return {"human_reply": clean}

    def _advance_node(self, state: OrchestrationState) -> dict[str, Any]:
        return {"current_index": state.get("current_index", 0) + 1, "last_result": None}
