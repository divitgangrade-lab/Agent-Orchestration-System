"""FastAPI adapter over the core OrchestrationService. All UI clients use these routes."""

from __future__ import annotations

import secrets
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, model_validator

from app.config import get_settings
from app.errors import (
    ApplicationError,
    ConflictError,
    DispatchError,
    NotFoundError,
    ServiceUnavailableError,
)
from app.logging import configure_logging, get_logger, log_event
from app.runtime import Runtime, close_runtime, get_runtime

logger = get_logger("app.api")


class CreateRunRequest(BaseModel):
    task: str = Field(min_length=1, max_length=50_000)
    user_id: str = Field(min_length=1, max_length=200)
    channel: Literal["api", "chat", "cli", "extension"] = "api"
    conversation_id: str | None = Field(default=None, max_length=200)
    memory_scope: Literal["user", "task"] = "user"
    memory_key: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def validate_shape(self) -> "CreateRunRequest":
        self.task = self.task.strip()
        self.user_id = self.user_id.strip()
        if not self.task:
            raise ValueError("task must not be empty")
        if not self.user_id:
            raise ValueError("user_id must not be empty")
        if self.channel == "chat" and not (self.conversation_id and self.conversation_id.strip()):
            raise ValueError("conversation_id is required for the chat channel")
        if self.memory_scope == "task" and not (self.memory_key and self.memory_key.strip()):
            raise ValueError("memory_key is required when memory_scope is 'task'")
        if self.conversation_id:
            self.conversation_id = self.conversation_id.strip()
        if self.memory_key:
            self.memory_key = self.memory_key.strip()
        return self


class CreateRunResponse(BaseModel):
    run_id: str
    status: str


class HandoffOut(BaseModel):
    id: str
    run_id: str
    subtask_id: str
    specialist: str
    question: str
    reason: str
    confidence: float | None = None
    context: dict[str, Any]
    status: str
    response: str | None = None
    created_at: str
    answered_at: str | None = None


class AgentOutputOut(BaseModel):
    id: int
    run_id: str
    subtask_id: str
    specialist: str
    attempt: int
    output: str
    confidence: float | None = None
    tool_calls: list[dict[str, Any]]
    created_at: str


class RunOut(BaseModel):
    id: str
    status: str
    task: str
    user_id: str
    channel: str
    conversation_id: str | None = None
    memory_scope: str
    memory_key: str | None = None
    final_answer: str | None = None
    error: str | None = None
    created_at: str
    updated_at: str
    completed_at: str | None = None
    handoffs: list[HandoffOut]
    outputs: list[AgentOutputOut]


class HandoffRespondRequest(BaseModel):
    response: str = Field(min_length=1, max_length=20_000)

    @model_validator(mode="after")
    def strip_response(self) -> "HandoffRespondRequest":
        self.response = self.response.strip()
        if not self.response:
            raise ValueError("response must not be empty")
        return self


class AuditOut(BaseModel):
    id: int
    run_id: str
    event: str
    actor: str
    data: dict[str, Any]
    created_at: str


class HealthOut(BaseModel):
    status: str
    checks: dict[str, str]


bearer_scheme = HTTPBearer(auto_error=False)


def create_app(runtime: Runtime | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owned = runtime is None
        if getattr(app.state, "runtime", None) is None:
            app.state.runtime = get_runtime()
        configure_logging(app.state.runtime.settings.log_level)
        try:
            yield
        finally:
            if owned:
                close_runtime()

    app = FastAPI(
        title="Agent Orchestration API",
        version="0.1.0",
        description="Supervisor + specialists with durable human handoffs.",
        lifespan=lifespan,
    )
    if runtime is not None:
        app.state.runtime = runtime

    # CORS must be installed before the app starts serving its first request.
    _install_cors(app, runtime.settings if runtime is not None else get_settings())

    def require_auth(
        request: Request,
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    ) -> None:
        current = request.app.state.runtime
        expected = current.settings.api_auth_token
        supplied = credentials.credentials if credentials is not None else ""
        scheme = credentials.scheme.lower() if credentials is not None else ""
        if not expected or scheme != "bearer" or not secrets.compare_digest(supplied, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.exception_handler(NotFoundError)
    async def not_found_handler(request: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ConflictError)
    async def conflict_handler(request: Request, exc: ConflictError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(DispatchError)
    async def dispatch_handler(request: Request, exc: DispatchError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(ServiceUnavailableError)
    async def unavailable_handler(
        request: Request, exc: ServiceUnavailableError
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(ApplicationError)
    async def application_error_handler(
        request: Request, exc: ApplicationError
    ) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/healthz", response_model=HealthOut)
    def healthz(request: Request) -> JSONResponse:
        current = request.app.state.runtime
        checks: dict[str, str] = {}
        try:
            checks["postgres"] = "ok" if current.db.ping() else "error"
        except Exception as exc:
            checks["postgres"] = f"error: {type(exc).__name__}"
        try:
            checks["redis"] = "ok" if current.queue.ping() else "error"
        except Exception as exc:
            checks["redis"] = f"error: {type(exc).__name__}"
        healthy = all(value == "ok" for value in checks.values())
        return JSONResponse(
            status_code=200 if healthy else 503,
            content={"status": "ok" if healthy else "degraded", "checks": checks},
        )

    @app.post(
        "/v1/runs",
        response_model=CreateRunResponse,
        status_code=202,
        dependencies=[Depends(require_auth)],
    )
    def create_run(payload: CreateRunRequest, request: Request) -> CreateRunResponse:
        service = request.app.state.runtime.service
        result = service.submit_task(
            task=payload.task,
            user_id=payload.user_id,
            channel=payload.channel,
            conversation_id=payload.conversation_id,
            memory_scope=payload.memory_scope,
            memory_key=payload.memory_key,
        )
        return CreateRunResponse(**result)

    @app.get("/v1/runs/{run_id}", response_model=RunOut, dependencies=[Depends(require_auth)])
    def get_run(run_id: str, request: Request) -> dict[str, Any]:
        return request.app.state.runtime.service.get_run(run_id)

    @app.get(
        "/v1/runs/{run_id}/audit",
        response_model=list[AuditOut],
        dependencies=[Depends(require_auth)],
    )
    def get_run_audit(run_id: str, request: Request) -> list[dict[str, Any]]:
        return request.app.state.runtime.service.get_trace(run_id)

    @app.get(
        "/v1/handoffs", response_model=list[HandoffOut], dependencies=[Depends(require_auth)]
    )
    def list_handoffs(
        request: Request,
        status_filter: Literal["pending", "answered"] | None = Query(default=None, alias="status"),
        run_id: str | None = Query(default=None),
    ) -> list[dict[str, Any]]:
        return request.app.state.runtime.service.list_handoffs(
            status=status_filter, run_id=run_id
        )

    @app.get(
        "/v1/handoffs/{handoff_id}",
        response_model=HandoffOut,
        dependencies=[Depends(require_auth)],
    )
    def get_handoff(handoff_id: str, request: Request) -> dict[str, Any]:
        return request.app.state.runtime.service.get_handoff(handoff_id)

    @app.post(
        "/v1/handoffs/{handoff_id}/respond",
        response_model=HandoffOut,
        status_code=202,
        dependencies=[Depends(require_auth)],
    )
    def respond_to_handoff(
        handoff_id: str, payload: HandoffRespondRequest, request: Request
    ) -> dict[str, Any]:
        return request.app.state.runtime.service.respond(handoff_id, payload.response)

    @app.get(
        "/v1/chat/{conversation_id}/next",
        response_model=HandoffOut,
        responses={204: {"description": "No handoff waiting for this conversation"}},
        dependencies=[Depends(require_auth)],
    )
    def next_chat_handoff(
        conversation_id: str,
        request: Request,
        timeout: int | None = Query(default=None, ge=1, le=30),
    ) -> HandoffOut | Response:
        handoff = request.app.state.runtime.service.next_chat_handoff(conversation_id, timeout)
        if handoff is None:
            return Response(status_code=204)
        return HandoffOut(**handoff)

    return app


def _install_cors(app: FastAPI, settings: Any) -> None:
    already = any(getattr(m, "cls", None) is CORSMiddleware for m in app.user_middleware)
    if already:
        return
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=settings.cors_allow_origin_regex or None,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        max_age=600,
    )


app = create_app()
