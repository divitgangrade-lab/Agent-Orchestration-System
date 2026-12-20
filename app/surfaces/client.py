"""Shared HTTP client for the CLI and chat adapters. No orchestration logic lives here."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx


def default_api_url() -> str:
    return os.getenv("AGENT_API_URL", "http://localhost:8000")


def default_api_token() -> str:
    explicit = os.getenv("AGENT_API_TOKEN")
    if explicit:
        return explicit
    # Reuse .env loading so the CLI and chat default to the API's configured token.
    from app.config import get_settings
    from app.errors import ConfigurationError

    try:
        return get_settings().api_auth_token
    except ConfigurationError:
        token = os.getenv("API_AUTH_TOKEN")
        if token:
            return token
        raise ConfigurationError("API_AUTH_TOKEN is not set")


class ApiError(RuntimeError):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"HTTP {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


class ApiClient:
    def __init__(self, base_url: str, token: str, timeout_seconds: float = 30.0) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout_seconds,
        )

    def close(self) -> None:
        self._client.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(0, f"API request failed: {type(exc).__name__}: {exc}") from exc
        if response.status_code >= 400:
            detail: Any
            try:
                body = response.json()
                detail = body.get("detail", body) if isinstance(body, dict) else body
            except ValueError:
                detail = response.text
            if not isinstance(detail, str):
                detail = json.dumps(detail, default=str)
            raise ApiError(response.status_code, detail)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def submit_task(
        self,
        *,
        task: str,
        user_id: str,
        channel: str = "api",
        conversation_id: str | None = None,
        memory_scope: str = "user",
        memory_key: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "task": task,
            "user_id": user_id,
            "channel": channel,
            "conversation_id": conversation_id,
            "memory_scope": memory_scope,
            "memory_key": memory_key,
        }
        return self._request("POST", "/v1/runs", json=payload)

    def get_run(self, run_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/runs/{run_id}")

    def list_handoffs(
        self, *, status: str | None = None, run_id: str | None = None
    ) -> list[dict[str, Any]]:
        params: dict[str, str] = {}
        if status:
            params["status"] = status
        if run_id:
            params["run_id"] = run_id
        return self._request("GET", "/v1/handoffs", params=params)

    def get_handoff(self, handoff_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/handoffs/{handoff_id}")

    def respond_handoff(self, handoff_id: str, response: str) -> dict[str, Any]:
        return self._request("POST", f"/v1/handoffs/{handoff_id}/respond", json={"response": response})

    def next_chat_handoff(self, conversation_id: str, timeout: int) -> dict[str, Any] | None:
        return self._request(
            "GET",
            f"/v1/chat/{conversation_id}/next",
            params={"timeout": timeout},
            timeout=timeout + 10,
        )

    def trace(self, run_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/v1/runs/{run_id}/audit")
