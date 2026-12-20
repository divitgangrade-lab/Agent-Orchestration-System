"""Environment settings and per-agent model configuration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.errors import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_WEAK_AUTH_TOKENS = {"change-me", "changeme", "change_me"}


def _validate_openai_base_url(value: str, allowed_hosts: str) -> str:
    value = value.strip()
    if not value:
        return ""
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ConfigurationError("OPENAI_BASE_URL must be an http(s) URL with a host")
    if parts.username or parts.password:
        raise ConfigurationError("OPENAI_BASE_URL must not contain credentials")
    allowed = {
        item.strip().lower()
        for item in allowed_hosts.split(",")
        if item.strip()
    } | _LOOPBACK_HOSTS
    host = parts.hostname.lower()
    if host not in allowed:
        raise ConfigurationError(
            "OPENAI_BASE_URL host is not allowed; add it to OPENAI_BASE_URL_ALLOWED_HOSTS"
        )
    if parts.scheme != "https" and host not in _LOOPBACK_HOSTS:
        raise ConfigurationError("OPENAI_BASE_URL must use https unless it points to localhost")
    return value


class AgentModelConfig(BaseModel):
    provider: Literal["openai", "anthropic"]
    model: str = Field(min_length=1)
    fallback_provider: Literal["openai", "anthropic"]
    fallback_model: str = Field(min_length=1)

    @model_validator(mode="after")
    def fallback_must_be_a_different_provider(self) -> "AgentModelConfig":
        if self.provider == self.fallback_provider:
            raise ConfigurationError("fallback_provider must differ from provider")
        return self


class AgentModelTable(BaseModel):
    defaults: AgentModelConfig
    agents: dict[str, AgentModelConfig] = Field(default_factory=dict)

    def for_agent(self, name: str) -> AgentModelConfig:
        # A newly registered specialist works before it gets its own YAML entry.
        return self.agents.get(name, self.defaults)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    app_env: str = "development"
    log_level: str = "INFO"

    # Required: there is no built-in database credential or bearer token.
    database_url: str = ""
    database_pool_min_size: int = Field(default=1, ge=1)
    database_pool_max_size: int = Field(default=10, ge=1)
    redis_url: str = "redis://localhost:6379/0"

    chroma_host: str = "localhost"
    chroma_port: int = 8000
    chroma_collection: str = "agent_memory"

    openai_api_key: str = ""
    # Optional OpenAI-compatible endpoint, for a gateway or a local test stub.
    # The host must be listed in OPENAI_BASE_URL_ALLOWED_HOSTS (or be loopback).
    openai_base_url: str = ""
    openai_base_url_allowed_hosts: str = "api.openai.com"
    anthropic_api_key: str = ""

    # Required: shared bearer token for the API, CLI, chat client, and extension.
    api_auth_token: str = ""
    # Empty is valid: the default regex below covers the extension and localhost.
    cors_allow_origins: str = ""
    cors_allow_origin_regex: str = r"^(chrome-extension://.*|http://localhost(:[0-9]+)?)$"

    agent_config_path: str = "config/agents.yaml"
    default_specialist: str = "researcher"

    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)
    llm_max_retries: int = Field(default=1, ge=0)
    llm_retry_backoff_seconds: float = Field(default=1.0, ge=0.0)
    tool_timeout_seconds: float = Field(default=10.0, gt=0.0)
    max_tool_rounds: int = Field(default=4, ge=1)
    max_subtasks_per_plan: int = Field(default=6, ge=1)
    max_total_subtasks: int = Field(default=12, ge=1)
    max_supervisor_rounds: int = Field(default=2, ge=0)

    memory_top_k: int = Field(default=4, ge=1)
    celery_max_retries: int = Field(default=3, ge=0)
    celery_retry_backoff_seconds: float = Field(default=5.0, ge=0.0)
    chat_long_poll_seconds: int = Field(default=20, ge=1, le=30)

    @model_validator(mode="after")
    def validate_required_settings(self) -> "Settings":
        token = self.api_auth_token.strip()
        if not token or token.lower() in _WEAK_AUTH_TOKENS:
            raise ConfigurationError(
                "API_AUTH_TOKEN must be set to a non-default value"
            )
        if not self.database_url.strip():
            raise ConfigurationError("DATABASE_URL must be set")
        if self.database_pool_max_size < self.database_pool_min_size:
            raise ConfigurationError(
                "DATABASE_POOL_MAX_SIZE must be greater than or equal to DATABASE_POOL_MIN_SIZE"
            )
        self.openai_base_url = _validate_openai_base_url(
            self.openai_base_url, self.openai_base_url_allowed_hosts
        )
        return self

    @property
    def cors_origins(self) -> list[str]:
        return [item.strip() for item in self.cors_allow_origins.split(",") if item.strip()]

    def agent_models(self) -> AgentModelTable:
        path = Path(self.agent_config_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.is_file():
            raise ConfigurationError(f"Agent config file not found: {path}")
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            defaults = AgentModelConfig.model_validate(raw.get("defaults") or {})
            agents: dict[str, AgentModelConfig] = {}
            for name, entry in (raw.get("agents") or {}).items():
                merged = {**defaults.model_dump(), **(entry or {})}
                agents[name] = AgentModelConfig.model_validate(merged)
            return AgentModelTable(defaults=defaults, agents=agents)
        except Exception as exc:
            raise ConfigurationError(f"Invalid agent config {path}: {exc}") from exc


@lru_cache
def get_settings() -> Settings:
    return Settings()
