"""Environment settings and per-agent model configuration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.errors import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AgentModelConfig(BaseModel):
    provider: Literal["openai", "anthropic"]
    model: str = Field(min_length=1)
    fallback_provider: Literal["openai", "anthropic"]
    fallback_model: str = Field(min_length=1)

    @model_validator(mode="after")
    def fallback_must_be_a_different_provider(self) -> "AgentModelConfig":
        if self.provider == self.fallback_provider:
            raise ValueError("fallback_provider must differ from provider")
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

    database_url: str = "postgresql://agent:agent@localhost:5432/agent"
    redis_url: str = "redis://localhost:6379/0"

    chroma_host: str = "localhost"
    chroma_port: int = 8000
    chroma_collection: str = "agent_memory"

    openai_api_key: str = ""
    # Optional OpenAI-compatible endpoint, for a gateway or a local test stub.
    openai_base_url: str = ""
    anthropic_api_key: str = ""

    api_auth_token: str = "change-me"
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
