"""Settings validation: required secrets, URL allowlist, pool bounds, model fallback."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import AgentModelConfig, Settings
from app.errors import ConfigurationError

ROOT = Path(__file__).resolve().parents[1]
BASE = {
    "_env_file": None,
    "agent_config_path": str(ROOT / "config" / "agents.yaml"),
    "api_auth_token": "test-token",
    "database_url": "postgresql://test:test@localhost:5432/test",
}


def test_settings_requires_auth_token():
    with pytest.raises(ConfigurationError, match="API_AUTH_TOKEN"):
        Settings(**{**BASE, "api_auth_token": ""})


def test_settings_rejects_old_default_auth_token():
    with pytest.raises(ConfigurationError, match="API_AUTH_TOKEN"):
        Settings(**{**BASE, "api_auth_token": "change-me"})


def test_settings_requires_database_url():
    with pytest.raises(ConfigurationError, match="DATABASE_URL"):
        Settings(**{**BASE, "database_url": ""})


def test_settings_pool_max_must_cover_min():
    with pytest.raises(ConfigurationError, match="DATABASE_POOL_MAX_SIZE"):
        Settings(**BASE, database_pool_min_size=5, database_pool_max_size=2)


def test_settings_accepts_valid_openai_base_urls():
    settings = Settings(**BASE, openai_base_url="https://api.openai.com/v1")
    assert settings.openai_base_url == "https://api.openai.com/v1"
    local = Settings(**BASE, openai_base_url="http://127.0.0.1:9000/v1")
    assert local.openai_base_url == "http://127.0.0.1:9000/v1"


def test_settings_rejects_bad_openai_base_urls():
    bad = (
        "http://api.openai.com/v1",
        "https://evil.example/v1",
        "https://user:pass@api.openai.com/v1",
        "ftp://api.openai.com/v1",
        "not-a-url",
    )
    for value in bad:
        with pytest.raises(ConfigurationError, match="OPENAI_BASE_URL"):
            Settings(**BASE, openai_base_url=value)


def test_settings_allows_extra_base_host_when_configured():
    settings = Settings(
        **BASE,
        openai_base_url="https://gateway.internal/v1",
        openai_base_url_allowed_hosts="api.openai.com,gateway.internal",
    )
    assert settings.openai_base_url == "https://gateway.internal/v1"


def test_agent_model_fallback_must_differ():
    with pytest.raises(ConfigurationError, match="fallback_provider"):
        AgentModelConfig(
            provider="openai",
            model="gpt-4o-mini",
            fallback_provider="openai",
            fallback_model="gpt-4o-mini",
        )
