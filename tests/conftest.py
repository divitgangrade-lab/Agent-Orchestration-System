import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# app.api creates the module-level app on import, which reads these settings.
os.environ.setdefault("API_AUTH_TOKEN", "test-token")
os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost:5432/test")

import pytest

from app.config import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        agent_config_path=str(ROOT / "config" / "agents.yaml"),
        log_level="WARNING",
        database_url="postgresql://test:test@localhost:5432/test",
        api_auth_token="test-token",
        confidence_threshold=0.7,
        llm_retry_backoff_seconds=0.0,
        celery_retry_backoff_seconds=0.0,
        chat_long_poll_seconds=1,
        memory_top_k=3,
        max_subtasks_per_plan=4,
        max_total_subtasks=8,
        max_supervisor_rounds=2,
        default_specialist="researcher",
        cors_allow_origins="",
        cors_allow_origin_regex=r"^(chrome-extension://.*|http://localhost(:[0-9]+)?)$",
    )
