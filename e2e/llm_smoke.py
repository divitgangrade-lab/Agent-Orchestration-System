"""Live smoke test for the OpenAI and Anthropic provider adapters.

Run from the repository root:

    python e2e/llm_smoke.py

Keys are read from the environment or ``.env`` (environment wins). A missing key
prints a clear SKIP line and makes no call for that provider. A provider call that
fails prints a clear FAIL line and exits with code 1. This is a live network check;
it is separate from pytest and is not run by CI.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import AgentModelTable, Settings  # noqa: E402
from app.errors import ConfigurationError  # noqa: E402
from app.llm import AnthropicProvider, OpenAIProvider  # noqa: E402

PROMPT = "Reply with the single word: pong"
EXPECTED_WORD = "pong"
MAX_TOKENS = 16


def _configured_model(table: AgentModelTable, provider: str) -> str:
    """Use the first primary model for this provider, then the first fallback model."""
    assignments = [table.defaults, *table.agents.values()]
    for assignment in assignments:
        if assignment.provider == provider:
            return assignment.model
    for assignment in assignments:
        if assignment.fallback_provider == provider:
            return assignment.fallback_model
    raise RuntimeError(f"config/agents.yaml has no model assigned to provider '{provider}'")


def _redact(text: str, secrets: list[str]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    return text


def _one_line(text: str, limit: int = 80) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


def _load_settings() -> Settings:
    try:
        return Settings(_env_file=ROOT / ".env")
    except ConfigurationError:
        # This check only needs provider keys; API and database secrets are not used.
        return Settings(
            _env_file=ROOT / ".env",
            api_auth_token="llm-smoke-not-used",
            database_url="postgresql://localhost/llm_smoke",
        )


def main() -> int:
    settings = _load_settings()
    openai_key = settings.openai_api_key.strip()
    anthropic_key = settings.anthropic_api_key.strip()
    secrets = [openai_key, anthropic_key]
    passed = 0
    skipped = 0
    failed = 0

    specs = (
        ("openai", "OPENAI_API_KEY", openai_key),
        ("anthropic", "ANTHROPIC_API_KEY", anthropic_key),
    )

    for name, key_var, key in specs:
        if not key:
            print(
                f"SKIP {name}: {key_var} is not set. "
                "Add it to .env or the environment to run this live check."
            )
            skipped += 1
            continue

        try:
            table = settings.agent_models()
            model = _configured_model(table, name)
            if name == "openai":
                provider: Any = OpenAIProvider(
                    api_key=key,
                    timeout_seconds=settings.llm_timeout_seconds,
                    base_url=settings.openai_base_url.strip() or None,
                )
            else:
                provider = AnthropicProvider(
                    api_key=key, timeout_seconds=settings.llm_timeout_seconds
                )
        except Exception as exc:
            print(f"FAIL {name}: setup failed: {_redact(f'{type(exc).__name__}: {exc}', secrets)}")
            failed += 1
            continue

        started = time.monotonic()
        try:
            response = provider.generate(
                model=model,
                messages=[{"role": "user", "content": PROMPT}],
                tools=None,
                max_tokens=MAX_TOKENS,
                temperature=0.0,
            )
        except Exception as exc:
            elapsed_ms = round((time.monotonic() - started) * 1000, 1)
            message = _redact(f"{type(exc).__name__}: {exc}", secrets)
            print(f"FAIL {name} model={model} latency_ms={elapsed_ms}: {message}")
            failed += 1
            continue

        elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        reply = (response.content or "").strip()
        problems: list[str] = []
        if response.provider != name:
            problems.append(f"provider is {response.provider!r}, expected {name!r}")
        if response.model != model:
            problems.append(f"model is {response.model!r}, expected {model!r}")
        if not reply:
            problems.append("empty reply")
        elif EXPECTED_WORD not in reply.lower():
            problems.append(f"reply does not contain {EXPECTED_WORD!r}: {_one_line(reply)!r}")

        if problems:
            print(
                f"FAIL {name} model={model} latency_ms={elapsed_ms}: "
                + "; ".join(problems)
            )
            failed += 1
        else:
            print(
                f"PASS {name} model={model} latency_ms={elapsed_ms} "
                f"reply={_one_line(reply)!r}"
            )
            passed += 1

    if passed + failed == 0:
        print(f"SMOKE SKIPPED: no live calls were made ({skipped} missing key(s)).")
        return 0

    print(f"Summary: {passed} passed, {skipped} skipped, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
