# End-to-end checks

`chat_handoff.py` checks the full chat path against real services. `llm_smoke.py` checks the live OpenAI and Anthropic adapters. `popup_browser.py` checks the Chrome popup against a local mock API in headless Chromium. All are separate from the fast `tests/` suite and are not collected by `pytest`. CI runs `chat_handoff.py` in the separate `chat-handoff-e2e` job; the live LLM smoke test and popup browser test are not run by CI.

## What it starts

The check expects PostgreSQL, Redis and ChromaDB from `docker-compose.yml`. It then starts:

- a local OpenAI-compatible stub on an ephemeral localhost port (no API keys),
- the FastAPI app with uvicorn on an ephemeral localhost port,
- a real Celery worker on the Redis broker, using `--pool=solo` and queue `agent_runs`.

It runs the real chat client for two turns. The first turn writes memory. The second turn retrieves that memory, the researcher calls `calculator`, the writer pauses on a handoff, and the chat reply resumes the checkpoint to completion. The check also verifies the stored handoff, output attempts, tool result and audit trace.

The check uses a unique user, conversation and Chroma collection for each run. It does not need live LLM keys and does not call OpenAI.

## Run locally

In CI, the `chat-handoff-e2e` job in `.github/workflows/ci.yml` starts the Compose services, sets the service URLs explicitly, waits for ChromaDB, and runs this check without API keys.

From the repository root, with the virtualenv active:

```bash
pip install -r requirements.txt
docker compose up -d --wait
python e2e/chat_handoff.py
```

`docker compose up -d --wait` may return before ChromaDB is ready. If the check reports that ChromaDB is not reachable, wait a few seconds and rerun it.

The runner reads `.env` for `DATABASE_URL`, `REDIS_URL`, `CHROMA_HOST` and `CHROMA_PORT`. Environment variables override `.env`. It forces the app and worker to use the local stub through `OPENAI_BASE_URL`; `OPENAI_BASE_URL` is an optional setting for OpenAI-compatible gateways.

A passing run ends with:

```text
PASS e2e chat handoff
```

On failure, the runner prints the stub errors, the API log tail and the worker log tail. It keeps the temporary log folder and prints its path. On success it deletes the temporary logs.

The first memory write may download the ChromaDB default embedding model. This is a Python client dependency, so it can happen even when ChromaDB runs in Docker.

## Services in Docker

```bash
docker compose up -d --wait
python e2e/chat_handoff.py
docker compose down
```

`docker compose down` keeps the named volumes. Run `docker compose down -v` only if you also want to delete stored data.

## Live provider adapter smoke test

`llm_smoke.py` makes one small live request to each provider adapter and checks that the reply contains `pong`, with the expected provider and configured model from `config/agents.yaml`. It uses `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and optional `OPENAI_BASE_URL` from the environment or `.env` (environment wins).

```bash
python e2e/llm_smoke.py
```

- Missing key: prints `SKIP <provider>: <KEY> is not set...` and makes no call for that provider.
- Passing call: prints `PASS <provider> model=... latency_ms=... reply=...`.
- Failed call: prints `FAIL <provider>...` with the error and exits with code 1.
- If all keys are missing, it prints `SMOKE SKIPPED` and exits with code 0.

This check uses real provider APIs and may use a small amount of credit. It does not need PostgreSQL, Redis or ChromaDB.

## Popup browser test against a mock API

`popup_browser.py` drives the real popup files from `extension/` in headless Chromium at the popup's 380x590 viewport. It does not load the popup as an extension and does not need `chrome.storage`: the popup falls back to `localStorage`, then to memory in a separate blocked-storage context. `popup_mock_api.py` serves the static files and a stateful local mock of `/v1/runs` and `/v1/handoffs/{id}/respond`. It needs no API keys, PostgreSQL, Redis, ChromaDB or Docker.

The test covers:

- initial load without extension APIs, settings validation and storage, and the header layout,
- normal and long handoff layouts with the context details and settings panel open, including scrolling,
- polling stability for the thread DOM, open context and reply draft,
- sending a reply, reload restore, and the `409` already-answered path,
- auth failure during a run persisted across reload, recovery after saving a valid token, and no polling while auth-blocked,
- failed submit restoring and focusing the task, plus New Task confirmation,
- failed run and direct completion without a handoff,
- the in-memory fallback when `localStorage` is blocked.

Setup and run from the repository root:

```bash
pip install -r requirements-e2e.txt
python -m playwright install chromium
python e2e/popup_browser.py
```

On Linux, if Chromium reports missing shared libraries, run `python -m playwright install-deps chromium` (it may ask for sudo). Add `--headed` to watch the test run.

A passing run prints one `PASS popup: ...` line per area and ends with:

```text
PASS popup browser checks
```

On failure, it exits with code 1, saves a screenshot under a temporary `popup-browser-*` folder, prints its path, and shows the last mock API requests. Playwright is pinned in `requirements-e2e.txt`; it is not in `requirements-dev.txt` and this test is not run by `pytest` or CI.
