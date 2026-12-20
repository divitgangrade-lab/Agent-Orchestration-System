# End-to-end checks

`chat_handoff.py` checks the full chat path against real services. It is separate from the fast `tests/` suite and is not collected by `pytest`.

## What it starts

The check expects PostgreSQL, Redis and ChromaDB from `docker-compose.yml`. It then starts:

- a local OpenAI-compatible stub on an ephemeral localhost port (no API keys),
- the FastAPI app with uvicorn on an ephemeral localhost port,
- a real Celery worker on the Redis broker, using `--pool=solo` and queue `agent_runs`.

It runs the real chat client for two turns. The first turn writes memory. The second turn retrieves that memory, the researcher calls `calculator`, the writer pauses on a handoff, and the chat reply resumes the checkpoint to completion. The check also verifies the stored handoff, output attempts, tool result and audit trace.

The check uses a unique user, conversation and Chroma collection for each run. It does not need live LLM keys and does not call OpenAI.

## Run locally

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
