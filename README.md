# Agent Orchestration System

A working reference implementation of a supervisor + specialist multi-agent system. A supervisor plans work, routes each subtask to a specialist, reviews the results, and writes the final answer. When a specialist is unsure, the graph pauses durably, stores a handoff request, and waits for a human. The run resumes from the exact checkpoint where it stopped.

Stack: Python 3.12, LangGraph, PostgreSQL (state + checkpoints), ChromaDB (long-term memory), Redis + Celery (async execution and chat notifications), FastAPI, and OpenAI/Anthropic behind one provider abstraction.

## Architecture

```
 Chat CLI        Batch API        Team CLI        Chrome extension
    \               |               |               /
     +--------------+---------------+--------------+
                    |  thin clients over HTTP
                    v
             FastAPI  (bearer auth, CORS, /v1/*)
                    |
            OrchestrationService
              |             |              |
              v             v              v
         PostgreSQL     Celery task     Redis list queue
   tasks, runs, outputs,  (Redis broker)  chat handoff
   handoffs, audit log         |          notifications
                               v          (transient copy)
                          RunEngine
                               |
                   LangGraph graph + PostgresSaver
                               |
        retrieve memory -> supervisor plan -> specialist -> [handoff interrupt]
              |                                  |              |
          ChromaDB                         tool registry     human reply
              |                                  |              |
        write final answer <------------ supervisor review <---+
         after completion                (more work or finish) -> synthesize
```

The graph, prompts and tools live in `app/orchestration/`. All four entry points call the same API and the same service methods. A browser extension or a new client adds no orchestration code.

## Project layout

```
app/
  api.py                  FastAPI routes, auth, CORS, error mapping
  service.py              Core API facade used by every surface
  runtime.py              Process wiring (DB, LLM, memory, queue, graph)
  queue.py                Redis list queue for chat handoff notifications
  repository.py           PostgreSQL repository
  db.py, schema.sql       Connection pool and tables
  config.py               Environment settings + YAML agent model table
  celery_app.py, tasks.py Celery app and durable run task
  llm/                    Provider protocol, OpenAI adapter, Anthropic adapter, fallback router
  agents/                 Specialist registry + built-in researcher, coder, writer
  tools/                  Typed tool registry + calculator, word_count, current_time
  memory/                 ChromaDB store with user/task scope
  orchestration/          LangGraph state, nodes, supervisor calls, run engine, parsing
  surfaces/               Shared HTTP client, team CLI, chat adapter
config/agents.yaml        Per-agent provider/model and fallback assignments
extension/                Manifest V3 popup client (no build step)
examples/                 End-to-end example task and prior memory turn
tests/                    Fakes and focused tests for routing, handoff/resume, memory, tools, fallback, API
e2e/                      Standalone checks: popup browser test, chat handoff, live LLM smoke (not pytest)
docker-compose.yml        PostgreSQL, Redis, ChromaDB
```

## Quick start

Requirements: Python 3.12+, Docker with Compose, and API keys for at least one of OpenAI or Anthropic. The other provider is used as fallback.

```bash
cp .env.example .env
# Edit .env: set OPENAI_API_KEY, ANTHROPIC_API_KEY, and a strong API_AUTH_TOKEN.

docker compose up -d

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

ChromaDB is published on host port **8001** because the API uses **8000**. The `.env.example` already accounts for this.

Start the API and one worker in separate terminals (activate the virtualenv in each):

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

```bash
celery -A app.celery_app:celery_app worker --loglevel=INFO --concurrency=2 -Q agent_runs
```

The API and worker create the application tables and LangGraph checkpoint tables on startup. Check readiness:

```bash
curl -sS http://localhost:8000/healthz
# {"status":"ok","checks":{"postgres":"ok","redis":"ok"}}
```

If both LLM keys are missing, the API still starts. Submitting a task reaches Celery, the LLM call fails, the run is marked failed, and the task retries before giving up. Set at least one key.

## Configuration

Secrets and runtime settings are environment variables in `.env`; see `.env.example`. Models per agent are in `config/agents.yaml`. `API_AUTH_TOKEN` and `DATABASE_URL` are required: the API refuses to start when either is missing, or when the token is still a known weak value such as `change-me`. All `/v1/*` routes require the bearer token through one router-level dependency; `/healthz` stays public.

| Setting | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | required | PostgreSQL for state and checkpoints (local Compose value is in `.env.example`) |
| `DATABASE_POOL_MIN_SIZE`, `DATABASE_POOL_MAX_SIZE` | `1`, `10` | PostgreSQL connection pool bounds |
| `REDIS_URL` | `redis://localhost:6379/0` | Celery broker and chat notification queue |
| `CHROMA_HOST`, `CHROMA_PORT` | `localhost`, `8001` | ChromaDB HTTP endpoint |
| `CHROMA_COLLECTION` | `agent_memory` | Memory collection |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | empty | Provider credentials |
| `OPENAI_BASE_URL` | empty | Optional OpenAI-compatible endpoint; HTTPS and allowed hosts only |
| `OPENAI_BASE_URL_ALLOWED_HOSTS` | `api.openai.com` | Extra hosts allowed for `OPENAI_BASE_URL`; loopback is always allowed |
| `API_AUTH_TOKEN` | required | Shared bearer token; there is no built-in default |
| `CORS_ALLOW_ORIGINS` | empty | Comma-separated exact allowed origins; empty is valid because the regex below covers localhost and the extension |
| `CORS_ALLOW_ORIGIN_REGEX` | `^(chrome-extension://.*\|http://localhost(:[0-9]+)?)$` | Pattern for browser extension and local tools |
| `AGENT_CONFIG_PATH` | `config/agents.yaml` | Model assignment file |
| `DEFAULT_SPECIALIST` | `researcher` | Fallback when a plan has an unknown specialist |
| `CONFIDENCE_THRESHOLD` | `0.7` | Below this an agent requests human input |
| `LLM_TIMEOUT_SECONDS` | `60` | Per-provider request timeout |
| `LLM_MAX_RETRIES` | `1` | Retries per provider before using the fallback provider |
| `LLM_RETRY_BACKOFF_SECONDS` | `1` | Base exponential backoff for LLM retries |
| `TOOL_TIMEOUT_SECONDS` | `10` | Per-tool-call timeout |
| `MAX_TOOL_ROUNDS` | `4` | Tool-call rounds per specialist attempt |
| `MAX_SUBTASKS_PER_PLAN` | `6` | Plan size limit and per-review addition limit |
| `MAX_TOTAL_SUBTASKS` | `12` | Total subtasks per run |
| `MAX_SUPERVISOR_ROUNDS` | `2` | Times the supervisor may add follow-up work |
| `MEMORY_TOP_K` | `4` | Memories retrieved before planning |
| `CELERY_MAX_RETRIES` | `3` | Task retries after transient failures |
| `CELERY_RETRY_BACKOFF_SECONDS` | `5` | Base exponential retry delay |
| `CHAT_LONG_POLL_SECONDS` | `20` | Max wait on the chat notification queue |

`config/agents.yaml` assigns a primary provider/model and a fallback provider/model to each agent:

```yaml
defaults:
  provider: openai
  model: gpt-4o-mini
  fallback_provider: anthropic
  fallback_model: claude-3-5-haiku-latest

agents:
  supervisor: {}
  researcher: {}
  writer: {}
  coder:
    provider: anthropic
    model: claude-3-5-haiku-latest
    fallback_provider: openai
    fallback_model: gpt-4o-mini
```

Any specialist without an entry gets `defaults`. The fallback provider must differ from the primary provider.

## How the required behaviour works

### Supervisor and specialists

1. `retrieve_memory` reads relevant memories for this user and scope before planning.
2. `plan` asks the supervisor for a JSON list of subtasks. Each subtask names one registered specialist.
3. Each `specialist` node runs its own tool-calling loop, then returns a JSON result with `output`, `confidence`, `handoff_question`, and `unresolved_tool_failure`.
4. `review` returns the results to the supervisor. It chooses `finish` or `more_work`; `more_work` may append concrete follow-up subtasks (bounded by `MAX_SUPERVISOR_ROUNDS`, `MAX_SUBTASKS_PER_PLAN`, and `MAX_TOTAL_SUBTASKS`).
5. `synthesize` asks the supervisor for the final answer, including every human clarification.

The supervisor prompt is built from the specialist registry at run time. Adding a specialist means adding one `register_specialist(SpecialistDefinition(...))` entry in `app/agents/builtin.py` (or another module imported at startup). It then appears in the roster, routing validation, tool binding, and model config fallback with no change to the supervisor's core logic:

```python
register_specialist(
    SpecialistDefinition(
        name="editor",
        description="Tightens copy and fixes grammar. Use for final prose edits.",
        system_prompt="You are the editor. Tighten the copy without adding facts.",
        tools=("word_count",),
    )
)
```

The built-in specialists are `researcher`, `coder`, and `writer`. `coder` is configured to use Anthropic while the others use OpenAI, which demonstrates interchangeable providers.

### Tool use

Tools register in `app/tools/registry.py` with a Pydantic argument model. The registry generates provider tool schemas, validates arguments, catches exceptions, enforces a timeout, and returns a JSON result to the model. Built-ins:

- `calculator`: safe arithmetic (`+ - * / // % **`, parentheses); rejects code execution, non-finite results, and huge exponents.
- `word_count`: word count, character count, reading time.
- `current_time`: current time in an IANA timezone.

Tool failures go back to the specialist as `{"ok": false, "error": "..."}`. If the specialist cannot finish without the tool, it sets `unresolved_tool_failure: true`, which triggers a handoff.

### Long-term memory

`MemoryStore` writes the final answer of a **completed** run as one document:

```
Task: <task>
Final answer: <answer>
```

Metadata: `user_id`, `scope` (`user` or `task`), `scope_id` (`user_id` for user scope, `memory_key` for task scope), `run_id`, `kind`, `created_at`. The document ID is deterministic per run and scope, so retries overwrite rather than duplicate. Memories are retrieved before planning, top `MEMORY_TOP_K` by semantic similarity within the same user and scope, and injected into supervisor and specialist prompts.

- Submit with `"memory_scope": "user"` to share context across runs for one user.
- Submit with `"memory_scope": "task"` and `"memory_key": "<project-or-task-key>"` to share context only within that key.
- ChromaDB's default embedding function (`all-MiniLM-L6-v2`) downloads its model on first use. `tokenizers` is pinned below 1.0 because Chroma 1.5.9 calls an API removed in 1.0.
- Memory is best effort for availability: a read or write failure is logged and audited, and the run still completes. Task-scope keys are isolated by Chroma metadata filters.

### Human handoff and resume

A specialist requests human input when any of these happens:

1. Its reported `confidence` is below `CONFIDENCE_THRESHOLD`.
2. It sets a non-empty `handoff_question` (explicit question, even above the threshold).
3. It sets `unresolved_tool_failure: true` after a tool failure it cannot resolve.
4. It returns malformed structured output twice (initial reply plus one repair request). It then records reason `malformed_output`, uses confidence `0.0`, keeps the raw draft for context, and asks for guidance.

Flow:

1. The specialist node stores its output and sets `pending_handoff`.
2. The `handoff` node calls LangGraph's `interrupt(payload)`. LangGraph writes the checkpoint and returns to the engine.
3. The engine persists a `handoffs` row (idempotent deterministic ID), sets the run to `waiting_human`, and writes audit events. For chat runs it pushes a notification to the Redis list `agent:handoffs:<conversation_id>`.
4. A human answers through any surface. `OrchestrationService.respond()` atomically changes the handoff from `pending` to `answered` (`UPDATE ... WHERE status = 'pending'`). A second answer gets `409`.
5. The resume is dispatched as a Celery task carrying the reply. The engine rebuilds the graph on the Postgres checkpointer, calls `Command(resume=reply)`, and the `handoff` node returns the reply.
6. `resolve_handoff` calls the same specialist again with the human reply marked authoritative, stores attempt 2, and continues. It does not ask again for that subtask.
7. The supervisor reviews, synthesizes, memory is written, and the run becomes `completed`.

The checkpoint is the pause. If a worker dies before or after answering, a new worker loads the same thread from `PostgresSaver`. Re-delivering a completed run is a no-op. If a graph already advanced past a resume, a duplicate resume value is ignored and the graph continues from its latest checkpoint.

The handoff payload stored in PostgreSQL and returned by the API contains: `id`, `run_id`, `subtask_id`, `specialist`, `question`, `reason`, `confidence`, `context` (`task`, `subtask`, `draft_output`, memory, earlier results, tool calls, attempt), `status`, `response`, timestamps.

### Async execution and failure handling

- `POST /v1/runs` and `POST /v1/handoffs/{id}/respond` write PostgreSQL first, then enqueue `app.tasks.execute_run` on Celery. The API never runs the graph.
- Celery uses Redis as broker, `acks_late=True`, `reject_on_worker_lost=True`, `worker_prefetch_multiplier=1`, and manual exponential retries for transient errors (`LLMUnavailableError`, malformed supervisor JSON, PostgreSQL operational/pool errors). The durable state is in PostgreSQL, not in Redis.
- LLM calls retry the primary provider, then fall back to the other provider with the configured fallback model. Both failing raises a transient error for Celery.
- Supervisor JSON is repaired once, then fails the step as transient if still invalid. Specialist JSON is repaired once, then becomes a low-confidence handoff.
- Tool failures become structured tool results; unknown tools and invalid tool arguments are handled at the registry.
- If enqueueing a new run fails, the run is marked `failed` with a `dispatch_failed` audit event and the API returns `503`. If enqueueing a resume fails, the handoff is reopened to `pending` and the API returns `503`, so it remains answerable.
- Structured JSON logs on stdout carry `run_id`, `agent`, `subtask_id`, `handoff_id`, `provider`, `model`, `attempt`, `status`, and `duration_ms` where relevant. Every run also has an audit trail in PostgreSQL at `GET /v1/runs/{run_id}/audit`
  (`python -m app.surfaces.cli trace <RUN_ID>`).

## Interaction surfaces

| Surface | Entry | Handoff delivery | Resume |
| --- | --- | --- | --- |
| Chat | `python -m app.surfaces.chat` | Redis list notification fetched through `GET /v1/chat/{conversation_id}/next`; shown as a message | Reply posted to `POST /v1/handoffs/{id}/respond`; client keeps polling the run |
| Batch | `POST /v1/runs` | Persisted in PostgreSQL, visible in `GET /v1/runs/{id}` and `GET /v1/handoffs?status=pending` | `POST /v1/handoffs/{id}/respond` at any later time, then `GET /v1/runs/{id}` |
| Team CLI | `python -m app.surfaces.cli` | `handoffs`, `show-handoff`, `status` | `respond <HANDOFF_ID> "<text>" [--wait]` |
| Extension | `extension/` unpacked in Chrome | Popup polls the run, shows the pending handoff card and context | Popup posts the reply; state survives popup closes via `chrome.storage.local` and the run ID |

All surfaces use the same bearer token (`Authorization: Bearer <API_AUTH_TOKEN>`). The API returns `409` on a duplicate handoff answer, so two surfaces cannot resume the same handoff twice. The chat notification is only a delivery hint; the durable handoff stays in PostgreSQL and remains answerable from batch or CLI even if the chat client disconnects.

### Chat client

```bash
python -m app.surfaces.chat --user-id alice --conversation-id e2e-launch-note
```

Type a task at `You>`. If a handoff triggers, the client long-polls the chat queue, prints the specialist's question and draft context at `You (handoff)>`, posts the reply, and keeps polling until the final answer. If the Redis notification is lost, the client falls back to the run's pending handoffs after the long poll returns empty. `/quit` exits. The client connects to `AGENT_API_URL` (default `http://localhost:8000`) with `API_AUTH_TOKEN` from `.env` unless `--token` is given.

### Batch API and internal CLI

Submit without a connected client:

```bash
curl -sS -X POST http://localhost:8000/v1/runs \
  -H "Authorization: Bearer $API_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "task": "Using what I told you about the audience, write a 70-word launch note ...",
    "user_id": "alice",
    "channel": "api",
    "memory_scope": "task",
    "memory_key": "launch-q4"
  }'
# 202 {"run_id":"<RUN_ID>","status":"queued"}
```

Later, by run ID:

```bash
curl -sS http://localhost:8000/v1/runs/<RUN_ID> -H "Authorization: Bearer $API_AUTH_TOKEN"
# status: waiting_human, handoffs: [{ id: <HANDOFF_ID>, question: "...", status: "pending", ... }]

curl -sS 'http://localhost:8000/v1/handoffs?status=pending' -H "Authorization: Bearer $API_AUTH_TOKEN"
curl -sS http://localhost:8000/v1/handoffs/<HANDOFF_ID> -H "Authorization: Bearer $API_AUTH_TOKEN"

curl -sS -X POST http://localhost:8000/v1/handoffs/<HANDOFF_ID>/respond \
  -H "Authorization: Bearer $API_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"response":"Annual plans can be refunded within 14 days of purchase."}'
# 202 answered; the worker resumes the run

curl -sS http://localhost:8000/v1/runs/<RUN_ID> -H "Authorization: Bearer $API_AUTH_TOKEN"
# status: completed, final_answer: "...", handoffs[0].status: "answered"
```

The batch task and the chat task above use different memory scopes so they are independent. Use `memory_scope: "user"` to share memory across both paths for the same `user_id`.

The same steps through the internal CLI:

```bash
python -m app.surfaces.cli submit "$(cat examples/task.txt)" --user-id alice --channel api --memory-scope task --memory-key launch-q4
# run: <RUN_ID>  status: queued

python -m app.surfaces.cli status <RUN_ID>
# status: waiting_human
# Pending handoffs:
#   <HANDOFF_ID>  [writer]  <question>

python -m app.surfaces.cli handoffs --status pending
python -m app.surfaces.cli show-handoff <HANDOFF_ID>
python -m app.surfaces.cli respond <HANDOFF_ID> "Annual plans can be refunded within 14 days of purchase." --wait
python -m app.surfaces.cli trace <RUN_ID>
```

### Chrome extension widget

1. Open `chrome://extensions`, enable Developer mode, choose **Load unpacked**, and select the `extension/` directory.
2. Open the Relay popup. Click the settings icon and set:
   - API URL: `http://localhost:8000`
   - Bearer token: your `API_AUTH_TOKEN`
   - User ID: for example `alice`
3. Submit a task. The popup posts `channel: "extension"` to `POST /v1/runs`, polls the run, shows a handoff card with the question and expandable context, and posts the reply. Closing the popup does not stop the Celery worker; reopening restores the run ID and messages from `chrome.storage.local` and resumes polling.
4. If the run finishes while the popup is closed, reopening shows the stored final answer or fetches the latest run.

Browser concerns handled in the API layer:

- CORS middleware allows the regex pattern (default: `chrome-extension://*` and localhost origins) or exact origins from `CORS_ALLOW_ORIGINS`, with `Authorization` and `Content-Type` headers.
- Auth uses `Authorization: Bearer`, not cookies, so `allow_credentials` stays off.
- `extension/manifest.json` grants host access to `http://localhost/*` and `http://127.0.0.1/*`. For a remote API, add its origin to `host_permissions` and to `CORS_ALLOW_ORIGINS` (or the regex), and serve over HTTPS.
- The token and conversation are stored in `chrome.storage.local` in plain text. This is suitable for an internal tool, not for shared or untrusted machines. There is no separate end-user login.

`extension/` is plain HTML/CSS/JS with no build step. It contains no inline scripts, uses safe DOM text nodes for model output, has visible focus states and labels, and respects `prefers-reduced-motion`.

For browser testing without loading it as an extension, serve `extension/` over HTTP and open `popup.html`. When `chrome.storage` is not present, the popup uses `localStorage`, then an in-memory fallback if `localStorage` is blocked. Point the API URL at the server origin and enter a bearer token in Settings. A committed Playwright test covers this fallback and the popup layout and state fixes against a local mock API: `python e2e/popup_browser.py`. See [e2e/README.md](e2e/README.md).

## End-to-end example

The example task is in `examples/task.txt`. It needs two specialists (researcher for the cost plus calculator tool, writer for the note), a memory lookup from the previous turn, and a human handoff for the refund policy that is not in the task or memory.

Run the chat client from the project root with the API and worker running:

```bash
python -m app.surfaces.chat --user-id alice --conversation-id e2e-launch-note
```

Then enter this first turn to seed memory:

```
You> Remember this for the next note: our audience is operations leads, and they prefer short, practical notes with concrete numbers.
```

Wait for `Agent>` to finish. Then enter the example task:

```
You> Using what I told you about the audience, write a launch note of about 70 words for our new analytics add-on. Include the projected monthly cost for 50 users at $0.40 per user, calculated with the calculator. State our refund window for annual plans. If you do not know the refund window, ask me instead of guessing.
```

Illustrative transcript (model wording, handoff timing, and whether the model is unsure vary by run; the state transitions and IDs come from the real control flow):

```
[run] <RUN_ID> queued asynchronously
[status] queued
[status] running
[status] waiting_human

[handoff] writer needs your input (low confidence)
Question: I am only 40% confident in this result. Please confirm the refund window for annual plans.
Draft: Launch note: ... $20.00 per month for 50 users ... Refund window needs confirmation.

You (handoff)> Annual plans can be refunded within 14 days of purchase. Keep the note under 75 words.
[handoff] answered; run <RUN_ID> is resuming.
[status] running
[status] completed

Agent> Launch note: ... 50 users ... $20.00 per month ... annual plans can be refunded within 14 days of purchase.
```

What this run exercised:

- **Delegation to two specialists:** supervisor plan has a `researcher` subtask and a `writer` subtask; a third `coder` is registered and available for code or arithmetic follow-ups.
- **Tool call:** the researcher calls `calculator` with `50 * 0.40`; the tool record is in `agent_outputs.tool_calls` and the audit trail.
- **Memory retrieval:** the first turn's final answer was written to user-scoped ChromaDB memory; the second run retrieves it before planning and passes it into prompts.
- **Handoff with resume:** the writer's low confidence persists a handoff, pauses the LangGraph thread, sends the question through the chat API, takes the reply, and resumes on a checkpoint.

The live path is not forced. A model could state a made-up policy with high confidence and finish without asking. The prompt tells specialists not to invent policies and to ask when key facts are missing, but a model can still be wrong. The deterministic test suite uses a scripted LLM to force the handoff so the control flow is always exercised by tests.

### The same handoff in batch and CLI

The chat example's handoff is one PostgreSQL row with id `<HANDOFF_ID>`. In the **batch** path, the same row is what `GET /v1/runs/<RUN_ID>` returns under `handoffs` and what `GET /v1/handoffs?status=pending` lists after the worker has paused. No chat client needs to be connected. Answering with `POST /v1/handoffs/<HANDOFF_ID>/respond` resumes the same checkpoint; the chat client, if it is still waiting, then sees the run continue.

In the **CLI**, the same row appears in `agentctl handoffs --status pending`, `agentctl show-handoff <HANDOFF_ID>`, and `agentctl status <RUN_ID>`; `agentctl respond <HANDOFF_ID> "..." --wait` is the same `respond` call. Because the `pending -> answered` transition is atomic, the first surface to answer wins and every other surface gets `409` or reads the handoff as `answered`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Current suite: **18 tests**. Coverage:

- `tests/test_routing.py`: supervisor plans two subtasks, a specialist calls a tool, the reviewer asks for a `coder` follow-up, synthesis, memory read and write, roster generation, and registering a new `editor` specialist without changing supervisor code.
- `tests/test_handoff.py`: low-confidence handoff pauses at an interrupt, a fresh `RunEngine`/graph resumes from the same checkpoint after a simulated worker restart, the human reply reaches the specialist and synthesis, output attempts are versioned, duplicate answers conflict, re-delivery is a no-op, and unresolved tool failures trigger handoff. Uses LangGraph `InMemorySaver` for fast tests.
- `tests/test_memory.py`: real ChromaDB `EphemeralClient` with an offline deterministic embedding function; user-scope isolation, task-scope isolation, deterministic overwrite.
- `tests/test_tools.py`: typed arguments, unknown tools, invalid input, code-injection rejection, structured runtime errors, timeout.
- `tests/test_llm_fallback.py`: primary retries, fallback to the other provider, and exhausted failures.
- `tests/test_malformed_output.py`: one repair attempt for an invalid supervisor plan, and malformed specialist output twice becoming a human handoff.
- `tests/test_api.py`: bearer auth, CORS preflight for a `chrome-extension://` origin, blocked origin, chat queue delivery, pending handoff listing, answering, `409`, resume, final run retrieval, and audit trace.

The tests use in-memory doubles for PostgreSQL, Redis, ChromaDB, and the LLM so they need no Docker or API keys.

GitHub Actions runs on every push and pull request (`.github/workflows/ci.yml`). The `checks` job installs `requirements-dev.txt`, compiles `app`, `tests`, and `e2e`, checks `extension/popup.js` with `node --check`, and runs `pytest -q`. A separate `chat-handoff-e2e` job starts the Docker Compose services, waits for ChromaDB, and runs `python e2e/chat_handoff.py` with the local stub; it needs no API keys. The popup browser test is not part of CI because it needs Chromium from Playwright, and the live LLM smoke test is not part of CI because it needs live provider keys.

### Real-service end-to-end check

The check in `e2e/chat_handoff.py` is separate from `pytest` and is not collected by the fast suite. It runs in the separate `chat-handoff-e2e` job in `.github/workflows/ci.yml` on every push and pull request. It needs the PostgreSQL, Redis and ChromaDB services from `docker compose up -d --wait`, plus a local virtualenv. It starts the real API and Celery worker, uses a local OpenAI-compatible stub, and needs no API keys. It runs the real chat client through memory write, memory retrieval, `calculator`, a writer handoff, and checkpoint resume. See [e2e/README.md](e2e/README.md).

```bash
docker compose up -d --wait
python e2e/chat_handoff.py
```

It passes when it prints `PASS e2e chat handoff`.

For a live check of the two provider adapters without the rest of the stack, run:

```bash
python e2e/llm_smoke.py
```

It reads `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` from the environment or `.env`. A missing key prints a clear `SKIP` line; a failed live call prints `FAIL` and exits with code 1. This live check is not part of pytest or CI. See [e2e/README.md](e2e/README.md).

### Popup browser test against a mock API

The check in `e2e/popup_browser.py` is separate from `pytest` and is not collected by the fast suite or run by CI. It uses Playwright headless Chromium, serves `extension/` from a local mock API server, and drives the popup at 380x590 without loading it as an extension or using `chrome.storage`. It needs no API keys or Docker services. It covers handoff and settings layout (including long scrolling handoffs), polling stability, reply and reload restore, `409` already-answered handling, auth-blocked persistence and token recovery, failed submit restore/focus, New Task confirmation, failed run and direct completion, and the blocked-`localStorage` memory fallback. See [e2e/README.md](e2e/README.md).

```bash
pip install -r requirements-e2e.txt
python -m playwright install chromium
python e2e/popup_browser.py
```

On Linux with missing Chromium shared libraries, also run `python -m playwright install-deps chromium`. It passes when it prints `PASS popup browser checks`.

## Notes and limits

- This is a reference implementation, not a hardened multi-tenant service. There is one shared bearer token, no per-user authorization on run IDs, no rate limiting, no TLS, and no secret manager.
- `memory` is written only after a completed run, not for failed or paused runs. Retrieval failure never blocks a run.
- Tool timeouts run tools in a worker thread. Python cannot kill the thread; slow tools should be moved to a subprocess if they need a hard stop.
- ChromaDB defaults to its local ONNX MiniLM embedding model. First use may take time while the model is downloaded and cached.
- Every worker process opens its own PostgreSQL connection for `PostgresSaver`; scale workers horizontally against the same database. Each process should run one Celery worker with a small concurrency value; `PostgresSaver` sync connections are not shared across processes.
- `docker compose up -d` starts the supported local topology. A Docker daemon is not required for the unit and API tests.
