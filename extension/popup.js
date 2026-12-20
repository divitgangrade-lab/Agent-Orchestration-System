"use strict";

class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

const STORAGE_SETTINGS = "relay.settings.v1";
const STORAGE_STATE = "relay.state.v1";
const DEFAULT_SETTINGS = {
  apiUrl: "http://localhost:8000",
  token: "change-me",
  userId: "extension-user",
};

const emptyState = () => ({
  runId: null,
  messages: [],
  handoff: null,
  shownHandoffId: null,
  done: false,
  authBlocked: false,
  status: "Ready",
  tone: "idle",
});

const el = (id) => document.getElementById(id);
const ui = {
  statusText: el("statusText"),
  newTaskBtn: el("newTaskBtn"),
  settingsToggle: el("settingsToggle"),
  settingsPanel: el("settingsPanel"),
  apiUrl: el("apiUrl"),
  apiToken: el("apiToken"),
  userId: el("userId"),
  settingsError: el("settingsError"),
  saveSettingsBtn: el("saveSettingsBtn"),
  thread: el("thread"),
  handoffCard: el("handoffCard"),
  handoffKicker: el("handoffKicker"),
  handoffQuestion: el("handoffQuestion"),
  handoffContext: el("handoffContext"),
  handoffError: el("handoffError"),
  handoffReply: el("handoffReply"),
  sendReplyBtn: el("sendReplyBtn"),
  taskForm: el("taskForm"),
  taskInput: el("taskInput"),
  sendTaskBtn: el("sendTaskBtn"),
};

const chromeStorage =
  typeof chrome !== "undefined" && chrome.storage && chrome.storage.local
    ? chrome.storage.local
    : null;

// Fallback for opening popup.html directly on a web server (no chrome.storage).
// Keep a memory copy so the popup also works when localStorage is unavailable.
const memoryStorage = new Map();

const storage = {
  async get(keys) {
    if (chromeStorage) return chromeStorage.get(keys);
    const out = {};
    for (const key of keys) {
      try {
        const raw = localStorage.getItem(key);
        if (raw) {
          out[key] = JSON.parse(raw);
          continue;
        }
      } catch (_) {
        // Storage can be blocked in some embeds; use the memory copy below.
      }
      if (memoryStorage.has(key)) out[key] = JSON.parse(JSON.stringify(memoryStorage.get(key)));
    }
    return out;
  },
  async set(values) {
    if (chromeStorage) return chromeStorage.set(values);
    for (const [key, value] of Object.entries(values)) {
      const snapshot = JSON.parse(JSON.stringify(value));
      memoryStorage.set(key, snapshot);
      try {
        localStorage.setItem(key, JSON.stringify(snapshot));
      } catch (_) {
        // The memory copy still keeps this page working for the session.
      }
    }
  },
};

let settings = { ...DEFAULT_SETTINGS };
let state = emptyState();
let busy = false;
let pollTimer = null;
let pollSeq = 0;

function newElement(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function setStatus(text, tone = "idle") {
  state.status = text;
  state.tone = tone;
  ui.statusText.textContent = text;
  ui.statusText.dataset.tone = tone;
}

function persistState() {
  return storage.set({ [STORAGE_STATE]: state }).catch(() => {});
}

function addMessage(role, text, options = {}) {
  state.messages.push({
    role,
    text: String(text || ""),
    kind: options.kind || null,
    tone: options.tone || null,
    meta: options.meta || null,
  });
}

function friendlyError(error) {
  if (error instanceof ApiError) return error.message;
  return "Something went wrong. Please try again.";
}

async function api(path, options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 20000);
  const headers = { Authorization: `Bearer ${settings.token}`, ...(options.headers || {}) };
  if (options.body) headers["Content-Type"] = "application/json";
  try {
    const response = await fetch(settings.apiUrl.replace(/\/+$/, "") + path, {
      ...options,
      headers,
      signal: controller.signal,
    });
    if (response.status === 204) return null;
    let body = null;
    try {
      body = await response.json();
    } catch (_) {
      body = null;
    }
    if (!response.ok) {
      let detail = `Request failed (${response.status})`;
      if (body && body.detail) {
        detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
      if (response.status === 401) {
        detail = "Authentication failed. Check the bearer token in Settings.";
      }
      throw new ApiError(detail, response.status);
    }
    return body;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error && error.name === "AbortError") {
      throw new ApiError("The API did not respond in time.", 0);
    }
    throw new ApiError("Cannot reach the API. Check the URL and that the server is running.", 0);
  } finally {
    clearTimeout(timer);
  }
}

/* Rendering ---------------------------------------------------------------- */

function renderThread() {
  ui.thread.replaceChildren();
  if (state.messages.length === 0) {
    const empty = newElement("div", "empty-state");
    empty.append(
      newElement("p", "empty-title", "A task, then a conversation."),
      newElement(
        "p",
        "empty-copy",
        "If the system is unsure, it pauses and asks you here. Runs keep going when this popup closes."
      )
    );
    ui.thread.append(empty);
    return;
  }

  for (const message of state.messages) {
    if (message.role === "system") {
      const node = newElement("div", "msg msg-system", message.text);
      if (message.tone) node.dataset.tone = message.tone;
      ui.thread.append(node);
      continue;
    }
    const node = newElement("div", `msg msg-${message.role}`);
    if (message.role === "agent") {
      node.append(newElement("span", "msg-meta", "Agent"));
    } else if (message.role === "handoff") {
      node.append(newElement("span", "msg-meta", message.meta || "Human input needed"));
    }
    node.append(document.createTextNode(message.text));
    ui.thread.append(node);
  }
  ui.thread.scrollTop = ui.thread.scrollHeight;
}

function renderHandoff() {
  const handoff = state.handoff;
  document.body.classList.toggle("has-handoff", Boolean(handoff));
  ui.handoffCard.hidden = !handoff;
  if (!handoff) {
    ui.handoffError.hidden = true;
    return;
  }

  ui.handoffKicker.textContent = `Human input needed · ${handoff.specialist || "specialist"}`;
  ui.handoffQuestion.textContent = handoff.question || "";

  const context = handoff.context || {};
  const parts = [];
  if (context.subtask) parts.push(`Subtask:\n${context.subtask}`);
  if (context.draft_output) parts.push(`Draft:\n${context.draft_output}`);
  if (Array.isArray(context.memory) && context.memory.length) {
    parts.push(`Memory:\n- ${context.memory.join("\n- ")}`);
  }
  if (Array.isArray(context.previous_results) && context.previous_results.length) {
    parts.push(
      `Earlier results:\n${context.previous_results
        .map((item) => `[${item.specialist}] ${item.output}`)
        .join("\n\n")}`
    );
  }
  if (Array.isArray(context.tool_calls) && context.tool_calls.length) {
    parts.push(
      `Tools:\n${context.tool_calls
        .map((call) => `${call.name}: ${call.ok ? "ok" : call.error || "failed"}`)
        .join("\n")}`
    );
  }
  ui.handoffContext.textContent = parts.join("\n\n") || "No extra context was supplied.";
}

function renderControls() {
  const taskLocked = busy || (Boolean(state.runId) && !state.done);
  ui.sendTaskBtn.disabled = taskLocked;
  ui.taskInput.disabled = taskLocked;
  ui.sendReplyBtn.disabled = busy;
  ui.handoffReply.disabled = busy;
  ui.newTaskBtn.disabled = busy;
  ui.saveSettingsBtn.disabled = busy;
}

function render() {
  renderThread();
  renderHandoff();
  renderControls();
}

/* Polling ------------------------------------------------------------------ */

function stopPolling() {
  if (pollTimer) {
    clearTimeout(pollTimer);
    pollTimer = null;
  }
  pollSeq += 1;
}

function schedulePoll(delay) {
  stopPolling();
  const seq = pollSeq;
  pollTimer = setTimeout(() => {
    pollTimer = null;
    pollRun(seq);
  }, delay);
}

async function pollRun(seq) {
  if (seq !== pollSeq || !state.runId || state.done) return;
  const runId = state.runId;
  try {
    const run = await api(`/v1/runs/${encodeURIComponent(runId)}`);
    if (seq !== pollSeq || state.runId !== runId) return;
    await applyRun(run);
  } catch (error) {
    if (seq !== pollSeq) return;
    await handlePollError(error);
  }
}

async function handlePollError(error) {
  if (error.status === 404) {
    state.done = true;
    state.handoff = null;
    state.authBlocked = false;
    if (!state.messages.some((message) => message.kind === "missing")) {
      addMessage("system", "This run could not be found. It may belong to another API server.", {
        kind: "missing",
        tone: "error",
      });
    }
    setStatus("Run not found", "error");
    await persistState();
    render();
    return;
  }
  if (error.status === 401) {
    state.authBlocked = true;
    if (!state.messages.some((message) => message.kind === "auth")) {
      addMessage("system", error.message, { kind: "auth", tone: "error" });
    }
    setStatus("Authentication failed", "error");
    await persistState();
    render();
    return;
  }
  setStatus("Reconnecting…", "active");
  schedulePoll(3000);
}

async function applyRun(run) {
  state.authBlocked = false;
  if (run.status === "completed") {
    if (!state.messages.some((message) => message.kind === "final")) {
      addMessage("agent", run.final_answer || "The run finished without an answer.", {
        kind: "final",
      });
    }
    state.handoff = null;
    state.done = true;
    setStatus("Done", "done");
    await persistState();
    render();
    return;
  }

  if (run.status === "failed") {
    if (!state.messages.some((message) => message.kind === "failure")) {
      addMessage("system", run.error || "The run failed.", { kind: "failure", tone: "error" });
    }
    state.handoff = null;
    state.done = true;
    setStatus("Run failed", "error");
    await persistState();
    render();
    return;
  }

  const pending = (run.handoffs || []).find((handoff) => handoff.status === "pending");
  if (pending) {
    const unchanged =
      state.shownHandoffId === pending.id &&
      state.handoff &&
      state.handoff.id === pending.id &&
      state.status === "Waiting for you" &&
      state.tone === "waiting";
    if (state.shownHandoffId !== pending.id) {
      state.shownHandoffId = pending.id;
      addMessage("handoff", pending.question, {
        kind: "handoff",
        meta: `${pending.specialist} · needs your reply`,
      });
      ui.handoffReply.value = "";
      ui.handoffError.hidden = true;
    }
    state.handoff = pending;
    if (!unchanged) {
      setStatus("Waiting for you", "waiting");
      await persistState();
      render();
    }
    schedulePoll(3000);
    return;
  }

  const nextStatus = run.status === "queued" ? "Queued" : "Working…";
  const unchanged =
    !state.handoff && state.status === nextStatus && state.tone === "active";
  state.handoff = null;
  if (!unchanged) {
    setStatus(nextStatus, "active");
    await persistState();
    render();
  }
  schedulePoll(run.status === "queued" ? 900 : 1400);
}

/* Actions ------------------------------------------------------------------ */

async function submitTask(event) {
  event.preventDefault();
  if (busy) return;
  const task = ui.taskInput.value.trim();
  if (!task) {
    ui.taskInput.focus();
    return;
  }
  stopPolling();
  const seq = pollSeq;
  busy = true;
  state = emptyState();
  state.messages.push({ role: "user", text: task, kind: null, tone: null, meta: null });
  ui.taskInput.value = "";
  setStatus("Submitting…", "active");
  render();
  let shouldRefocusTask = false;

  try {
    const result = await api("/v1/runs", {
      method: "POST",
      body: JSON.stringify({
        task,
        user_id: settings.userId || DEFAULT_SETTINGS.userId,
        channel: "extension",
        memory_scope: "user",
      }),
    });
    if (seq !== pollSeq) return;
    state.runId = result.run_id;
    setStatus("Queued", "active");
    await persistState();
    render();
    schedulePoll(250);
  } catch (error) {
    if (seq !== pollSeq) return;
    addMessage("system", friendlyError(error), { tone: "error" });
    setStatus("Could not submit", "error");
    if (!state.runId) ui.taskInput.value = task;
    shouldRefocusTask = !state.runId;
    await persistState();
    render();
  } finally {
    busy = false;
    renderControls();
    if (shouldRefocusTask) ui.taskInput.focus();
  }
}

async function sendReply() {
  if (busy || !state.handoff) return;
  const reply = ui.handoffReply.value.trim();
  if (!reply) {
    ui.handoffReply.focus();
    return;
  }
  const handoff = state.handoff;
  busy = true;
  ui.handoffError.hidden = true;
  renderControls();

  try {
    await api(`/v1/handoffs/${encodeURIComponent(handoff.id)}/respond`, {
      method: "POST",
      body: JSON.stringify({ response: reply }),
    });
    addMessage("user", reply, { kind: "reply" });
    state.handoff = null;
    ui.handoffReply.value = "";
    setStatus("Resuming…", "active");
    await persistState();
    render();
    schedulePoll(300);
  } catch (error) {
    if (error.status === 409) {
      addMessage("system", "That handoff was already answered. Refreshing the run…", {
        kind: "info",
      });
      state.handoff = null;
      ui.handoffReply.value = "";
      await persistState();
      render();
      schedulePoll(150);
    } else {
      ui.handoffError.textContent = friendlyError(error);
      ui.handoffError.hidden = false;
    }
  } finally {
    busy = false;
    renderControls();
  }
}

async function startNewTask() {
  if (busy) return;
  if (state.runId && !state.done) {
    const confirmed = window.confirm(
      "Start a new task? The current run keeps going on the server and stays answerable by run ID."
    );
    if (!confirmed) return;
  }
  stopPolling();
  state = emptyState();
  await persistState();
  setStatus("Ready", "idle");
  render();
  ui.taskInput.focus();
}

/* Settings ----------------------------------------------------------------- */

function showSettingsError(message) {
  ui.settingsError.textContent = message;
  ui.settingsError.hidden = false;
}

function toggleSettings(force) {
  const open = typeof force === "boolean" ? force : ui.settingsPanel.hidden;
  ui.settingsPanel.hidden = !open;
  document.body.classList.toggle("settings-open", open);
  ui.settingsToggle.setAttribute("aria-expanded", String(open));
  if (open) {
    ui.apiUrl.value = settings.apiUrl;
    ui.apiToken.value = settings.token;
    ui.userId.value = settings.userId;
    ui.settingsError.hidden = true;
    ui.apiUrl.focus();
  }
}

async function saveSettings() {
  const apiUrl = ui.apiUrl.value.trim().replace(/\/+$/, "");
  const token = ui.apiToken.value.trim();
  const userId = ui.userId.value.trim() || DEFAULT_SETTINGS.userId;

  let parsed;
  try {
    parsed = new URL(apiUrl);
  } catch (_) {
    showSettingsError("Enter a valid API URL, for example http://localhost:8000.");
    return;
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    showSettingsError("The API URL must start with http:// or https://.");
    return;
  }
  if (!token) {
    showSettingsError("Enter the API bearer token.");
    return;
  }

  const urlChanged = apiUrl !== settings.apiUrl;
  settings = { apiUrl, token, userId };
  await storage.set({ [STORAGE_SETTINGS]: settings });
  ui.settingsError.hidden = true;
  toggleSettings(false);

  if (urlChanged) {
    stopPolling();
    state = emptyState();
    await persistState();
    setStatus("Ready", "idle");
    render();
  } else if (state.runId && !state.done) {
    state.authBlocked = false;
    setStatus("Restoring…", "active");
    await persistState();
    schedulePoll(100);
  }
}

/* Boot --------------------------------------------------------------------- */

function bindEvents() {
  ui.taskForm.addEventListener("submit", submitTask);
  ui.sendReplyBtn.addEventListener("click", sendReply);
  ui.newTaskBtn.addEventListener("click", startNewTask);
  ui.settingsToggle.addEventListener("click", () => toggleSettings());
  ui.saveSettingsBtn.addEventListener("click", saveSettings);

  ui.taskInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      ui.taskForm.requestSubmit();
    }
  });
  ui.handoffReply.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      sendReply();
    }
  });
}

async function init() {
  bindEvents();
  const stored = await storage.get([STORAGE_SETTINGS, STORAGE_STATE]).catch(() => ({}));
  settings = { ...DEFAULT_SETTINGS, ...(stored[STORAGE_SETTINGS] || {}) };
  state = { ...emptyState(), ...(stored[STORAGE_STATE] || {}) };
  if (!Array.isArray(state.messages)) state.messages = [];
  setStatus(state.status || "Ready", state.tone || "idle");
  render();
  if (state.runId && !state.done) {
    if (state.authBlocked) {
      // Keep the auth error visible. Saving a new token retries the run.
      renderControls();
    } else {
      setStatus("Restoring…", "active");
      renderControls();
      schedulePoll(0);
    }
  }
}

init().catch((error) => {
  setStatus("Widget error", "error");
  ui.thread.replaceChildren();
  ui.thread.append(
    newElement("div", "msg msg-system", error instanceof Error ? error.message : String(error))
  );
});
