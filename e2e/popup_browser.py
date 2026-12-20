"""Browser test for the Chrome extension popup against a mock API.

This is a standalone Playwright check. It is separate from the fast pytest suite
and is not collected by pytest or run by CI. It loads the real popup files over
HTTP, without extension APIs, at the popup's fixed 380x590 viewport.

Setup and run:

    pip install -r requirements-e2e.txt
    python -m playwright install chromium
    python e2e/popup_browser.py

On Linux, if Chromium reports missing shared libraries, run
``python -m playwright install-deps chromium`` as well.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from playwright.sync_api import Error as PlaywrightError  # noqa: E402
from playwright.sync_api import Page, sync_playwright  # noqa: E402

from e2e.popup_mock_api import (  # noqa: E402
    DIRECT_ANSWER,
    FAILED_ERROR,
    FINAL_ANSWER,
    HANDOFF_QUESTION,
    TOKEN,
    PopupMockServer,
)

VIEWPORT = {"width": 380, "height": 590}
POPUP_HEIGHT = 590.0
POPUP_WIDTH = 380.0
LONG_TASK = "long handoff question with lots of context"
NORMAL_TASK = "Write a launch note for operations leads."
REPLY = "Annual plans can be refunded within 14 days of purchase."


class BrowserSetupError(RuntimeError):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def wait_status(page: Page, text: str, timeout: int = 10000) -> None:
    page.wait_for_function(
        "(text) => document.querySelector('#statusText').textContent === text",
        arg=text,
        timeout=timeout,
    )


def wait_handoff(page: Page, timeout: int = 10000) -> None:
    page.wait_for_selector("#handoffCard:not([hidden])", state="visible", timeout=timeout)
    page.wait_for_timeout(150)


def page_state(page: Page) -> dict[str, Any]:
    return page.evaluate(
        """() => ({
          status: document.querySelector('#statusText').textContent,
          tone: document.querySelector('#statusText').dataset.tone,
          bodyClass: document.body.className,
          handoffHidden: document.querySelector('#handoffCard').hidden,
          handoffKicker: document.querySelector('#handoffKicker').textContent,
          handoffQuestion: document.querySelector('#handoffQuestion').textContent,
          taskValue: document.querySelector('#taskInput').value,
          taskDisabled: document.querySelector('#taskInput').disabled,
          focused: document.activeElement ? document.activeElement.id : '',
          composerDisplay: getComputedStyle(document.querySelector('#taskForm')).display,
          messages: [...document.querySelectorAll('#thread .msg')].map((node) => ({
            cls: node.className,
            tone: node.dataset.tone || null,
            text: node.textContent.trim(),
          })),
          stored: (() => { try { return JSON.parse(localStorage.getItem('relay.state.v1') || 'null'); } catch (_) { return null; } })(),
          storedSettings: (() => { try { return JSON.parse(localStorage.getItem('relay.settings.v1') || 'null'); } catch (_) { return null; } })(),
        })"""
    )


def layout_snapshot(page: Page) -> dict[str, Any]:
    return page.evaluate(
        """() => {
          const box = (selector) => {
            const el = document.querySelector(selector);
            if (!el) return null;
            const r = el.getBoundingClientRect();
            const cs = getComputedStyle(el);
            return {
              top: r.top, bottom: r.bottom, left: r.left, right: r.right,
              width: r.width, height: r.height,
              visible: cs.display !== 'none' && cs.visibility !== 'hidden' && r.width > 0 && r.height > 0,
              display: cs.display,
              scrollHeight: el.scrollHeight, clientHeight: el.clientHeight,
            };
          };
          const toggle = document.querySelector('#settingsToggle').getBoundingClientRect();
          const hit = document.elementFromPoint(toggle.left + toggle.width / 2, toggle.top + toggle.height / 2);
          const bodyRect = document.body.getBoundingClientRect();
          return {
            body: {
              width: bodyRect.width, height: bodyRect.height,
              scrollHeight: document.body.scrollHeight, clientHeight: document.body.clientHeight,
            },
            viewport: { width: window.innerWidth, height: window.innerHeight },
            topArea: box('.top-area'), topbar: box('.topbar'),
            settings: box('#settingsPanel'), thread: box('#thread'),
            handoff: box('#handoffCard'), handoffScroll: box('.handoff-scroll'),
            reply: box('#handoffReply'), sendReply: box('#sendReplyBtn'),
            saveSettings: box('#saveSettingsBtn'), composer: box('#taskForm'),
            toggleHitsButton: Boolean(hit && hit.closest && hit.closest('#settingsToggle')),
          };
        }"""
    )


def assert_inside_popup(box: dict[str, Any] | None, label: str, *, required: bool = True) -> None:
    if box is None or not box.get("visible"):
        check(not required, f"{label} is not visible")
        return
    tolerance = 0.75
    check(box["top"] >= -tolerance, f"{label} starts above the popup: {box['top']:.1f}")
    check(box["bottom"] <= POPUP_HEIGHT + tolerance, f"{label} is cut off at the bottom: {box['bottom']:.1f}")
    check(box["left"] >= -tolerance, f"{label} starts left of the popup: {box['left']:.1f}")
    check(box["right"] <= POPUP_WIDTH + tolerance, f"{label} is cut off on the right: {box['right']:.1f}")


def assert_layout(page: Page, *, settings_open: bool, handoff: bool = True, long: bool = False) -> dict[str, Any]:
    snap = layout_snapshot(page)
    check(abs(snap["viewport"]["width"] - POPUP_WIDTH) <= 1, f"unexpected viewport width: {snap['viewport']}")
    check(abs(snap["viewport"]["height"] - POPUP_HEIGHT) <= 1, f"unexpected viewport height: {snap['viewport']}")
    check(snap["body"]["scrollHeight"] <= POPUP_HEIGHT + 1, f"body overflows: {snap['body']}")
    check(snap["toggleHitsButton"], "something covers the Settings button")
    topbar = snap["topbar"]
    top_area = snap["topArea"]
    check(topbar is not None and top_area is not None, "header is missing")
    check(top_area["bottom"] >= topbar["height"] - 1, "header wrapper shrank under the topbar")
    check(topbar["bottom"] <= 70, f"topbar grew unexpectedly: {topbar}")

    if settings_open:
        assert_inside_popup(snap["settings"], "Settings panel")
        settings = snap["settings"]
        save = snap["saveSettings"]
        check(settings is not None and save is not None, "settings controls are missing")
        check(save["bottom"] <= settings["bottom"] + 0.75, "Save settings is outside the visible panel")

    if handoff:
        check(snap["composer"]["display"] == "none", "task composer is visible during a handoff")
        assert_inside_popup(snap["handoff"], "Handoff card")
        assert_inside_popup(snap["reply"], "Reply box")
        assert_inside_popup(snap["sendReply"], "Send reply button")
        assert_inside_popup(snap["handoffScroll"], "Handoff scroll area")
        if settings_open:
            check(snap["thread"]["display"] == "none", "thread should be hidden while settings and handoff are open")
        else:
            check(snap["thread"]["display"] != "none", "thread should be visible when settings are closed")
            assert_inside_popup(snap["thread"], "Thread")
        if long:
            scroll = snap["handoffScroll"]
            check(
                scroll["scrollHeight"] > scroll["clientHeight"],
                "long handoff content should scroll inside the handoff card",
            )
    return snap


def open_settings(page: Page) -> None:
    if page.locator("#settingsPanel").is_hidden():
        page.locator("#settingsToggle").click(timeout=5000)
    page.wait_for_function("() => !document.querySelector('#settingsPanel').hidden")


def save_settings(page: Page) -> None:
    page.locator("#saveSettingsBtn").click(timeout=5000)
    page.wait_for_function("() => document.querySelector('#settingsPanel').hidden")


def configure_settings(page: Page, base_url: str, *, token: str = TOKEN, user_id: str = "alice") -> None:
    open_settings(page)
    page.locator("#apiUrl").fill(base_url)
    page.locator("#apiToken").fill(token)
    page.locator("#userId").fill(user_id)
    save_settings(page)


def set_token(page: Page, token: str) -> None:
    open_settings(page)
    page.locator("#apiToken").fill(token)
    save_settings(page)


def submit_task(page: Page, task: str) -> None:
    page.locator("#taskInput").fill(task)
    page.locator("#sendTaskBtn").click(timeout=5000)


def new_task(page: Page, *, accept_dialog: bool = False) -> list[str]:
    # Capture the native confirm prompt without blocking the Playwright event loop.
    page.evaluate(
        """(accept) => {
          window.__newTaskDialogs = [];
          window.__newTaskAccept = accept;
          if (!window.__newTaskPatched) {
            window.confirm = (message) => {
              window.__newTaskDialogs.push(String(message));
              return Boolean(window.__newTaskAccept);
            };
            window.__newTaskPatched = true;
          }
        }""",
        accept_dialog,
    )
    page.locator("#newTaskBtn").click(timeout=5000)
    page.wait_for_timeout(150)
    return page.evaluate("() => window.__newTaskDialogs")


def external_respond(base_url: str, handoff_id: str, response: str) -> tuple[int, dict[str, Any]]:
    request = urllib.request.Request(
        f"{base_url}/v1/handoffs/{handoff_id}/respond",
        data=json.dumps({"response": response}).encode("utf-8"),
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as result:
            return result.status, json.loads(result.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def run_checks(*, headed: bool = False) -> int:
    server = PopupMockServer()
    artifacts_dir = Path(tempfile.mkdtemp(prefix="popup-browser-"))
    failure_shot: Path | None = None
    passed = False
    page: Page | None = None

    try:
        server.start()
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(headless=not headed)
            except PlaywrightError as exc:
                raise BrowserSetupError(
                    "Could not start Chromium. Run 'python -m playwright install chromium' "
                    "(on Linux also 'python -m playwright install-deps chromium'). "
                    f"Original error: {exc}"
                ) from exc

            try:
                context = browser.new_context(viewport=VIEWPORT)
                page = context.new_page()
                page_errors: list[str] = []
                page.on("pageerror", lambda error: page_errors.append(str(error)))
                page.goto(f"{server.base_url}/popup.html", wait_until="domcontentloaded", timeout=15000)
                page.wait_for_selector("#taskInput", state="visible", timeout=8000)

                # 1. Initial page, validation, settings storage, and no extension APIs.
                state = page_state(page)
                check(state["status"] == "Ready", f"initial status is {state['status']!r}")
                check(page.locator(".empty-title").is_visible(), "empty state is missing")
                check(not state["taskDisabled"], "task input is disabled on the initial page")
                chrome_storage = page.evaluate(
                    "() => typeof chrome !== 'undefined' && Boolean(chrome.storage && chrome.storage.local)"
                )
                check(not chrome_storage, "this test must run without chrome.storage")
                open_settings(page)
                page.locator("#apiUrl").fill("not a url")
                page.locator("#apiToken").fill(TOKEN)
                page.locator("#userId").fill("alice")
                page.locator("#saveSettingsBtn").click(timeout=5000)
                page.wait_for_timeout(100)
                check(not page.locator("#settingsPanel").is_hidden(), "invalid URL closed Settings")
                check(
                    "valid API URL" in page.locator("#settingsError").inner_text(),
                    "invalid URL did not show a clear error",
                )
                page.locator("#apiUrl").fill(server.base_url)
                save_settings(page)
                state = page_state(page)
                check(
                    state["storedSettings"] == {"apiUrl": server.base_url, "token": TOKEN, "userId": "alice"},
                    f"settings were not stored: {state['storedSettings']}",
                )
                print("PASS popup: initial page, validation, settings, no extension APIs")

                # 2. Normal handoff layout, settings/context stress, polling stability, reply, restore.
                submit_task(page, NORMAL_TASK)
                wait_handoff(page)
                state = page_state(page)
                check(state["status"] == "Waiting for you", f"expected waiting status, got {state['status']!r}")
                check(state["handoffQuestion"] == HANDOFF_QUESTION, "handoff question is wrong")
                check("writer" in state["handoffKicker"], "handoff kicker does not name the specialist")
                check(len(state["messages"]) == 2, f"expected 2 messages at handoff, got {state['messages']}")
                assert_layout(page, settings_open=False, handoff=True)

                page.locator(".context summary").click(timeout=5000)
                open_settings(page)
                assert_layout(page, settings_open=True, handoff=True)
                page.locator("#settingsToggle").click(timeout=5000)
                assert_layout(page, settings_open=False, handoff=True)

                # Polling must not replace the thread or clear the in-progress draft.
                page.locator("#handoffReply").fill("Draft reply that should survive polling")
                page.evaluate(
                    """() => {
                      const first = document.querySelector('#thread .msg');
                      if (first) first.dataset.pollMarker = 'keep';
                      document.querySelector('#thread').scrollTop = 0;
                    }"""
                )
                page.wait_for_timeout(3300)
                polling = page.evaluate(
                    """() => ({
                      markerKept: document.querySelector('#thread .msg')?.dataset.pollMarker === 'keep',
                      draft: document.querySelector('#handoffReply').value,
                      detailsOpen: document.querySelector('.context').open,
                      status: document.querySelector('#statusText').textContent,
                      storedStatus: JSON.parse(localStorage.getItem('relay.state.v1')).status,
                    })"""
                )
                check(polling["markerKept"], "polling re-rendered the thread")
                check(polling["draft"] == "Draft reply that should survive polling", "polling cleared the reply draft")
                check(polling["detailsOpen"], "polling closed the context details")
                check(polling["status"] == "Waiting for you", "status changed while polling a waiting handoff")

                page.locator("#sendReplyBtn").click(timeout=5000)
                wait_status(page, "Done")
                page.wait_for_timeout(200)
                state = page_state(page)
                check(state["handoffHidden"], "handoff card stayed visible after completion")
                check("has-handoff" not in state["bodyClass"], "body still has handoff state after completion")
                check(len(state["messages"]) == 4, f"expected 4 messages after reply, got {state['messages']}")
                check(state["messages"][-1]["cls"] == "msg msg-agent", "final answer is not an agent message")
                check(FINAL_ANSWER in state["messages"][-1]["text"], "final answer is missing")
                check(not state["taskDisabled"], "task input is disabled after completion")
                check(state["composerDisplay"] == "flex", "composer did not return after completion")
                run_gets_before_reload = server.run_gets
                page.reload(wait_until="domcontentloaded", timeout=15000)
                wait_status(page, "Done")
                page.wait_for_timeout(600)
                state = page_state(page)
                check(len(state["messages"]) == 4, "reload lost the conversation")
                check(FINAL_ANSWER in state["messages"][-1]["text"], "reload lost the final answer")
                check(not state["taskDisabled"], "task input is disabled after restoring a completed run")
                check(server.run_gets == run_gets_before_reload, "completed run polled again after reload")
                print("PASS popup: normal handoff layout, settings, poll stability, reply, reload restore")

                # 3. Long handoff layout and already-answered (409) handoff.
                new_task(page)
                submit_task(page, LONG_TASK)
                wait_handoff(page)
                page.locator(".context summary").click(timeout=5000)
                assert_layout(page, settings_open=False, handoff=True, long=True)
                open_settings(page)
                assert_layout(page, settings_open=True, handoff=True, long=True)
                page.locator("#settingsToggle").click(timeout=5000)
                assert_layout(page, settings_open=False, handoff=True, long=True)

                stored = page_state(page)["stored"]
                handoff_id = stored["handoff"]["id"]
                external_status, _ = external_respond(server.base_url, handoff_id, "Answered from another surface")
                check(external_status == 202, f"external handoff answer failed: HTTP {external_status}")
                page.locator("#handoffReply").fill("Late reply from the popup")
                page.locator("#sendReplyBtn").click(timeout=5000)
                wait_status(page, "Done")
                page.wait_for_timeout(200)
                state = page_state(page)
                check(
                    any("already answered" in message["text"] for message in state["messages"]),
                    "409 response did not show the already-answered notice",
                )
                check(state["handoffHidden"], "handoff card stayed visible after a 409 response")
                check(FINAL_ANSWER in state["messages"][-1]["text"], "409 recovery did not reach the final answer")
                check(not state["taskDisabled"], "task input is disabled after 409 recovery")
                print("PASS popup: long handoff layout with settings and 409 handling")

                # 4. Auth-block persistence and recovery, then failed submit focus and New Task confirm.
                new_task(page)
                submit_task(page, "Write a launch note for auth recovery.")
                page.wait_for_function(
                    "() => ['Queued', 'Working…'].includes(document.querySelector('#statusText').textContent)",
                    timeout=5000,
                )
                set_token(page, "bad-token")
                wait_status(page, "Authentication failed", timeout=8000)
                page.wait_for_timeout(200)
                state = page_state(page)
                check(state["tone"] == "error", "auth failure did not use the error tone")
                check(state["taskDisabled"], "task input should be locked while the run awaits a valid token")
                check(state["stored"] and state["stored"]["authBlocked"] is True, "authBlocked was not stored")
                auth_message_count = sum("Authentication failed" in m["text"] for m in state["messages"])
                check(auth_message_count == 1, f"expected one auth message, got {auth_message_count}")
                run_gets_before_reload = server.run_gets
                page.reload(wait_until="domcontentloaded", timeout=15000)
                page.wait_for_timeout(1000)
                state = page_state(page)
                check(state["status"] == "Authentication failed", "reload replaced the auth error status")
                check(state["stored"] and state["stored"]["authBlocked"] is True, "reload lost authBlocked")
                check(state["taskDisabled"], "task input should stay locked after auth-blocked reload")
                check(server.run_gets == run_gets_before_reload, "auth-blocked reload polled the API")
                set_token(page, TOKEN)
                wait_handoff(page)
                state = page_state(page)
                check(state["status"] == "Waiting for you", "saving a valid token did not resume the run")
                check(state["stored"] and state["stored"]["authBlocked"] is False, "authBlocked was not cleared")
                page.locator("#handoffReply").fill(REPLY)
                page.locator("#sendReplyBtn").click(timeout=5000)
                wait_status(page, "Done")

                # Submit with a bad token: error message, restored task text, focused input.
                set_token(page, "bad-token")
                submit_task(page, "Write a task that needs focus restored.")
                wait_status(page, "Could not submit", timeout=8000)
                page.wait_for_timeout(150)
                state = page_state(page)
                check(
                    any("Authentication failed" in message["text"] for message in state["messages"]),
                    "failed submit did not explain the auth error",
                )
                check(state["taskValue"] == "Write a task that needs focus restored.", "failed submit lost the task text")
                check(not state["taskDisabled"], "task input is disabled after a failed submit")
                check(state["focused"] == "taskInput", "task input was not focused after a failed submit")
                set_token(page, TOKEN)
                page.locator("#sendTaskBtn").click(timeout=5000)
                wait_handoff(page)

                # New Task during an active handoff asks for confirmation.
                dialogs = new_task(page, accept_dialog=False)
                check(len(dialogs) == 1 and "Start a new task?" in dialogs[0], f"missing New Task confirmation: {dialogs}")
                state = page_state(page)
                check(state["status"] == "Waiting for you", "dismissing New Task reset the run")
                check(not state["handoffHidden"], "dismissing New Task hid the handoff")
                dialogs = new_task(page, accept_dialog=True)
                check(len(dialogs) == 1 and "Start a new task?" in dialogs[0], "New Task did not confirm")
                state = page_state(page)
                check(state["status"] == "Ready", "accepted New Task did not reset status")
                check(len(state["messages"]) == 0, "accepted New Task kept old messages")
                check(page.locator(".empty-title").is_visible(), "accepted New Task did not show empty state")
                check(state["focused"] == "taskInput", "accepted New Task did not focus task input")
                print("PASS popup: auth-block reload, token recovery, failed submit focus, New Task confirm")
                check(not page_errors, f"uncaught page errors: {page_errors}")

                # 5. Failed run and direct completion without a handoff.
                submit_task(page, "fail this run")
                wait_status(page, "Run failed", timeout=10000)
                page.wait_for_timeout(200)
                state = page_state(page)
                check(state["handoffHidden"], "failed run showed a handoff card")
                check(
                    any(FAILED_ERROR in message["text"] for message in state["messages"]),
                    "failed run did not show the run error",
                )
                check(state["stored"] and state["stored"]["done"] is True, "failed run was not stored as done")
                check(not state["taskDisabled"], "task input is disabled after a failed run")
                submit_task(page, "complete directly without a handoff")
                wait_status(page, "Done", timeout=10000)
                page.wait_for_timeout(200)
                state = page_state(page)
                check(len(state["messages"]) == 2, f"direct completion should have 2 messages: {state['messages']}")
                check(
                    state["messages"][-1]["cls"] == "msg msg-agent" and DIRECT_ANSWER in state["messages"][-1]["text"],
                    "direct completion did not show the final answer",
                )
                check(state["handoffHidden"], "direct completion showed a handoff card")
                check(not state["taskDisabled"], "task input is disabled after direct completion")
                check(not page_errors, f"uncaught page errors: {page_errors}")
                print("PASS popup: failed run and direct completion")

                # 6. In-memory storage fallback when localStorage is blocked.
                blocked_context = browser.new_context(viewport=VIEWPORT)
                try:
                    blocked_context.add_init_script(
                        """Object.defineProperty(window, 'localStorage', {
                          configurable: true,
                          get() { throw new DOMException('blocked for test', 'SecurityError'); },
                        });"""
                    )
                    blocked_page = blocked_context.new_page()
                    blocked_errors: list[str] = []
                    blocked_page.on("pageerror", lambda error: blocked_errors.append(str(error)))
                    blocked_page.goto(f"{server.base_url}/popup.html", wait_until="domcontentloaded", timeout=15000)
                    blocked_page.wait_for_selector("#taskInput", state="visible", timeout=8000)
                    page = blocked_page
                    initial = blocked_page.evaluate(
                        """() => ({
                          blocked: (() => { try { void localStorage; return false; } catch (_) { return true; } })(),
                          status: document.querySelector('#statusText').textContent,
                          hasChromeStorage: typeof chrome !== 'undefined' && Boolean(chrome.storage && chrome.storage.local),
                        })"""
                    )
                    check(initial["blocked"], "test setup did not block localStorage")
                    check(initial["status"] == "Ready", "popup did not load with localStorage blocked")
                    check(not initial["hasChromeStorage"], "test must run without chrome.storage")
                    configure_settings(blocked_page, server.base_url)
                    submit_task(blocked_page, "Write without extension storage.")
                    wait_handoff(blocked_page)
                    state = page_state(blocked_page)
                    check(state["status"] == "Waiting for you", "popup did not run with in-memory storage fallback")
                    check(not state["handoffHidden"], "handoff did not appear with in-memory storage fallback")
                    check(len(state["messages"]) == 2, "messages did not appear with in-memory storage fallback")
                    assert_layout(blocked_page, settings_open=False, handoff=True)
                    check(not blocked_errors, f"uncaught page errors with blocked storage: {blocked_errors}")
                finally:
                    blocked_context.close()
                print("PASS popup: in-memory fallback with localStorage blocked")

                passed = True
                print("PASS popup browser checks")
                return 0
            except Exception:
                if page is not None:
                    try:
                        failure_shot = artifacts_dir / "failure.png"
                        page.screenshot(path=str(failure_shot), full_page=False)
                    except Exception:
                        failure_shot = None
                raise
            finally:
                browser.close()
    except Exception as exc:
        print(f"FAIL popup browser checks: {type(exc).__name__}: {exc}", file=sys.stderr)
        if failure_shot is not None and failure_shot.exists():
            print(f"Screenshot: {failure_shot}", file=sys.stderr)
        else:
            print(f"Screenshot: (none)", file=sys.stderr)
        if server.requests:
            print("Recent mock API requests:", file=sys.stderr)
            for method, path, status in server.requests[-10:]:
                print(f"  {method} {path} -> {status}", file=sys.stderr)
        return 1
    finally:
        server.stop()
        if passed:
            shutil.rmtree(artifacts_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Browser test for the Chrome extension popup against a mock API.")
    parser.add_argument("--headed", action="store_true", help="Show the Chromium window while testing.")
    args = parser.parse_args(argv)
    return run_checks(headed=args.headed)


if __name__ == "__main__":
    raise SystemExit(main())
