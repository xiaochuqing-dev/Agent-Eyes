# Stream Errors and Status Isolation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prevent unread streaming responses and gateway status text from leaking into client-visible output or later main-model context, without changing image-cache or structured-tool behavior.

**Architecture:** Keep provider response consumption in the provider layer, make the chat SSE adapter the final clean-finish boundary, and expand the existing history cleaner to recognize both progress and error markers. Reuse existing routing, progress modes, cache bindings, and tool passthrough unchanged.

**Tech Stack:** Python 3.11, httpx, FastAPI SSE, existing standalone offline regression scripts, PyInstaller.

---

### Task 1: Reproduce the three failures

**Files:**
- Create: `scripts/offline_stream_status_isolation_test.py`

- [ ] Add a test that passes an unread `httpx.Response` to provider status handling and expects a clean `ProviderError`.
- [ ] Run it and confirm the current code raises `ResponseNotRead`.
- [ ] Add a test that interrupts the router generator and expects one sanitized SSE error plus `finish_reason` and `[DONE]`.
- [ ] Run it and confirm the exception escapes the SSE generator.
- [ ] Add a test that recycles progress/error markers in assistant history and expects all gateway-only text to be absent.
- [ ] Run it and confirm `[Agent Eyes 错误]` and/or the placeholder remain.

### Task 2: Consume provider error responses safely

**Files:**
- Modify: `src/agent_eyes/providers/base.py`

- [ ] Read an unread error response before JSON/text inspection.
- [ ] Keep structured upstream error mapping and tool payload forwarding unchanged.
- [ ] Run the focused regression script and confirm the provider test passes.

### Task 3: Cleanly terminate interrupted chat streams

**Files:**
- Modify: `src/agent_eyes/core/router.py`
- Modify: `src/agent_eyes/gateway/stream.py`

- [ ] Replace unexpected internal exception names with a stable `provider_stream_error` client message while retaining redacted diagnostic logging.
- [ ] Catch any final adapter-boundary exception, emit the sanitized error once, emit a stop chunk once, then emit `[DONE]`.
- [ ] Run the focused regression script and confirm no internal exception name or traceback appears.

### Task 4: Isolate gateway-only history

**Files:**
- Modify: `src/agent_eyes/core/history_clean.py`

- [ ] Match both `[Agent Eyes]` and `[Agent Eyes 错误]` whole-line markers in string and multipart history.
- [ ] Drop assistant turns that contained only gateway status/error text instead of inserting a conversational placeholder.
- [ ] Preserve legitimate text surrounding a removed marker and preserve structured tool history.
- [ ] Run the focused regression script and existing history/tool tests.

### Task 5: Full regression, packaging, and commit

**Files:**
- Modify: `scripts/run-offline-vision-tests.bat`
- Rebuild: `dist/AgentEyes.exe`

- [ ] Add the new focused script to the offline test runner.
- [ ] Run all `scripts/offline_*_test.py` scripts.
- [ ] Verify image cache reuse/new-image tests and structured-tool passthrough tests remain green.
- [ ] Build `dist/AgentEyes.exe` and verify the executable exists and launches.
- [ ] Commit with `fix: harden stream errors and isolate agent eyes progress`.
