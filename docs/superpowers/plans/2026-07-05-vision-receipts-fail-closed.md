# Vision Receipts and Fail-Closed Evidence Handoff Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Require hash-bound visual evidence receipts before the main model can answer a current-turn image request.

**Architecture:** Extend the existing per-image pipeline with receipts and an ordered evidence envelope, then enforce one router-level validation gate after history cleaning. Stream fallback reuses the already validated payload.

**Tech Stack:** Python 3.11+, dataclasses, existing offline script harness, PyInstaller

---

### Task 1: Specify receipt and validation behavior

**Files:**
- Create: `scripts/offline_vision_receipt_fail_closed_test.py`

- [x] Add failing cases for receipt fields, raw/parse status, cache receipts, image-only default text, strict multi-image failure, evidence hash alignment, pure text isolation, fallback reuse, and tool passthrough.
- [x] Run the script and confirm it fails because receipt APIs and validation are absent.

### Task 2: Add receipt and evidence metadata

**Files:**
- Modify: `src/agent_eyes/core/vision_pipeline.py`
- Modify: `src/agent_eyes/core/request_state.py`

- [x] Add `VisionReceipt` and attach receipts to `VisionResult`.
- [x] Record cache/call/raw/parse/retry/evidence outcomes without raw content.
- [x] Inject ordered image and evidence hashes for every current-turn image shape.
- [x] Run the focused regression until its pipeline cases pass.

### Task 3: Enforce the main-provider gate

**Files:**
- Modify: `src/agent_eyes/core/router.py`
- Modify: `src/agent_eyes/core/history_clean.py`
- Modify: `src/agent_eyes/logs/usage_logger.py`
- Modify: `src/agent_eyes/config/settings.py`
- Modify: `config.example.toml`

- [x] Add strict-default policy loading with optional partial mode.
- [x] Validate prepared-message evidence hashes against current-turn hashes and receipts before provider creation/call.
- [x] Mark injection results on receipts and write metadata-only diagnostics.
- [x] Keep current evidence through history cleaning and reuse identical validated messages for stream fallback.
- [x] Run the focused regression until all routing cases pass.

### Task 4: Verify and package

**Files:**
- Modify: `scripts/run-offline-vision-tests.bat`

- [x] Add the focused regression to the offline suite.
- [x] Run the focused test and complete offline suite.
- [x] Build `dist/AgentEyes.exe`, stopping only exact-path locking processes if necessary.
- [x] Start the packaged executable and verify it remains running long enough to initialize.
- [x] Review the diff, commit the scoped changes, and report the 18 requested acceptance points.
