# Multi-Image Visual Context Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Process current-turn images independently, reuse per-image caches, tolerate partial failures, and inject one ordered multi-image evidence package.

**Architecture:** Extend `VisionPipeline` with an ordered per-image result model and make its context-mode `run` method serialize the existing single-image provider/parser path. Keep routing and protocols stable; the router consumes the same `VisionResult` while receiving richer classification and aggregate context.

**Tech Stack:** Python 3.11, dataclasses, existing offline script harness, PyInstaller.

---

### Task 1: Add multi-image regression coverage

**Files:**
- Create: `scripts/offline_multi_image_context_test.py`
- Modify: `scripts/run-offline-vision-tests.bat`

- [x] Write fake vision/main providers and deterministic image fixtures.
- [x] Assert two new images produce two one-image provider calls and ordered aggregate evidence.
- [x] Assert cached/new and all-cached turns call vision only for uncached images.
- [x] Assert one failed image yields partial success and all failures yield `image_error` or provider error without calling main.
- [x] Assert single-image, plain-text, explicit multi-image follow-up, streaming, and tool fields remain compatible.
- [x] Run `python scripts/offline_multi_image_context_test.py` and verify it fails because current code makes set-level calls and cannot partially succeed.

### Task 2: Implement ordered per-image processing

**Files:**
- Modify: `src/agent_eyes/core/vision_pipeline.py`

The existing `VisionCache` already accepts a one-item hash list, so no cache-class change is required; the pipeline changes its calls from combined hash lists to `[image_hash]`.

- [x] Add `CurrentTurnImage` and extend `ImageClassification`/`VisionResult` with ordered per-image state and failed-image metadata.
- [x] Resolve and classify each image independently without deduplicating its position.
- [x] Validate and reuse individual cached packets by hash.
- [x] Call the existing provider/parser serially with exactly one uncached image per call.
- [x] Cache and bind each successful image independently.
- [x] Build and inject a deterministic aggregate packet for multi-image turns; retain the existing single-image packet format.
- [x] Return partial success when at least one image succeeds and an explicit indexed error when all fail.
- [x] Run the new suite until green.

### Task 3: Align router state, progress, and follow-up semantics

**Files:**
- Modify: `src/agent_eyes/core/router.py`

- [x] Remove the router-level whole-turn fetch-error abort when per-image results are available.
- [x] Report concise progress for all-new, mixed, all-cached, and partial-failure turns.
- [x] Treat every current-turn image set, including all-cached sets, as an image request.
- [x] Expand explicit reference hints to cover plural/indexed follow-ups such as `刚才那两张图`, `第一张`, and `第二张`.
- [x] Keep `_main_kwargs` and structured tool-call forwarding unchanged.
- [x] Run new and existing routing/stream/tool tests.

### Task 4: Full verification and packaging

**Files:**
- Modify only if required by verified packaging output: `dist/AgentEyes.exe`

- [x] Run `scripts/run-offline-vision-tests.bat` and require zero failures.
- [x] Run `python -m compileall -q src scripts`.
- [x] Inspect `git diff --check` and `git status --short` for scope.
- [x] Run `scripts/build-exe.bat` and verify `dist/AgentEyes.exe` exists with a fresh timestamp and nonzero size.
- [x] Commit focused changes with `fix: support multi-image visual context and partial failures`.
