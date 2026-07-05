# Per-Turn Isolation and Stream Recovery Design

## Goal

Eliminate cross-turn request-state contamination and recover conservatively from one-off main-provider stream failures without repeating vision calls, breaking image-context reuse, or weakening ZCode/Codex tool passthrough.

## Scope

This change is limited to request lifecycle state, main-model stream cleanup and one non-stream fallback attempt. It does not add protocols, redesign providers, change vision prompts, restructure multi-image handling, alter the GUI, or disable structured tool fields.

## Architecture

Add a focused `RequestState` value object created at the public router entry point for every request. The object is never stored on `Router`, `VisionPipeline`, or another process-wide component. Existing visual-context caches remain shared because explicit old-image follow-up depends on them, but the decision to read them is derived only from the current request.

The state records:

- request identity and route;
- current-turn image presence, count and hashes;
- current-turn visual evidence and whether it was injected;
- explicit previous-image reference and reuse decision;
- pure-text, vision and main-model routing decisions;
- stream start, first model output, completion and error;
- progress, fallback and cleanup outcomes.

Both non-stream and stream routes update this state as decisions are made. Safe structured diagnostics are emitted through `UsageLogger.debug`; message bodies, image data, URLs, file paths, API keys and raw provider responses are never logged.

## Routing and Visual Evidence

The existing current-turn attachment scanner and hash-bound visual cache remain authoritative.

- No current image and no explicit previous-image reference: use the clean pure-text path, inject no visual evidence, emit no visual-cache progress in compact mode, and clean old Agent Eyes status/error text plus old visual-context blocks from history.
- Current image present: produce or reuse evidence bound to the current image hashes. Before calling the main provider, require a current visual-context block in the prepared messages; fail closed with a clean image error if it is missing.
- Explicit previous-image reference without a current image: reuse only the most recent bound visual context and never call vision again.

The evidence check is structural and scoped to the freshly prepared payload. It does not search arbitrary historical text for similar wording.

## Stream Lifecycle and Fallback

Prepare `final_messages` and main-provider keyword arguments exactly once. The stream attempt and fallback use these same prepared inputs; the fallback changes only the provider transport from streaming to non-streaming.

Fallback policy is intentionally conservative:

1. Attempt fallback only for a main-provider stream exception.
2. Attempt it at most once.
3. Permit it only before any main-model content, reasoning, structured tool call, function call, finish signal, or usage signal has been observed.
4. Progress emitted by Agent Eyes before the main call does not block fallback.
5. Never re-enter the vision pipeline during fallback.
6. Convert a successful non-stream result back into normalized deltas so the existing text guard, structured-tool passthrough and SSE shaping remain active.
7. If output was already observed, or fallback fails, emit one clean error without exception names, tracebacks or `httpx` internals.

All stream paths run under `try/finally`. Closing a client connection or generator propagates closure to the provider iterator. The finalizer closes any active iterator, releases per-turn buffers and pending deltas, marks the stream closed, and logs `cleanup_done=true`. The state object then becomes unreachable and cannot affect the next request.

## Diagnostics

One safe lifecycle log line must make these fields diagnosable:

- `request_id`, `route`;
- `current_turn_has_image`, `current_turn_images_count`;
- `explicit_reference_previous_image`;
- `visual_evidence_injected`, `main_payload_has_visual_evidence`;
- `stream_started`, `first_token_received`, `stream_completed`;
- `stream_error_type`;
- `fallback_attempted`, `fallback_success`;
- `cleanup_done`.

Logs contain enums, booleans, counts and shortened hashes only. Client-visible progress remains controlled by the existing progress mode.

## Error Handling

- Missing required current-turn evidence returns a clean `image_error` before the main provider is called.
- A failed stream with no observed model output first attempts fallback.
- A failed fallback, or a stream failure after observed model output, returns `[Agent Eyes] 上游模型响应中断，请稍后重试。` once and completes the SSE lifecycle once.
- Internal Agent Eyes progress/error text continues to be removed from later main-model history.

## Tests

Use test-first offline regressions to cover:

1. A fresh request state is created for each invocation and cleanup of one request cannot mutate another.
2. Plain text after image/multi-image history has no old visual context and does not call vision.
3. An explicit old-image follow-up reuses bound evidence without a vision call.
4. Current-image requests fail closed when prepared main messages lack current-turn evidence.
5. A stream failure before model output performs one non-stream fallback with the same prepared messages and no second vision call.
6. A stream failure after content/reasoning/tool output does not fallback and emits one clean error.
7. Failed fallback still cleans state; an immediately repeated plain-text request succeeds independently.
8. Required lifecycle diagnostics are present and contain no request content or provider internals.
9. Existing single-image, multi-image, cache reuse, history cleaning, SSE finish and structured-tool passthrough regressions remain green.

After the offline suite and compile checks pass, rebuild `dist/AgentEyes.exe`, verify GUI startup, and commit the implementation with `fix: isolate per-turn state and recover stream failures`.
