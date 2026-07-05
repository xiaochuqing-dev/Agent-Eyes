# Vision Receipts and Fail-Closed Evidence Handoff Design

## Goal

For every current-turn image, create a metadata-only receipt that proves the vision result was received or safely reused, bound to the image hash, injected into the main-model messages, and validated before any main-model call.

## Chosen approach

Keep the existing per-image pipeline and add three narrow boundaries:

1. `VisionReceipt` records one image's source, cache/call/parse outcome, retry count, evidence hash, injection status, and safe failure.
2. The injected current-turn evidence package always includes ordered image hashes and evidence hashes, including the single-image case.
3. The router validates receipts and the prepared main payload together. The default policy is `strict`; `partial` remains available by configuration. Validation failure returns an image error without constructing or calling the main provider.

This is preferred over provider rewrites or status-text checks because it makes the handoff explicit while preserving OpenAI-compatible requests, tool fields, cache behavior, and stream fallback.

## Data flow

- Resolve and hash each current-turn image.
- Create a pending receipt before cache or provider work.
- On a valid cache hit, mark the receipt `cached` without calling MiniMax.
- On a new image, call MiniMax at most twice total, record raw-result presence/size and parse outcome, then bind the parsed packet to its image hash.
- Build one protected current-turn evidence package containing ordered per-image evidence.
- Strip raw images, inject the protected package adjacent to the current user turn, and add the requested default task when the turn has no text.
- After history cleaning, extract the package hashes and validate them against current-turn image hashes and receipts.
- Only after successful validation may the main provider be created or called. Stream fallback reuses the same validated messages and never invokes MiniMax.

## Failure policy

- `strict` (default): any failed current-turn image blocks the whole main-model call and identifies failed image indexes.
- `partial`: only successful images are injected; failed indexes remain explicit in the evidence package and receipts. The main model is instructed not to infer failed images.
- Invalid cache entries are treated as misses and may receive the normal bounded vision attempt.
- Pure-text turns do not create receipts or inject historical evidence. Explicit old-image follow-ups use a separately labeled historical evidence source and are not treated as current-turn images.

## Diagnostics and privacy

Write metadata-only JSONL diagnostics for receipts and the pre-main validation. Log hashes, counts, booleans, status, safe error categories, and retry counts. Never log image bytes, full image paths, secrets, or full MiniMax output. Debug raw snippets are out of scope.

## Verification

Add an offline regression covering fresh single image, image-only input, valid cache, ordered multi-image receipts, strict failure, partial behavior, pure text isolation, evidence removal fail-closed, retry bounds, fallback evidence reuse, and tool-field passthrough. Run the full offline suite, build the executable, and perform a startup check.
