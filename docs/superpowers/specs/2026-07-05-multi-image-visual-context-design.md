# Multi-Image Visual Context Design

## Goal

Make current-turn images first-class ordered items so every image is resolved, cached, parsed, and reported independently while preserving existing single-image, plain-text, streaming, and tool-call behavior.

## Root Cause

The pipeline currently passes every new image to one vision call, stores the result under a joined hash key, and binds the same combined context to every hash. In a mixed cached/new turn it processes only the new images and injects only their context. Resolution or parse failure also aborts the whole turn. This retains a single-image/set-level assumption across provider calls, caching, bindings, and error handling.

## Design

- Represent every detected image as an ordered `CurrentTurnImage` with index, hash, source type, cache status, visual packet/context, error, and whether vision was called.
- Resolve images independently. A failure marks only that item failed.
- Look up valid cached packets by the individual image hash. Invalid cached packets are ignored and regenerated.
- Process uncached images serially through the existing single-image vision call and parser.
- Continue after an individual provider/parser failure. Fail the request only when no image produced usable context.
- Build one deterministic multi-image packet containing counts and ordered per-image status/context, then inject it once before the current user message.
- Store each successful single-image packet under its own hash and bind each hash to its own formatted context.
- Save the aggregate binding as the most recent context so explicit no-image follow-ups can reuse and distinguish the prior image set.
- Keep the direct-vision route unchanged; this change is limited to the vision-to-main context pipeline.

## Compatibility and Safety

- Single-image output keeps the existing Visual Context Packet shape and behavior.
- Current-turn cached images remain image requests and never downgrade to plain text.
- Ordinary no-image turns do not receive stale visual context.
- Explicit previous-image/multi-image references reuse the last aggregate binding without a new vision call.
- Request tool fields and structured tool calls are not modified.
- Raw images are not persisted or added to logs; cache keys remain SHA-256 hashes.

## Verification

Add an offline fake-provider suite covering: new single image, cached single image, two new images, cached plus new, two cached, partial failure, all failure, plain text after images, explicit multi-image follow-up, stream behavior, and preservation of tool-bearing request fields. Run the full offline regression suite and rebuild the executable after tests pass.
