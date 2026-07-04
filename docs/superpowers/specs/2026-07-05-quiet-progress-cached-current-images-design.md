# Quiet Progress and Cached Current-Turn Images Design

## Scope

Make focused changes to the existing image parser, router branches, progress configuration, diagnostics, and offline regression tests. Do not rewrite the router, providers, GUI, tool bridge, or Responses API.

## Routing

Classify the last user turn independently by attachment presence and hash state:

- New supported image hashes call the vision pipeline.
- Current-turn supported images whose hashes already have bound visual context reuse that exact context without calling vision, regardless of image-reference wording.
- A detected image that cannot be read, hashed, or matched to bound context returns an explicit image error and never falls through to pure text or stale context.
- A turn without an image reuses the last visual context only when its text explicitly refers to the previous image.
- Other image-free turns remain pure text and receive no old visual context.

Keep all structured tool fields and tool-result history behavior unchanged.

## Attachment Recognition

Extend the existing canonical image-block extraction instead of replacing it. Normalize common structured image shapes from the last user message, including OpenAI-compatible `image_url`/`image`/`input_image` content blocks and structured attachment entries that expose a URL, data URL, or local image path.

Do not infer file paths from ordinary user text. Local files must be explicitly represented by an attachment field, be regular files, remain within the configured size limit, and decode as images before use. Unsupported image-like attachment structures are reported as image errors rather than treated as text.

## Progress and Diagnostics

Retain the existing progress pipeline and add a small policy layer:

- `silent`: emit only errors.
- `compact`: default; emit concise progress only for new-image processing and successful current/previous image context reuse.
- `verbose`: emit the existing request/route/provider-stage details for diagnostics.
- Existing `off` configuration remains a backward-compatible alias for `silent`.

Pure-text requests, tool-result turns, and internal agent continuation turns emit no normal progress in `compact`. Progress is returned only to the client and is never added to messages sent to the main model; existing history cleaning remains as defense in depth.

Add safe debug logs for attachment counts/types, hashes, new/cached/reused hashes, route decision, tool/internal-turn flags, emitted progress, and suppression. Do not log raw image data, full data URLs, API keys, or unredacted local paths.

## Tests and Packaging

Use the existing offline script style and test first. Cover pure text, tool continuation, new images, current-turn cached images without keyword gating, explicit previous-image follow-up, unreadable/unsupported attachments, progress modes, diagnostics, and preservation of tool fields. Run the complete offline suite, then rebuild the Windows executable with the existing build script and verify the artifact exists.

