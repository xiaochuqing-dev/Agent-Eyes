# ZCode Chat Completions Stable Baseline

## Tag

`zcode-chat-stable-v0.1`

Verified on 2026-07-06 before starting dedicated Codex Responses validation.

## Scope

This beta-stable baseline freezes the currently working ZCode / OpenAI Chat Completions gateway:

- `/v1/chat/completions`
- `/v1/models`
- `/v1/health`
- main vision route
- vision direct route
- image cache
- vision receipt and evidence handoff
- per-turn isolation
- stream cleanup and fallback
- ZCode tool passthrough protection

## Verified status

- All 13 offline regression scripts passed (453/453 assertions).
- Live health and model-list endpoints passed.
- Live non-stream Chat Completions returned normally.
- Live streaming Chat Completions returned content and ended with `[DONE]`.
- Tool fields and structured tool calls remain preserved by default.
- Single-image, cached-image, multi-image, vision receipt, fail-closed, per-turn isolation, and stream recovery regressions passed offline.

## Known status

- ZCode text requests: usable
- ZCode tool capability: preserved
- Single image: mostly stable
- Multiple images: usable with remaining edge cases
- Long sessions: improved, with possible rare edge cases
- Codex Responses: not certified by this tag
- Anthropic Messages: not included

## Regression checklist

- health endpoint
- models endpoint
- Chat Completions non-stream text
- Chat Completions stream text
- single image
- cached image
- multi-image
- pure text after image
- tool passthrough
- vision receipt and fail-closed evidence handoff

## Purpose

This tag is the rollback point before Codex Responses and future Anthropic gateway work. It records a beta-stable baseline, not a claim of complete stability.
