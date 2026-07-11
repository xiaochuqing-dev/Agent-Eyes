# Codex Responses Connectivity Report

Last updated: 2026-07-11

## 1. Summary

- Conclusion: Codex Responses basic connectivity is usable and verified with Codex CLI 0.144.1 plus real MiniMax/DeepSeek providers.
- Non-stream text, real incremental streaming, terminal completion, retries after failure, repeated requests, and a basic image request passed.
- Maturity: beta. Codex Desktop, end-to-end tool execution, namespace/web-search tools, advanced Responses state, and long sessions are not fully certified.

## 2. ZCode Stable Baseline

- Tag: `zcode-chat-stable-v0.1`
- Annotated tag object: `da12a6df805652a9db0a6dd654ffd7fab12a4fd8`
- Target commit: `04bab703ab17f761e033a8d4d0ab36a79a155d2e`
- Remote: `origin` contains the tag; its ref was not moved, deleted, or recreated.
- Pre-change targeted ZCode regressions: 81/81 assertions passed.
- Final complete offline suite: 13 scripts, 467 PASS markers, 0 failures, including Chat Completions, tool preservation, images, stream cleanup, per-turn isolation, and vision receipts.

## 3. Codex Responses Initial State

- `/v1/responses` existed; offline non-stream and stream tests passed and no 404 was present.
- The stream adapter waited for `router.handle()` to finish and then sliced the completed text, bypassing the shared `router.handle_stream()` lifecycle.
- The gateway persisted full raw Codex requests by default, contrary to the documented privacy policy.
- Real Codex CLI failed before the tool fix and retried five times with: `tools[0]: missing field function`.
- Cause: Responses uses flat function tool definitions, while the Chat Completions upstream requires definitions nested under `tools[].function`.

## 4. Changes Made

- `src/agent_eyes/gateway/responses.py`
  - Converts compatible Responses function tools and named tool choices to Chat Completions schema.
  - Streams real deltas from the shared Router while retaining heartbeat, ordered Responses events, explicit completion, error termination, and cleanup.
- `src/agent_eyes/gateway/openai_gateway.py`
  - Removes unconditional persistence of complete raw Codex request bodies.
- `scripts/offline_responses_test.py`
  - Adds tool conversion, real shared-stream behavior, repeated-request isolation, and raw-request privacy regression coverage.
- `README.md` and `docs/troubleshooting.md`
  - Document protocols, setup, verified scope, limitations, and stream diagnosis.
- Not changed: `zcode-chat-stable-v0.1`, Chat Completions behavior, Router architecture, vision pipeline, provider implementations, GUI behavior, Anthropic, or MCP.

## 5. Validation Results

| Check | Result | Evidence |
|---|---|---|
| Health and models | Passed | Live `/v1/health` and `/v1/models` on local gateway |
| Responses non-stream text | Passed | Real DeepSeek returned completed response `ok.` |
| Responses stream text | Passed | HTTP 200, delta/done/completed event order, terminal `[DONE]` |
| Long stream | Passed | 54 real deltas, 851-character completed text, no truncation |
| Repeated requests | Passed | 3/3 completed with distinct response IDs and expected per-round text |
| Error path | Passed offline | `response.failed` before `[DONE]`, no API-key leak |
| Image smoke | Passed | In-memory valid PNG used existing MiniMax vision core, then DeepSeek returned an answer |
| Real Codex client | Passed | Codex CLI 0.144.1 returned `ok` with real upstream; no reconnect or early close after fix |
| Codex Desktop | Not run | CLI was available and verified; Desktop UI was not reconfigured during this task |
| ZCode regression | Passed | 13 offline scripts, 467 PASS markers, 0 failures |

Commands used included:

- `.venv\Scripts\python.exe scripts\offline_responses_test.py` -> 88/88 assertions passed.
- Every `scripts/offline*_test.py` file run individually -> 13 scripts, 467 PASS markers, 0 failures.
- Live HTTP requests against `http://127.0.0.1:8878/v1` for health, models, non-stream, stream, repeated, long, and image scenarios.
- `codex exec --ephemeral ...` with Base URL `http://127.0.0.1:8880/v1`, model `agent-eyes-main-vision`, and `wire_api="responses"` -> completed with `ok` and no reconnect.

The repository batch runner was not used as final evidence because its current line encoding skipped one command while returning success; scripts were run individually instead.

## 6. Known Limitations

- Image validation is a basic smoke test, not broad format or multi-image certification for Codex.
- Flat function definitions are converted, but end-to-end function-call results are not certified.
- Responses-only namespace and web-search tools are not forwarded to Chat Completions providers.
- `previous_response_id`, stored state, advanced reasoning events, hosted tools, and long sessions are not certified.
- Codex reports missing metadata for the custom model and uses fallback metadata; the tested request still completed.

## 7. Git State

- Development branch: `verify/codex-responses-baseline`
- Current HEAD: `59499d3ea2cb9f5473e9676416c6e6c1904cc1b1` (pre-existing commit; implementation changes are currently unstaged).
- Stable tag: `zcode-chat-stable-v0.1`, unchanged.
- Remote: `origin` exists and already contains the stable tag.
- Commit/push: not completed. The managed environment denied creation of `.git/index.lock`, so staging and commit could not proceed.
- Codex beta tag: not created because there is no final commit to tag.

## 8. Rollback

- Inspect the protected baseline without moving it: `git switch --detach zcode-chat-stable-v0.1`.
- Return to the Codex work: `git switch verify/codex-responses-baseline`.
- Do not force-move or recreate `zcode-chat-stable-v0.1`.

## 9. Next Step

- Codex basic connectivity no longer needs a transport-level repair.
- Next priority is an end-to-end Responses tool-call bridge, followed by Codex Desktop and long-session certification.
- Start Anthropic protocol work only on a separate branch and keep the ZCode stable tag unchanged.
