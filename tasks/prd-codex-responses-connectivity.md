# PRD: Codex Responses Connectivity

## Document Status
- Status: Complete
- File Mode: Single
- Current Phase: Complete
- Last Updated: 2026-07-11
- PRD File: `tasks/prd-codex-responses-connectivity.md`

## Problem
Agent Eyes has a protected ZCode Chat Completions baseline, but Codex connectivity through `/v1/responses` must be independently verified and minimally repaired without changing the stable tag or duplicating shared routing and vision logic.

## Goals
- G-1: Preserve `zcode-chat-stable-v0.1` exactly as the rollback point.
- G-2: Make Responses non-stream and stream text requests complete with Codex-compatible output and terminal events.
- G-3: Keep repeated requests isolated and error paths diagnosable.
- G-4: Prove the Codex work does not regress ZCode behavior.
- G-5: Record the verified state in README and a standalone report.

## Non-Goals
- NG-1: Anthropic, MCP, a full tool-call bridge, GUI redesign, or shared-core rewrites.
- NG-2: Moving, deleting, recreating, or committing directly on the ZCode stable tag.
- NG-3: Claiming Codex Desktop, images, tools, or advanced Responses features are certified without real evidence.

## Success Criteria
- SC-1: `/v1/health`, `/v1/models`, and ZCode non-stream/stream regression checks pass before and after changes.
- SC-2: Responses request parsing and non-stream output pass offline tests.
- SC-3: Responses stream emits ordered lifecycle events, `response.completed`, and a clean terminal marker.
- SC-4: Error and repeated-request tests prove lifecycle cleanup and isolation.
- SC-5: README and `docs/reports/codex-responses-connectivity-report.md` state exact validation limits.
- SC-6: Work is committed on an independent branch while the stable tag remains unchanged.

## Discovery Summary
- Reviewed: user task file, Git state/tags/remotes, gateway adapters, existing Responses tests, stable baseline documentation, and relevant Python network/file security rules.
- Current system: `/v1/responses` is an adapter over the existing Router; the branch is `verify/codex-responses-baseline`; the stable tag exists locally and remotely.
- Validation surface: offline fake-provider scripts, gateway HTTP tests, optional live provider smoke tests, and possible local Codex client checks.
- Design implications: change only the Responses adapter/tests unless evidence requires a narrowly scoped shared cleanup fix.
- Confidence / gaps: real provider and Codex Desktop tests depend on available local credentials/configuration.

## Requirements
### Functional Requirements
- FR-1: Preserve Responses input text, instructions, images, and tool-related request fields supported by the shared core.
- FR-2: Return valid completed non-stream Responses objects.
- FR-3: Emit a complete stream lifecycle with monotonic sequence numbers and an explicit final completion event.
- FR-4: Emit a structured failed event and terminate cleanly on errors.
- FR-5: Prevent per-request state from leaking into later requests.
- FR-6: Preserve Chat Completions behavior and tool-field protection.

### Non-Functional Requirements
- NFR-1: No stable-tag mutation or unrelated refactor.
- NFR-2: Do not log secrets or raw authorization values.
- NFR-3: Keep network operations bounded by existing timeout and TLS behavior.
- NFR-4: Record commands, pass counts, skipped checks, and external dependencies truthfully.

## Assumptions
- A-1: The existing verification branch is an acceptable independent Codex work branch.
- A-2: Offline fake providers are the authoritative deterministic regression path; live checks supplement but do not replace them.
- A-3: No Codex beta tag will be created unless a real Codex client completes the required workflow.

## Risks / Edge Cases
- Streaming event shape may be accepted by tests but rejected by a real Codex client.
- Background request work may outlive a disconnected client unless cleanup is bounded.
- Image URLs remain governed by existing vision/security behavior and are not newly expanded here.

## Phase Plan

### Phase 1: Baseline and Diagnosis
- [x] Inspect Git branch, worktree, stable tag, remote, and tag availability.
- [x] Resolve the stable tag to its commit and record the pre-change HEAD.
- [x] Run minimum ZCode offline regression before Codex edits.
- [x] Run current Responses tests and identify concrete failures.
- Exit: baseline results and root cause are recorded before implementation.

### Phase 2: Minimal Repair and Tests
- [x] Re-check `responses.py`, gateway route wiring, Router lifecycle, and existing tests.
- [x] Implement only evidence-backed adapter/lifecycle fixes.
- [x] Add or update tests for parsing, non-stream, stream order/completion, errors, repeated requests, and ZCode protection.
- [x] Run targeted static and offline checks.
- Exit: all targeted deterministic tests pass with no stable-core regression.

### Phase 3: Integration, Documentation, and Git Closeout
- [x] Run final ZCode and Responses regression suites.
- [x] Attempt live provider and real Codex client validation when local configuration permits.
- [x] Update README with protocols, endpoints, setup, verified scope, limitations, and troubleshooting.
- [x] Create `docs/reports/codex-responses-connectivity-report.md` with exact evidence and Git state.
- [x] Confirm the stable tag object/ref is unchanged, commit on the independent branch, and push if safe and available.
- Exit: documentation matches evidence, worktree is clean, and no claims exceed validation.

## Final Review
- [x] Requirements and success criteria covered.
- [x] Error, stream completion, repeated-request, security/privacy, and ZCode regression reviewed.
- [x] No duplicated core logic, temporary logs, fake success claims, or unrelated changes.
- [x] PRD status and change log closed out.

## Change Log
- 2026-07-11: Initial PRD created from repository discovery and the supplied task specification.
- 2026-07-11: Implementation and validation completed; Git staging/commit remained blocked because the managed environment denied `.git/index.lock` creation.
- 2026-07-11: Repository write access restored; implementation committed and publication-security closeout completed.
