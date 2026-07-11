# Codex Responses Differential Security Review

Date: 2026-07-11

## Executive Summary

| Severity | Count |
|---|---:|
| Critical | 0 |
| High | 0 |
| Medium | 0 |
| Low | 0 |

Overall risk: Low

Recommendation: Approve for publication. No credential, token, private key, personal path, or private contact information was found in the tracked history or current publication set.

## Scope

- Reviewed all changed production, test, and documentation files.
- Reviewed the complete 44-commit Git history available before closeout.
- Reviewed `.gitignore`, tracked paths, historical sensitive-file names, commit author metadata, and current untracked files intended for commit.
- Focused deeply on `/v1/responses`, upstream request conversion, streaming lifecycle, logging, and privacy boundaries.

## What Changed

| File | Risk | Security effect |
|---|---|---|
| `src/agent_eyes/gateway/openai_gateway.py` | High | Removes unconditional persistence of complete Codex requests. |
| `src/agent_eyes/gateway/responses.py` | High | Converts compatible tool schemas and consumes the shared Router stream with explicit completion and cleanup. |
| `scripts/offline_responses_test.py` | Low | Adds protocol, error, isolation, and privacy regression tests. |
| `README.md`, troubleshooting and reports | Low | Documents verified behavior and limitations without secrets. |

## Security Analysis

### Trust Boundaries

- The gateway remains bound to `127.0.0.1` by default.
- Provider API keys remain in ignored local configuration and are not added to client requests or documentation.
- Responses input still enters the existing Router, tool guard, image validation, provider adapters, and per-turn cleanup path.
- Unsupported Responses-only tools are not forwarded to a Chat Completions provider that cannot interpret them.

### Adversarial Review

Attacker model: a local process able to call the loopback gateway, or a compromised upstream provider returning malformed or interrupted streams.

Reviewed scenarios:

1. A malformed tool definition reaches the main provider. Compatible function tools are normalized; unsupported types are omitted instead of causing schema confusion.
2. An upstream stream raises before completion. The adapter emits `response.failed`, then terminates cleanly; tests verify no configured fake key is returned.
3. A failed or completed request contaminates the next request. Shared Router per-turn cleanup remains active, and repeated-request tests use distinct response IDs.
4. A request contains private prompt, image, tool, or authorization content. The previous full-body disk log was removed; debug mode records only a redacted structural summary.

No exploitable security regression was identified in the changed paths.

## Secret And Privacy Scan

- Gitleaks 8.30.1 Git-history scan: 44 commits, about 800 KB, no leaks found.
- Gitleaks 8.30.1 current-directory scan: about 47.7 MB, no leaks found.
- Pattern scan covered OpenAI/GitHub-style tokens, private-key headers, credential assignments, personal absolute paths, and common private email domains.
- Historical path scan found no committed `config.toml`, `.env`, PEM/key, credential, or secret files.
- Commit authors use project-local placeholder addresses.
- Ignored local configuration, virtual environments, logs, caches, and build artifacts are excluded from publication.

The strings `agent-eyes-local` and `sk-secret-key-1234` are documented local/test placeholders, not live credentials.

## Test Coverage

- `compileall`: passed.
- Responses adapter tests: 88/88 assertions passed.
- Complete offline regression: 13 scripts, 467 PASS markers, 0 failures.
- Real Codex CLI, non-stream, stream, repeated request, long output, error, and image smoke results are recorded in the connectivity report.

## Blast Radius

- `responses_request_to_chat`: one production caller, directly covered by adapter tests.
- `responses_sse_stream`: one production caller, directly covered by success, error, heartbeat, completion, and real-client tests.
- Chat Completions, Router, vision pipeline, provider implementations, and the protected ZCode tag were not modified.

## Residual Limitations

- This review does not certify third-party provider security or future runtime configuration supplied by users.
- Codex namespace, hosted web-search, and end-to-end function-call result bridging remain unsupported rather than partially emulated.
- Local build artifacts were not published and were outside the Git-history review.

## Methodology

Strategy: focused differential review for a medium Python repository, with deep analysis of the high-risk network and logging changes.

Techniques: baseline diff and history review, Git blame/search, caller count, threat modeling, privacy-boundary review, deterministic tests, real-client validation, Gitleaks history/current-tree scans, and explicit publication-path inspection.

Confidence: High for the tracked repository history and files being published.
