# Per-Turn Isolation and Stream Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (\`- [ ]\`) syntax for tracking.

**Goal:** Give every request isolated lifecycle state and recover once from a main-provider stream failure before any model output, without repeating vision work or weakening tool passthrough.

**Architecture:** Add a request-local state object created at each public router entry point and passed only down that call stack. Keep visual caches shared but gate access using current-turn facts, validate current-image evidence before the main call, and coordinate streaming/fallback around one prepared message list and argument dictionary. Close nested generators in \`finally\` and emit safe lifecycle diagnostics.

**Tech Stack:** Python 3.13, dataclasses, httpx/OpenAI-compatible chat completions, standalone offline regression scripts, PyInstaller.

---

### Task 1: Add request-local lifecycle state

**Files:**
- Create: \`src/agent_eyes/core/request_state.py\`
- Create: \`scripts/offline_per_turn_stream_recovery_test.py\`
- Modify: \`src/agent_eyes/core/router.py\`

- [ ] **Step 1: Write the failing isolation test**

Create a focused offline test script using:

\`\`\`python
from agent_eyes.core.request_state import RequestState

def test_request_state_is_fresh_and_cleanup_is_local() -> None:
    first = RequestState.create(route="vision_to_main")
    second = RequestState.create(route="vision_to_main")
    first.current_turn_image_hashes.append("image-a")
    first.stream_buffer.append("partial")
    first.pending_delta = {"content": "partial"}
    first.cleanup()
    _assert(first.request_id != second.request_id, "request ids were reused")
    _assert(first.stream_closed and first.cleanup_done, "state was not cleaned")
    _assert(first.stream_buffer == [] and first.pending_delta is None, "buffers survived")
    _assert(second.current_turn_image_hashes == [], "cleanup mutated another request")
\`\`\`

Add a logger-spy test that invokes the router twice and expects two distinct lifecycle \`request_id\` values.

- [ ] **Step 2: Run the focused script and verify RED**

Run: \`.\\.venv\\Scripts\\python.exe scripts\\offline_per_turn_stream_recovery_test.py\`

Expected: import failure because \`agent_eyes.core.request_state\` does not exist.

- [ ] **Step 3: Implement the minimal state type**

Create this request-only dataclass; do not store it on \`Router\` or \`VisionPipeline\`:

\`\`\`python
@dataclass
class RequestState:
    request_id: str
    route: str
    current_turn_has_image: bool = False
    current_turn_images_count: int = 0
    current_turn_image_hashes: list[str] = field(default_factory=list)
    current_turn_visual_evidence: str | None = None
    explicit_reference_previous_image: bool = False
    should_reuse_last_visual_context: bool = False
    should_use_pure_text: bool = False
    should_call_vision: bool = False
    should_call_main: bool = False
    visual_evidence_injected: bool = False
    main_payload_has_visual_evidence: bool = False
    stream_started: bool = False
    first_token_received: bool = False
    stream_completed: bool = False
    stream_error: str = ""
    progress_emitted: bool = False
    fallback_attempted: bool = False
    fallback_success: bool = False
    stream_closed: bool = False
    cleanup_done: bool = False
    stream_buffer: list[str] = field(default_factory=list, repr=False)
    pending_delta: dict[str, Any] | None = field(default=None, repr=False)

    @classmethod
    def create(cls, route: str) -> "RequestState":
        return cls(request_id=uuid.uuid4().hex, route=route)

    def cleanup(self) -> None:
        self.stream_buffer.clear()
        self.pending_delta = None
        self.stream_closed = True
        self.cleanup_done = True
\`\`\`

- [ ] **Step 4: Create state at router entry points and log safely**

Pass state down the selected route call. Add one lifecycle log containing only request ID, route, counts, booleans and stable error kind. It must include all fields requested by the design and must not include prompt text, evidence text, URLs, paths or exception details.

- [ ] **Step 5: Run the focused script and verify GREEN**

Expected: state isolation and distinct-ID tests pass.

### Task 2: Enforce pure-text isolation and current-image evidence

**Files:**
- Modify: \`src/agent_eyes/core/history_clean.py\`
- Modify: \`src/agent_eyes/core/request_state.py\`
- Modify: \`src/agent_eyes/core/router.py\`
- Modify: \`scripts/offline_per_turn_stream_recovery_test.py\`

- [ ] **Step 1: Write failing routing/evidence tests**

Reuse fake pipelines/providers from existing offline tests to require:

\`\`\`python
def test_plain_text_after_images_has_no_visual_evidence() -> None:
    router, vision, main = _make_router()
    router.handle(_image_request([URL_A, URL_B], "分别说明"))
    router.handle(_text_request("你会不会唱歌？"))
    _assert(vision.call_count == 2, "plain text called vision")
    _assert(not _has_visual_context(main.calls[-1]), "old context polluted text")

def test_current_image_missing_evidence_fails_closed() -> None:
    router, vision, main = _make_router(pipeline=MissingEvidencePipeline())
    response = router.handle(_image_request([URL_A], "这是什么？"))
    _assert(response.error_kind == "image_error", "missing evidence reached main")
    _assert(main.calls == [], "main called without current evidence")
\`\`\`

Also verify “继续比较刚才那两张图” reuses bound evidence without increasing the vision call count.

- [ ] **Step 2: Run tests and verify RED**

Expected: missing-evidence test fails because there is no structural pre-main validation.

- [ ] **Step 3: Add structural evidence extraction**

Expose the existing visual context header as \`VISUAL_CONTEXT_HEADER\` and add:

\`\`\`python
def current_visual_evidence(messages: list[dict[str, Any]]) -> str | None:
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "system":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip().startswith(VISUAL_CONTEXT_HEADER):
            return content
    return None
\`\`\`

Populate image count, hashes, explicit reference, pure-text, reuse and vision decisions strictly from the current scan/classification.

- [ ] **Step 4: Validate prepared payload before both main call paths**

After \`_prepare_main_messages\`, record evidence flags. If \`current_turn_has_image\` is true and evidence is absent, return/yield a clean \`image_error\` without calling main. Do not require or inject evidence for pure text.

- [ ] **Step 5: Verify context behavior**

Run:

\`\`\`powershell
.\.venv\Scripts\python.exe scripts\offline_per_turn_stream_recovery_test.py
.\.venv\Scripts\python.exe scripts\offline_multi_image_context_test.py
.\.venv\Scripts\python.exe scripts\offline_harden_tool_leaks_stale_context_test.py
\`\`\`

Expected: all pass; pure text is clean, explicit references reuse, current images fail closed without evidence.

### Task 3: Add conservative main-stream fallback

**Files:**
- Modify: \`src/agent_eyes/core/router.py\`
- Modify: \`src/agent_eyes/gateway/stream.py\`
- Modify: \`scripts/offline_per_turn_stream_recovery_test.py\`

- [ ] **Step 1: Write failing fallback tests**

Add fake providers for three behaviors:

\`\`\`python
def test_stream_failure_before_output_falls_back_once() -> None:
    router, vision, main = _make_router(main=FailBeforeOutputThenComplete())
    chunks = list(router.handle_stream(_text_request("你好，只回复 ok", stream=True)))
    _assert(_content(chunks) == "ok", str(chunks))
    _assert(main.stream_calls == 1 and main.complete_calls == 1, "wrong retry count")

def test_image_stream_fallback_does_not_repeat_vision() -> None:
    router, vision, main = _make_router(main=FailBeforeOutputThenComplete())
    list(router.handle_stream(_image_request([URL_A], "这是什么？", stream=True)))
    _assert(vision.call_count == 1, "fallback repeated vision")

def test_stream_failure_after_output_does_not_fallback() -> None:
    router, vision, main = _make_router(main=EmitThenFail())
    chunks = list(router.handle_stream(_text_request("讲个笑话", stream=True)))
    _assert(main.complete_calls == 0, "fallback duplicated partial output")
    _assert(sum("error" in chunk for chunk in chunks) == 1, str(chunks))
\`\`\`

Also require fallback failure to return only \`上游模型响应中断，请稍后重试。\` and a repeated request to succeed with a new request ID.

- [ ] **Step 2: Run tests and verify RED**

Expected: the before-output case returns the current stream error rather than \`ok\`.

- [ ] **Step 3: Prepare inputs once and implement one fallback**

Compute \`final_messages\` and \`main_kwargs\` once. Set \`first_token_received\` before yielding any content, reasoning, structured tool, finish or usage delta. On provider stream exception, call \`provider.forward(final_messages, **main_kwargs)\` only when no output was observed and fallback was not attempted. Convert \`ProviderCallResult\` into normalized deltas and pass them through the existing \`guard_stream\`.

- [ ] **Step 4: Guarantee cleanup**

Retain the provider iterator. In \`finally\`, call its \`close()\` when available, clear request buffers, mark cleanup, and log lifecycle state. In \`sse_stream\`, retain and close the router iterator in \`finally\` so client disconnect propagates immediately.

- [ ] **Step 5: Verify fallback, SSE and tools**

Run:

\`\`\`powershell
.\.venv\Scripts\python.exe scripts\offline_per_turn_stream_recovery_test.py
.\.venv\Scripts\python.exe scripts\offline_stream_status_isolation_test.py
.\.venv\Scripts\python.exe scripts\offline_main_vision_stream_and_tools_test.py
.\.venv\Scripts\python.exe scripts\offline_preserve_tools_block_fake_text_test.py
\`\`\`

Expected: one fallback only before output, no vision retry, one clean error after output, one SSE finish, structured tool fields preserved.

### Task 4: Register, package and commit

**Files:**
- Modify: \`scripts/run-offline-vision-tests.bat\`
- Rebuild: \`dist/AgentEyes.exe\`

- [ ] **Step 1: Register the focused regression**

Add:

\`\`\`bat
python scripts/offline_per_turn_stream_recovery_test.py
if errorlevel 1 exit /b %errorlevel%
\`\`\`

- [ ] **Step 2: Run every offline test**

Run: \`Get-ChildItem scripts\\offline_*_test.py | ForEach-Object { & .\\.venv\\Scripts\\python.exe $_.FullName; if ($LASTEXITCODE -ne 0) { throw "failed: $($_.Name)" } }\`

Expected: every script exits 0.

- [ ] **Step 3: Run static and dependency checks**

Run \`python -m compileall -q src scripts\`, \`python -m pip check\`, and \`git diff --check\` with the repository virtual environment.

Expected: all exit 0.

- [ ] **Step 4: Rebuild and launch-check the EXE**

Run: \`.\\.venv\\Scripts\\python.exe -m PyInstaller AgentEyes.spec --noconfirm --clean\`

Verify \`dist\\AgentEyes.exe\` exists, start it, confirm a matching child process has \`MainWindowHandle -ne 0\`, then stop only the processes launched for this check.

- [ ] **Step 5: Security and requirement audit**

Confirm lifecycle logs contain no prompts, evidence text, URLs, paths, tokens or raw provider bodies; client errors contain no exception detail; fallback never invokes vision; `tools`, `tool_choice`, `tool_calls`, `function_call`, usage and finish semantics remain intact; and all 13 requested report items have code or test evidence.

- [ ] **Step 6: Commit**

Stage the focused source, tests, plan and rebuilt executable, then run:

\`\`\`powershell
git commit -m "fix: isolate per-turn state and recover stream failures"
\`\`\`

Expected: the implementation commit succeeds and the worktree is clean.
