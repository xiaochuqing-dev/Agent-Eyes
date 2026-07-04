# Quiet Progress and Cached Current-Turn Images Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Quiet Agent Eyes progress during text/tool loops, reuse exact cached context whenever the current turn contains a known image, and recognize additional structured image attachment shapes.

**Architecture:** Extend the existing image utility with a compatibility-preserving attachment scanner, then adjust only the existing router branches and progress predicates. Keep provider, tool forwarding, history cleaning, and gateway serialization unchanged.

**Tech Stack:** Python 3.11+, FastAPI, httpx, Pillow, existing offline script tests, PyInstaller

---

### Task 1: Add failing routing and progress regressions

**Files:**
- Modify: `scripts/offline_multiturn_image_test.py:296-469`
- Modify: `scripts/offline_harden_tool_leaks_stale_context_test.py:560-650`

- [ ] **Step 1: Change the cached-current-image expectation**

Update the repeated-image scenarios so an attached known image is reused even when the prompt has no image-reference keyword:

```python
resp2 = router.handle({
    "model": "agent-eyes-main-vision",
    "messages": [_user_img_msg("下一步呢？", url)],
})
R.check("vision未重复调用", _vision_called(vh) == v1)
R.check("当前轮缓存图仍计为有图", resp2.had_images is True)
R.check("复用精确hash上下文", _injected_context_text(mh) != "")
```

- [ ] **Step 2: Add compact/verbose/tool-loop progress assertions**

Add streaming assertions equivalent to:

```python
router.settings.progress_mode = "compact"
plain = list(router.handle_stream({"messages": [_user_text_msg("你好")]}))
R.check("compact纯文本无进度", not any("progress" in d for d in plain))

tool_turn = list(router.handle_stream({"messages": [
    {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "1", "content": "ok"},
]}))
R.check("compact工具续跑无进度", not any("progress" in d for d in tool_turn))

router.settings.progress_mode = "verbose"
verbose = list(router.handle_stream({"messages": [_user_text_msg("你好")]}))
R.check("verbose有路由进度", any("progress" in d for d in verbose))
```

- [ ] **Step 3: Run the focused scripts and verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe scripts\offline_multiturn_image_test.py
.\.venv\Scripts\python.exe scripts\offline_harden_tool_leaks_stale_context_test.py
```

Expected: failures for cached current-image reuse and compact progress suppression; existing tool passthrough assertions remain green.

### Task 2: Normalize structured image attachments safely

**Files:**
- Modify: `src/agent_eyes/utils/image.py:12-243`
- Create: `scripts/offline_image_attachment_test.py`
- Modify: `scripts/run-offline-vision-tests.bat`

- [ ] **Step 1: Write attachment scanner tests**

Cover canonical `image_url`, `input_image`, base64 source, structured `attachments[].file_path`, and unsupported image-like cards:

```python
scan = scan_last_user_image_attachments([{"role": "user", "content": [
    {"type": "input_image", "image_url": data_url},
]}])
assert len(scan.blocks) == 1
assert scan.source_types == ["input_image"]

scan = scan_last_user_image_attachments([{"role": "user", "content": "看图", "attachments": [
    {"content_type": "image/png", "file_path": str(image_path)},
]}])
assert len(scan.blocks) == 1

scan = scan_last_user_image_attachments([{"role": "user", "attachments": [
    {"content_type": "image/png", "name": "missing.png"},
]}])
assert scan.unsupported_types
```

- [ ] **Step 2: Run the new test and verify RED**

Run: `.\.venv\Scripts\python.exe scripts\offline_image_attachment_test.py`

Expected: import failure because `scan_last_user_image_attachments` does not exist.

- [ ] **Step 3: Add the minimal scanner**

Add a small result type and keep the old public detector as a wrapper:

```python
@dataclass
class ImageAttachmentScan:
    blocks: list[dict] = field(default_factory=list)
    source_types: list[str] = field(default_factory=list)
    unsupported_types: list[str] = field(default_factory=list)

def _iter_structured_image_sources(message: dict):
    content = message.get("content")
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        block_type = str(block.get("type") or "")
        if block_type not in ("image_url", "image", "input_image"):
            continue
        image_url = block.get("image_url")
        value = image_url.get("url") if isinstance(image_url, dict) else image_url
        source = block.get("source")
        if not value and isinstance(source, dict) and source.get("type") == "base64":
            value = f"data:{source.get('media_type', 'image/png')};base64,{source.get('data', '')}"
        yield block_type, value
    for attachment in message.get("attachments") or []:
        if not isinstance(attachment, dict):
            continue
        mime = str(attachment.get("content_type") or attachment.get("mime_type") or "")
        if mime.startswith("image/"):
            yield "attachment", (
                attachment.get("url") or attachment.get("file_path") or attachment.get("path")
            )

def scan_last_user_image_attachments(messages: list[dict]) -> ImageAttachmentScan:
    last_user = next(
        (m for m in reversed(messages or []) if isinstance(m, dict) and m.get("role") == "user"),
        None,
    )
    if last_user is None:
        return ImageAttachmentScan()
    result = ImageAttachmentScan()
    for source_type, value in _iter_structured_image_sources(last_user):
        if value:
            result.blocks.append({"type": "image_url", "image_url": {"url": value}})
            result.source_types.append(source_type)
        else:
            result.unsupported_types.append(source_type)
    return result

def find_image_blocks_in_last_user_message(messages: list[dict]) -> list[dict]:
    return scan_last_user_image_attachments(messages).blocks
```

Support only explicit structured fields. Convert `{type: "base64", media_type, data}` to a data URL. Record image-like structures without a usable source in `unsupported_types`.

- [ ] **Step 4: Add bounded local-file resolution**

Extend `resolve_image_block` through a dedicated helper:

```python
MAX_LOCAL_IMAGE_BYTES = MAX_REMOTE_IMAGE_BYTES

def _resolve_local_path(value: str) -> ImageRef:
    path = Path(value.removeprefix("file://")).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ImageFetchError("本地图片路径无效或文件不存在")
    if path.stat().st_size > MAX_LOCAL_IMAGE_BYTES:
        raise ImageFetchError("本地图片超过大小上限")
    raw = path.read_bytes()
    return ImageRef(source_repr=f"local:{path.name}", mime=_mime_from_suffix(path.suffix), data=raw)
```

Do not scan user text for paths, do not log full paths, and let Pillow validation reject non-image bytes before provider use.

- [ ] **Step 5: Run attachment tests and verify GREEN**

Run: `.\.venv\Scripts\python.exe scripts\offline_image_attachment_test.py`

Expected: all attachment-shape, invalid-path, oversized-file, and unsupported-card assertions pass.

### Task 3: Apply focused route, progress, and diagnostics policies

**Files:**
- Modify: `src/agent_eyes/config/settings.py:42-51,220-230,290-298`
- Modify: `src/agent_eyes/core/router.py:35-50,230-338,364-620`
- Modify: `config.example.toml:50-51`
- Modify: `README.md:208-229`

- [ ] **Step 1: Add normalized progress modes**

```python
PROGRESS_SILENT = "silent"
PROGRESS_COMPACT = "compact"
PROGRESS_VERBOSE = "verbose"
PROGRESS_OFF = "off"
ALL_PROGRESS_MODES = (PROGRESS_SILENT, PROGRESS_COMPACT, PROGRESS_VERBOSE)

def normalize_progress_mode(value: object) -> str:
    mode = str(value or PROGRESS_COMPACT).lower()
    if mode == PROGRESS_OFF:
        return PROGRESS_SILENT
    return mode if mode in ALL_PROGRESS_MODES else PROGRESS_COMPACT
```

Normalize values when loading and applying settings while still accepting existing `off` config files.

- [ ] **Step 2: Reuse known current-turn hashes without keyword gating**

In both non-streaming and streaming routes, reject `scan.unsupported_types` with an explicit `image_error`, then replace `cls.known_hashes and user_refs_prev` with the current-attachment branch:

```python
elif cls.known_hashes:
    reused = _reuse_rewritten_messages_for_hashes(
        self.pipeline, messages, cls.known_hashes
    )
    if reused is None:
        return/yield explicit image_error
    forward_messages = reused
    had_images = True
    vision_used = False
```

Keep the no-current-image `user_refs_prev` branch unchanged. Never substitute another hash's context.

- [ ] **Step 3: Gate progress by policy**

Use small router predicates rather than rewriting stream handling:

```python
def _progress_verbose(self) -> bool:
    return normalize_progress_mode(self.settings.progress_mode) == PROGRESS_VERBOSE

def _progress_visual(self) -> bool:
    return normalize_progress_mode(self.settings.progress_mode) in (
        PROGRESS_COMPACT, PROGRESS_VERBOSE,
    )
```

Emit request/route/plain-text hints only in verbose mode. Emit new-image and cache-reuse hints in compact or verbose mode. Errors continue through existing `error` deltas in every mode.

- [ ] **Step 4: Add safe diagnostic logging**

Log one metadata-only line per routed request:

```python
self.logger.debug(
    "route_state "
    f"current_turn_images_count={len(scan.blocks)} "
    f"current_turn_image_hashes={_short_hashes(cls.all_last_user_hashes)} "
    f"new_image_hashes={_short_hashes(cls.new_hashes)} "
    f"cached_current_image_hashes={_short_hashes(cls.known_hashes)} "
    f"route_decision={decision} progress_emitted={progress_emitted} "
    f"is_tool_result_turn={is_tool_result_turn} "
    f"is_internal_agent_continue_turn={is_internal_continue} "
    f"status_suppressed={status_suppressed}"
)
```

Use hash prefixes and attachment type names only; exclude image bytes, URLs, API keys, message text, and full file paths.

- [ ] **Step 5: Run focused tests and verify GREEN**

Run:

```powershell
.\.venv\Scripts\python.exe scripts\offline_multiturn_image_test.py
.\.venv\Scripts\python.exe scripts\offline_harden_tool_leaks_stale_context_test.py
.\.venv\Scripts\python.exe scripts\offline_preserve_tools_block_fake_text_test.py
```

Expected: cached current attachments reuse context, compact text/tool turns are quiet, verbose emits diagnostics, and tool fields remain preserved.

### Task 4: Full verification, package, and commit

**Files:**
- Modify: `scripts/run-offline-vision-tests.bat`
- Generated artifact: `dist/AgentEyes.exe`

- [ ] **Step 1: Run syntax and full offline verification**

Run:

```powershell
.\.venv\Scripts\python.exe -m compileall -q src scripts
$tests = Get-ChildItem scripts\offline_*_test.py | Sort-Object Name
foreach ($test in $tests) { & .\.venv\Scripts\python.exe $test.FullName; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
```

Expected: exit code 0 and zero failed assertions.

- [ ] **Step 2: Inspect the diff for scope and secrets**

Run:

```powershell
git diff --check
git diff --stat
git diff -- src scripts config.example.toml README.md
```

Expected: only planned files changed, no API keys, image data, generated logs, or unrelated formatting.

- [ ] **Step 3: Rebuild the executable**

Run: `cmd /c scripts\build-exe.bat`

Expected: exit code 0 and `dist\AgentEyes.exe` exists with a fresh modification time.

- [ ] **Step 4: Commit the implementation**

```powershell
git add .
git commit -m "fix: quiet progress noise and reuse cached current-turn images"
```

- [ ] **Step 5: Verify the committed tree**

Run: `git status --short` and `git log -3 --oneline`

Expected: clean worktree and the required implementation commit at `HEAD`.
