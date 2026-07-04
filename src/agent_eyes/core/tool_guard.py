"""Tool-call guard (Agent Eyes — preserve real tool calls, block fake tool text).

Agent Eyes is a *vision gateway*. Its job is to add vision to a plain-text main
model, NOT to disable the agent client's own tool-calling capability. ZCode /
Codex / OpenAI-compatible agent clients send real structured tool fields
(``tools`` / ``tool_choice`` / ``tool_calls`` / ``function_call`` ...) and
expect structured ``tool_calls`` back. Agent Eyes must **transparently forward**
those, and only intercept *fake* tool-call text — i.e. a plain-text main model
that hallucinates ``<tool_call>`` / DSML / ``invoke name=`` protocol fragments
into its **content** string.

Three responsibilities live here, all at the generic core/pipeline layer (never
inside a provider):

1. **Tool-mode policy** (:data:`ALL_TOOL_MODES` + :func:`normalize_tool_mode`):
   three modes govern how tool fields are handled end-to-end:
     * ``passthrough``           — forward everything, block nothing.
     * ``block_fake_text_only``  — forward real tool fields AND structured
                                   ``tool_calls``; only intercept fake tool-call
                                   *text* in assistant content. (DEFAULT)
     * ``disabled``              — strip all tool fields + inject the no-tools
                                   constraint; pure chat / vision-Q&A only.

2. **Input hardening** (:func:`strip_tool_fields`): ONLY in ``disabled`` mode do
   we remove ``tools`` / ``tool_choice`` / ``functions`` / ``function_call`` /
   ``parallel_tool_calls`` / ``web_search_options``. In the other two modes the
   fields are preserved so the agent client keeps its tool capability. Stripping
   is logged at debug level as ``ignored_tool_fields``.

3. **Output hardening** (:func:`detect_pseudo_tool_call` +
   :func:`guard_content` / :func:`guard_stream`): when the main model emits a
   pseudo tool-call **as ordinary content text** (``<tool_call>``,
   ``<function_calls>``, a JSON ``tool_calls`` array, ``invoke``/``run``
   commands, DSML ``name="..."`` ...) we intercept that *text* and replace it
   with a natural-language note. Structured ``tool_calls`` / ``function_call``
   *fields* on a delta are **real tool calls** and are passed through untouched.

Both halves are provider/client-agnostic: they pattern-match on structure, not
on any specific tool name, so they work for ZCode / Codex / OpenAI-compatible
clients and for any plain-text main model (DeepSeek, GLM, custom, ...).

Streaming hardening: the guard no longer inspects only the *leading* content
window. A pseudo tool-call fragment can appear mid-output (after a paragraph of
clean prose that fills the early buffer and gets flushed). We therefore scan
*continuously*: every incoming content delta is appended to a small sliding
buffer and re-checked, so a ``<tool_call>`` appearing at any position is caught
before it leaks. Once a stream is committed clean, we still scan subsequent
deltas incrementally (cheap substring check) rather than passing them through
raw.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterator

# ---------------------------------------------------------------------------
# 0. Tool-mode policy.
# ---------------------------------------------------------------------------
# Three modes govern tool handling across the whole gateway. The default
# (``block_fake_text_only``) keeps agent clients' tool capability intact while
# still protecting plain-text main models from leaking fake tool-call text.
TOOL_MODE_PASSTHROUGH = "passthrough"
TOOL_MODE_BLOCK_FAKE_TEXT = "block_fake_text_only"
TOOL_MODE_DISABLED = "disabled"
ALL_TOOL_MODES = (
    TOOL_MODE_BLOCK_FAKE_TEXT,
    TOOL_MODE_PASSTHROUGH,
    TOOL_MODE_DISABLED,
)
DEFAULT_TOOL_MODE = TOOL_MODE_BLOCK_FAKE_TEXT


def normalize_tool_mode(value: Any) -> str:
    """Validate / coerce ``value`` to a known tool_mode. Falls back to default."""
    if not value:
        return DEFAULT_TOOL_MODE
    s = str(value).strip().lower()
    # Backwards-compat: the old ``tool_guard_constraint`` bool mapped True ->
    # inject the no-tools constraint. Accept legacy spellings too.
    if s in ("true", "1", "yes", "on"):
        return TOOL_MODE_DISABLED
    if s in ("false", "0", "no", "off"):
        return TOOL_MODE_BLOCK_FAKE_TEXT
    if s in ALL_TOOL_MODES:
        return s
    # Common short aliases.
    if s in ("block", "block_fake", "fake"):
        return TOOL_MODE_BLOCK_FAKE_TEXT
    if s in ("disable", "off_tools", "no_tools"):
        return TOOL_MODE_DISABLED
    return DEFAULT_TOOL_MODE


def should_strip_tool_fields(tool_mode: str) -> bool:
    """True iff the given mode strips tool fields from the request body."""
    return normalize_tool_mode(tool_mode) == TOOL_MODE_DISABLED


def should_inject_no_tools_constraint(tool_mode: str) -> bool:
    """True iff the given mode injects the no-tools system constraint."""
    return normalize_tool_mode(tool_mode) == TOOL_MODE_DISABLED


# ---------------------------------------------------------------------------
# 1. Input hardening: strip tool-bearing fields from a request body (disabled
#    mode only).
# ---------------------------------------------------------------------------
# Fields that carry tool/function capability. In ``disabled`` mode we remove
# them so a plain-text model is never induced to emit pseudo tool-call text. In
# the other two modes they are preserved so agent clients keep their tools.
_TOOL_REQUEST_FIELDS: tuple[str, ...] = (
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "functions",
    "function_call",
    "web_search_options",
)


def strip_tool_fields(
    body: dict[str, Any],
    tool_mode: str = DEFAULT_TOOL_MODE,
    logger=None,
) -> dict[str, Any]:
    """Return a shallow copy of ``body`` with tool/function fields removed.

    Only acts in ``disabled`` mode. In ``passthrough`` / ``block_fake_text_only``
    the body is returned unchanged so the agent client's real tool fields reach
    the main model. Never mutates the input. Records the removed field names via
    ``logger.debug(...)`` when a debug logger is supplied, so the operator can
    see *which* tool fields a client tried to send. No tool names, no payloads,
    no keys are logged — only the field-name list.
    """
    if not isinstance(body, dict):
        return body
    if not should_strip_tool_fields(tool_mode):
        return body
    removed = [k for k in _TOOL_REQUEST_FIELDS if k in body]
    if not removed:
        return body
    out = {k: v for k, v in body.items() if k not in _TOOL_REQUEST_FIELDS}
    if logger is not None:
        try:
            logger.debug(f"ignored_tool_fields={removed}")
        except Exception:  # noqa: BLE001 - logging must never break the request
            pass
    return out


def messages_contain_tool_results(messages: list[dict[str, Any]]) -> bool:
    """Cheap check: does the message history carry tool / function results?

    Some clients (Codex agent mode) re-send prior ``tool`` / ``function`` role
    messages. In ``disabled`` mode that nudges the main model toward emitting
    more tool calls, so we flag the request for the no-tools constraint. In the
    other modes this is normal agent context and is preserved.
    """
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        if role in ("tool", "function"):
            return True
        # A tool_call on an assistant turn is a strong agent-context signal.
        if role == "assistant" and (m.get("tool_calls") or m.get("function_call")):
            return True
    return False


# ---------------------------------------------------------------------------
# 2. Output hardening: detect pseudo tool-call text the main model emits.
# ---------------------------------------------------------------------------
# Patterns are deliberately *structural* (tag-based / JSON-key-based), not
# keyword-based. A mention of the bare word "WebSearch" or "bash" inside prose
# must NOT trip the guard — only an actual tool-call *protocol fragment* should.
#
# Two tiers:
#   * ``_PSEUDO_TOOL_PATTERNS`` — full structural patterns (need the whole
#     fragment, e.g. an opening tag or a JSON name+arguments pair). These are
#     unambiguous tool-call protocol.
#   * ``_TAG_OPEN_ANCHORS`` — short literal anchors (e.g. ``<tool_call``,
#     ``<function_call``, ``<invoke``) used by the streaming guard's continuous
#     substring pre-check. When one of these substrings appears we hold back
#     content until either a full pattern matches (block) or enough chars pass
#     without forming a real tag (flush).
_PSEUDO_TOOL_PATTERNS: tuple[re.Pattern[str], ...] = (
    # XML-ish tags: <tool_call ...>, </tool_call>, <function_calls>, <invoke ...>,
    # <function ...>, <call ...>, <antml:invoke>, <plugin ...>. We require a
    # closing ">" boundary so "<tool" inside prose doesn't match.
    re.compile(r"<\s*(?:tool_call|tool_calls|function_calls?|invoke|function|call|plugin|antml:invoke|antml:parameter|execute)\b[^>]*>", re.IGNORECASE),
    re.compile(r"</\s*(?:tool_call|tool_calls|function_calls?|invoke|function|call|plugin|antml:invoke|antml:parameter|execute)\s*>", re.IGNORECASE),
    # A JSON object that *names* a tool: {"name": "...", "arguments": {...}}
    # only counts when "arguments" (or "parameters") is also present — that pair
    # is the tool-call schema, not ordinary prose.
    re.compile(r'"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{', re.IGNORECASE),
    re.compile(r'"arguments"\s*:\s*\{[^}]*\}\s*,\s*"name"\s*:\s*"', re.IGNORECASE),
    # MCP / JSON-RPC tool envelope.
    re.compile(r'"jsonrpc"\s*:\s*"2\.0"\s*,\s*"method"\s*:\s*"(?:tools/call|tools/list)"', re.IGNORECASE),
    # DSML invoke / function blocks (name="..." attribute form).
    re.compile(r'<\s*invoke\s+name\s*=', re.IGNORECASE),
    re.compile(r'<\s*function\s+name\s*=', re.IGNORECASE),
    # A bare ``name="ToolName"`` attribute fragment that tool-call envelopes use
    # (DSML / Claude-style). Anchored on the quote so prose like "the name is
    # 'List' " does NOT match. The attribute form ``name="..."`` immediately
    # followed by a tool-ish payload is a strong protocol signal.
    re.compile(r'name\s*=\s*"(?:List|Read|Edit|Write|Shell|Bash|WebSearch|Grep|Glob|WebFetch|TodoWrite|Task|ExitPlanMode|EnterPlanMode|AskUserQuestion)"', re.IGNORECASE),
    # A ``<parameter>`` / ``<parameter name=...>`` block only ever appears inside
    # a DSML/Anthropic tool-call envelope, never in normal prose.
    re.compile(r"<\s*parameter(?:\s+name\s*=)?[^>]*>", re.IGNORECASE),
)

# Short literal anchors the streaming guard uses to know "a tool-call tag may be
# opening here, hold content back until we can tell". Kept lowercase for a
# case-insensitive substring pre-check. Each must be long enough to not appear
# inside ordinary prose; we deliberately do NOT include bare words like "bash"
# or "WebSearch" here — only tag/protocol openers.
_TAG_OPEN_ANCHORS: tuple[str, ...] = (
    "<tool_call",
    "</tool_call",
    "<tool_calls",
    "<function_call",
    "</function_call",
    "<function_calls",
    "<invoke",
    "</invoke",
    "<antml:invoke",
    "<antml:parameter",
    "<function ",
    "<call ",
    "<plugin ",
    "<execute",
    "<parameter",
)

# The natural-language explanation returned when a *fake* tool-call text
# fragment is blocked. Phrased to make clear this is about fake *text*, not
# about disabling the client's real tool capability.
_BLOCKED_NOTICE = (
    "[Agent Eyes] 检测到模型试图以普通文本输出伪工具调用协议（如 <tool_call> / invoke / "
    "DSML），但该内容未被识别为结构化工具调用，已拦截以免误导。"
    "如需执行命令、读文件或网页搜索，请让客户端通过其原生工具调用能力发起。"
)

# The system-level constraint injected (as a system message) before the main
# model is called IN DISABLED MODE ONLY, so a plain-text model does not
# hallucinate tool-call protocols. Generic — never names a specific tool.
# Note: phrased to avoid the literal "视觉上下文" so it is distinguishable from
# the pipeline's injected visual-context block.
_NO_TOOLS_CONSTRAINT = (
    "[Agent Eyes 工具协议约束] 当前为视觉增强网关模式，不支持工具调用。"
    "你不能调用工具，不能输出 XML/JSON/DSML 形式的 "
    "tool_call/function_call/bash/WebSearch/powershell/invoke。"
    "你只能基于已有文本和已注入的图片证据，用自然语言回答。"
    "如果需要工具执行，请说明当前模式不支持工具执行。"
)


@dataclass
class GuardVerdict:
    """Result of inspecting a piece of main-model output for pseudo tool calls."""

    blocked: bool
    # The text to emit instead when blocked. Empty when not blocked.
    replacement: str = ""
    # A short stable label for logging (never a tool name / payload).
    reason: str = ""


def detect_pseudo_tool_call(text: str) -> GuardVerdict:
    """Inspect ``text`` for a pseudo tool-call protocol fragment.

    Returns a :class:`GuardVerdict`. When ``blocked`` is True the caller MUST
    NOT forward ``text``; emit ``replacement`` instead. Detection is
    structural: a bare word like "WebSearch" or "bash" inside a sentence does
    NOT count — only an actual ``<tool_call>`` / JSON ``tool_calls`` array /
    ``invoke name=`` fragment does. This inspects **content text only**;
    structured ``tool_calls`` / ``function_call`` fields are real tool calls
    and are never routed through here.
    """
    if not text:
        return GuardVerdict(blocked=False)
    # Fast path: no "<" and no '"' -> definitely no protocol fragment.
    if "<" not in text and '"' not in text:
        return GuardVerdict(blocked=False)
    for pat in _PSEUDO_TOOL_PATTERNS:
        if pat.search(text):
            return GuardVerdict(blocked=True, replacement=_BLOCKED_NOTICE, reason="pseudo_tool_call")
    return GuardVerdict(blocked=False)


def _content_may_open_tag(text: str) -> bool:
    """Cheap substring pre-check: could ``text`` contain a tool-call tag opener?

    Used by the streaming guard to decide whether to hold back a delta until we
    can run the full pattern match. Case-insensitive on a lowercased copy. This
    is intentionally permissive (false positives just delay a flush by a few
    chars); false negatives would let a tag leak, so we lean toward "hold".
    """
    if "<" not in text and '"' not in text:
        return False
    low = text.lower()
    return any(a in low for a in _TAG_OPEN_ANCHORS)


def _has_structured_tool_call_field(delta: dict[str, Any]) -> bool:
    """Does this delta carry a *real* structured tool_calls / function_call?

    This is a REAL tool call (the agent client's protocol), NOT fake text. The
    streaming guard uses this to forward such deltas untouched instead of
    routing their (possibly empty) content through the text guard.
    """
    tc = delta.get("tool_calls")
    fc = delta.get("function_call")
    return bool(tc) or bool(fc)


# ---------------------------------------------------------------------------
# 3. Non-streaming guard: inspect the full content before it leaves.
# ---------------------------------------------------------------------------
def guard_content(
    content: str,
    tool_mode: str = DEFAULT_TOOL_MODE,
) -> tuple[str, bool]:
    """Inspect final non-streaming content. Returns (safe_text, was_blocked).

    Only content *text* is inspected, and ONLY in ``block_fake_text_only`` and
    ``disabled`` modes. In ``passthrough`` mode nothing is blocked. Structured
    tool_calls are handled by the caller (router) and passed through separately;
    they never reach here.
    """
    if not content:
        return content, False
    if normalize_tool_mode(tool_mode) == TOOL_MODE_PASSTHROUGH:
        return content, False
    v = detect_pseudo_tool_call(content)
    if v.blocked:
        return v.replacement, True
    return content, False


# ---------------------------------------------------------------------------
# 4. Streaming guard: CONTINUOUSLY scan every content delta for pseudo tool
#    calls. A tool-call fragment can appear mid-output (after a paragraph of
#    clean prose), so we must not stop scanning once the leading window is
#    flushed. Strategy:
#      * ``reasoning`` deltas are forwarded immediately (the thinking stream
#        must stay live; tool-call protocols only appear in the *content*).
#      * A delta carrying a structured ``tool_calls`` / ``function_call`` field
#        is a REAL tool call — forward it UNTOUCHED (do not block, do not strip
#        the field). Only its *content* text, if any, is still text-guarded.
#      * Each content delta is appended to a small rolling buffer and the FULL
#        accumulated-so-far content is re-scanned every time. If a pattern is
#        found, we block: emit the notice once, then suppress all further
#        *content* (usage / finish_reason still pass through so the SSE
#        lifecycle stays well-formed).
#      * To keep latency low and avoid re-scanning the whole output on every
#        token, we only run the full regex match when (a) we haven't yet
#        decided clean, OR (b) a cheap substring pre-check says a tag opener
#        might be present in the new delta. Once we have committed clean AND
#        the pre-check stays negative, deltas pass through verbatim.
#    The buffer is capped so a very long clean answer does not keep growing
#    memory; once the accumulated content exceeds the cap and no anchor is
#    pending, we drop the buffer and switch to passthrough-with-precheck mode.
# ---------------------------------------------------------------------------
# How many leading content chars we buffer before committing to "clean so far"
# and switching to the cheaper passthrough-with-precheck mode. Pseudo tool-call
# fragments open within the first few tokens, and once a few hundred chars of
# clean prose have streamed we can trust the model isn't starting a tool-call
# envelope — but we STILL keep scanning incoming deltas via the cheap anchor
# pre-check, so a mid-output ``<tool_call>`` is caught.
_STREAM_INSPECT_WINDOW = 512
# Rolling buffer cap for the post-decide-clean passthrough path. We keep a tail
# of this many chars so an anchor that straddles two deltas is still caught.
_STREAM_TAIL_KEEP = 128


@dataclass
class StreamGuardState:
    """Mutable state carried across deltas by :func:`guard_stream`."""

    decided: bool = False
    blocked: bool = False
    # Rolling accumulation of content seen so far (only the un-flushed tail).
    buffer: list[str] = field(default_factory=list)
    buffered_len: int = 0
    # Whether we have already emitted the blocked notice (so we only send once).
    notice_sent: bool = False
    # Whether *any* content delta has been seen (used to suppress a trailing
    # empty finish when we replaced everything).
    saw_content: bool = False
    # After we commit clean, we keep a small rolling tail so an anchor that
    # straddles deltas is still detected. ``tail`` holds the most recent chars.
    tail: str = ""


def guard_stream(
    deltas: Iterator[dict[str, Any]],
    logger=None,
    tool_mode: str = DEFAULT_TOOL_MODE,
) -> Iterator[dict[str, Any]]:
    """Filter a main-model delta stream, blocking pseudo tool-call *text*.

    Continuous-scan strategy:

      * In ``passthrough`` mode nothing is blocked — deltas are forwarded raw.
      * ``reasoning`` deltas are forwarded immediately (the thinking stream must
        stay live; tool-call protocols only appear in the *content*, not the
        thinking, and even if they did, leaking thinking text is harmless).
      * A delta carrying a structured ``tool_calls`` / ``function_call`` field
        is a REAL tool call from the agent protocol. It is forwarded UNTOUCHED
        — the field is never stripped, never blocked. (This is the fix that
        restores ZCode / Codex tool capability.) Any *content* on the same
        delta is still run through the text guard.
      * The leading content is buffered up to ``_STREAM_INSPECT_WINDOW`` chars.
        As soon as a pseudo tool-call pattern is found we BLOCK; if the buffer
        fills without one we flush it and switch to passthrough mode.
      * In passthrough-with-precheck mode we still run a cheap substring
        pre-check on EVERY incoming content delta. If a tool-call tag opener
        *might* be present, we hold that delta (plus a rolling tail) and re-run
        the full pattern match — so a ``<tool_call>`` appearing mid-output is
        caught before it leaks. If the pre-check stays negative, the delta
        passes through raw.
    """
    state = StreamGuardState()

    # passthrough mode: forward everything, block nothing.
    if normalize_tool_mode(tool_mode) == TOOL_MODE_PASSTHROUGH:
        for delta in deltas:
            yield delta
        return

    def _emit_notice_once(reason: str) -> Iterator[dict[str, Any]]:
        if not state.notice_sent:
            state.notice_sent = True
            yield {"content": _BLOCKED_NOTICE}
        if logger is not None:
            try:
                logger.debug(f"pseudo_tool_call_blocked reason={reason}")
            except Exception:  # noqa: BLE001
                pass

    def _scan_buffer_for_block() -> bool:
        """Run the full pattern match on the current buffer. Returns True if
        blocked (and emits the notice as a side effect via the outer scope)."""
        joined = "".join(state.buffer)
        v = detect_pseudo_tool_call(joined)
        if v.blocked:
            state.decided = True
            state.blocked = True
            return True
        return False

    def _flush_buffered_content() -> Iterator[dict[str, Any]]:
        """Flush the buffered content (with a final pseudo-tool-call check).

        Called when a lifecycle signal (finish_reason / usage / structured
        tool_calls) arrives WHILE content is still buffered, and again at stream
        end. This guarantees buffered content is emitted BEFORE any finish_reason
        delta — otherwise clients that close the stream on finish_reason would
        drop the trailing content (the "stuck at 正在交给主模型分析" symptom for
        short vision-Q&A answers that never reach the 512-char inspect window).
        """
        if not state.buffer:
            return
        joined = "".join(state.buffer)
        v = detect_pseudo_tool_call(joined)
        if v.blocked:
            yield from _emit_notice_once("pattern_match")
            return
        # Commit clean: the buffered text is safe to emit.
        state.decided = True
        state.blocked = False
        state.tail = joined[-_STREAM_TAIL_KEEP:]
        state.buffer = []
        state.buffered_len = 0
        yield {"content": joined}

    for delta in deltas:
        # A structured tool_calls / function_call field is a REAL tool call.
        # Forward the whole delta untouched; only its content text (if any) is
        # still subject to the text guard below. We do NOT strip the field and
        # we do NOT block on it.
        has_structured = _has_structured_tool_call_field(delta)

        # Reasoning passes through untouched (keeps the thinking stream live).
        reasoning = delta.get("reasoning")
        content = delta.get("content")
        has_content = content is not None and content != ""

        # If this delta carries a real structured tool call, pass it through
        # verbatim (the field survives to the client). We still text-guard any
        # content on the same delta by routing it through the normal path below;
        # the structured field itself is re-attached to the emitted delta.
        if has_structured and not has_content:
            # Pure structured tool-call delta. BUT if content is still buffered
            # from earlier, flush it first so it isn't stranded behind this
            # structured/lifecycle delta.
            if not state.decided and state.buffer:
                yield from _flush_buffered_content()
            yield delta
            continue

        # A lifecycle delta with NO content (finish_reason / usage only) must
        # NOT be forwarded while content is still buffered — that would emit
        # finish_reason before the buffered content, and clients that close the
        # stream on finish_reason would drop the answer. Flush first.
        if (
            not has_content
            and not state.decided
            and state.buffer
            and ("finish_reason" in delta or "usage" in delta)
        ):
            yield from _flush_buffered_content()

        if state.decided:
            if state.blocked:
                # Already blocked: suppress content, pass usage / finish /
                # reasoning / structured-tool fields through so the SSE
                # lifecycle and any tool-call protocol stay well-formed.
                if has_content:
                    state.saw_content = True
                    # Drop only the content; keep structured fields + usage.
                    rest = {k: v for k, v in delta.items() if k != "content"}
                    if rest:
                        yield rest
                    continue
                yield delta
            else:
                # Already decided clean: passthrough, but KEEP scanning for a
                # tool-call tag opener appearing mid-output (the phase 1 fix).
                if has_content:
                    state.saw_content = True
                    if _content_may_open_tag(content) or _content_may_open_tag(state.tail):
                        # A tag opener might be present (possibly straddling the
                        # tail + new delta). Buffer + full-scan before flushing.
                        state.buffer = [state.tail, content]
                        state.buffered_len = len(state.tail) + len(content)
                        # Temporarily un-decide so the buffering branch handles it.
                        state.decided = False
                        # Fall through to the buffering logic below by re-routing.
                        if _scan_buffer_for_block():
                            yield from _emit_notice_once("pattern_match_midstream")
                            rest = {k: v for k, v in delta.items() if k != "content"}
                            if rest:
                                yield rest
                            continue
                        # Not blocked yet: keep buffering up to the window.
                        if state.buffered_len >= _STREAM_INSPECT_WINDOW:
                            # Safe to flush; re-decide clean and passthrough.
                            joined = "".join(state.buffer)
                            state.decided = True
                            state.blocked = False
                            state.tail = joined[-_STREAM_TAIL_KEEP:]
                            state.buffer = []
                            state.buffered_len = 0
                            out = dict(delta)
                            out["content"] = joined
                            yield out
                        else:
                            # Still buffering: hold content, pass reasoning/usage/structured.
                            rest = {k: v for k, v in delta.items() if k != "content"}
                            if rest:
                                yield rest
                        continue
                    # No anchor: passthrough raw, keep a rolling tail.
                    state.tail = (state.tail + content)[-_STREAM_TAIL_KEEP:]
                    yield delta
                else:
                    yield delta
            continue

        # Not yet decided and this delta carries content -> buffer + inspect.
        if has_content:
            state.buffer.append(content)
            state.buffered_len += len(content)
            if _scan_buffer_for_block():
                yield from _emit_notice_once("pattern_match")
                # The rest of THIS delta (reasoning/usage/structured) still flows.
                rest = {k: v for k, v in delta.items() if k != "content"}
                if rest:
                    yield rest
                continue
            # Not blocked yet: flush once we've buffered enough to be confident.
            if state.buffered_len >= _STREAM_INSPECT_WINDOW:
                state.decided = True
                state.blocked = False
                joined = "".join(state.buffer)
                state.tail = joined[-_STREAM_TAIL_KEEP:]
                state.buffer = []
                state.buffered_len = 0
                out = dict(delta)
                out["content"] = joined
                yield out
                continue
            # Still buffering: hold content back. BUT if this delta also carries
            # a lifecycle signal (finish_reason / usage), we must flush the
            # buffered content BEFORE emitting that signal — otherwise the
            # finish_reason reaches the client while the answer is still
            # stranded in our buffer (the "stuck at 正在交给主模型分析"
            # symptom for short answers). Reasoning-only deltas still pass
            # through immediately (the thinking stream stays live).
            rest = {k: v for k, v in delta.items() if k != "content"}
            if rest:
                if not state.decided and state.buffer and (
                    "finish_reason" in rest or "usage" in rest
                ):
                    yield from _flush_buffered_content()
                yield rest
            continue

        # No content on this delta: forward reasoning/usage/finish/structured as-is.
        yield delta

    # Stream ended while still buffering (short clean answer). Flush it.
    if not state.decided and state.buffer:
        joined = "".join(state.buffer)
        v = detect_pseudo_tool_call(joined)
        if v.blocked:
            yield {"content": v.replacement}
            if logger is not None:
                try:
                    logger.debug("pseudo_tool_call_blocked reason=final_flush")
                except Exception:  # noqa: BLE001
                    pass
        else:
            yield {"content": joined}
