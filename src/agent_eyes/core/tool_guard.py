"""Tool-call guard (Agent Eyes phase 1).

Agent Eyes is a *vision gateway*, not a tool-execution backend. In phase 1 we
do NOT bridge, translate, or execute any tool calls. Two responsibilities live
here, both at the generic core/pipeline layer (never inside a provider):

1. **Input hardening** (:func:`strip_tool_fields`): when a client (Codex, an
   agent SDK, etc.) sends ``tools`` / ``tool_choice`` / ``functions`` / function
   ``messages`` etc., we strip them out so they never reach a plain text main
   model that would then hallucinate tool-call protocols. Stripping is logged at
   debug level as ``ignored_tool_fields``.

2. **Output hardening** (:func:`detect_pseudo_tool_call` +
   :func:`guard_content` / :func:`guard_stream`): when the main model *does*
   emit a pseudo tool-call (``<tool_call>``, ``<function_calls>``, a JSON
   ``tool_calls`` array, ``invoke``/``run`` commands, etc.) we intercept it and
   replace the offending text with a natural-language explanation, instead of
   leaking raw protocol text to the client.

Both halves are provider/client-agnostic: they pattern-match on structure, not
on any specific tool name, so they work for ZCode / Codex / OpenAI-compatible
clients and for any plain-text main model (DeepSeek, GLM, custom, ...).

Phase 1 hardening (this revision): the streaming guard no longer inspects only
the *leading* content window. A pseudo tool-call fragment can appear mid-output
(after a paragraph of clean prose that fills the early buffer and gets flushed).
We therefore scan *continuously*: every incoming content delta is appended to a
small sliding buffer and re-checked, so a ``<tool_call>`` appearing at any
position is caught before it leaks. Once a stream is committed clean, we still
scan subsequent deltas incrementally (cheap substring check) rather than passing
them through raw.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterator

# ---------------------------------------------------------------------------
# 1. Input hardening: strip tool-bearing fields from a request body.
# ---------------------------------------------------------------------------
# Fields that carry tool/function capability. Their presence can induce a plain
# text main model into emitting pseudo tool-call text, so we never forward them
# to providers in phase 1.
_TOOL_REQUEST_FIELDS: tuple[str, ...] = (
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "functions",
    "function_call",
    "web_search_options",
)


def strip_tool_fields(body: dict[str, Any], logger=None) -> dict[str, Any]:
    """Return a shallow copy of ``body`` with tool/function fields removed.

    Never mutates the input. Records the removed field names via
    ``logger.debug(...)`` when a debug logger is supplied, so the operator can
    see *which* tool fields a client tried to send. No tool names, no payloads,
    no keys are logged — only the field-name list.
    """
    if not isinstance(body, dict):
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
    messages. Leaving those in nudges the main model toward emitting more tool
    calls, so in phase 1 we flag the request for output hardening even when the
    model's own text looks borderline.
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

# The natural-language explanation returned when a pseudo tool call is blocked.
# Phase 1 explicitly does NOT execute tools.
_BLOCKED_NOTICE = (
    "[Agent Eyes] 当前模式不支持工具调用。请切换到支持工具执行的原生 Agent 模型执行文件、命令或网页搜索操作；"
    "或者让我基于已有文本/图片信息给出分析建议。"
)

# The system-level constraint injected (as a system message) before the main
# model is called, so a plain-text model does not hallucinate tool-call
# protocols in the first place. Generic — never names a specific tool.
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
    ``invoke name=`` fragment does.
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


# A second, message-level check: an assistant message carrying a structured
# tool_calls / function_call field is a hard pseudo-tool signal regardless of
# the prose. (Phase 1: we never claim to execute these.)
def _has_structured_tool_call_field(delta: dict[str, Any]) -> bool:
    tc = delta.get("tool_calls")
    fc = delta.get("function_call")
    return bool(tc) or bool(fc)


def _delta_strip_tool_fields(delta: dict[str, Any]) -> dict[str, Any]:
    """Drop tool_calls / function_call keys from a single delta (passthrough)."""
    if not isinstance(delta, dict):
        return delta
    if "tool_calls" in delta or "function_call" in delta:
        return {k: v for k, v in delta.items() if k not in ("tool_calls", "function_call")}
    return delta


# ---------------------------------------------------------------------------
# 3. Non-streaming guard: inspect the full content before it leaves.
# ---------------------------------------------------------------------------
def guard_content(content: str) -> tuple[str, bool]:
    """Inspect final non-streaming content. Returns (safe_text, was_blocked)."""
    if not content:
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
#      * A structured ``tool_calls`` / ``function_call`` field on any delta is
#        an immediate block.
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
) -> Iterator[dict[str, Any]]:
    """Filter a main-model delta stream, blocking pseudo tool-call output.

    Continuous-scan strategy (phase 1 hardening):

      * ``reasoning`` deltas are forwarded immediately (the thinking stream must
        stay live; tool-call protocols only appear in the *content*, not the
        thinking, and even if they did, leaking thinking text is harmless).
      * The leading content is buffered up to ``_STREAM_INSPECT_WINDOW`` chars.
        As soon as a pseudo tool-call pattern is found we BLOCK; if the buffer
        fills without one we flush it and switch to passthrough mode.
      * In passthrough mode we still run a cheap substring pre-check on EVERY
        incoming content delta. If a tool-call tag opener *might* be present,
        we hold that delta (plus a rolling tail) and re-run the full pattern
        match — so a ``<tool_call>`` appearing mid-output is caught before it
        leaks. If the pre-check stays negative, the delta passes through raw.
      * A structured ``tool_calls`` / ``function_call`` field on any delta is an
        immediate block.
    """
    state = StreamGuardState()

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

    for delta in deltas:
        # Structured tool-call field -> hard block immediately. Drop the field
        # but keep draining so usage / finish_reason still arrive.
        if _has_structured_tool_call_field(delta):
            state.decided = True
            state.blocked = True
            yield from _emit_notice_once("structured_tool_calls_field")
            rest = _delta_strip_tool_fields(delta)
            if rest:
                yield rest
            continue

        # Reasoning passes through untouched (keeps the thinking stream live).
        reasoning = delta.get("reasoning")
        content = delta.get("content")
        has_content = content is not None and content != ""

        if state.decided:
            if state.blocked:
                # Already blocked: suppress content, pass usage / finish / reasoning.
                if has_content:
                    state.saw_content = True
                    continue
                out = _delta_strip_tool_fields({k: v for k, v in delta.items() if k != "content"})
                if out:
                    yield out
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
                            rest = {k: val for k, val in delta.items() if k != "content"}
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
                            yield {"content": joined}
                            rest = {k: val for k, val in delta.items() if k != "content"}
                            if rest:
                                yield rest
                        else:
                            # Still buffering: hold content, pass reasoning/usage.
                            rest = {k: val for k, val in delta.items() if k != "content"}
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
                # The rest of THIS delta (reasoning/usage) still flows.
                rest = {k: val for k, val in delta.items() if k != "content"}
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
                yield {"content": joined}
                rest = {k: val for k, val in delta.items() if k != "content"}
                if rest:
                    yield rest
                continue
            # Still buffering: emit reasoning/usage/finish on this delta (if any)
            # but hold the content back.
            rest = {k: val for k, val in delta.items() if k != "content"}
            if rest:
                yield rest
            continue

        # No content on this delta: forward reasoning/usage/finish as-is.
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
