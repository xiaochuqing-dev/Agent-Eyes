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
)

# The natural-language explanation returned when a pseudo tool call is blocked.
# Phase 1 explicitly does NOT execute tools.
_BLOCKED_NOTICE = (
    "（Agent Eyes 当前为视觉增强网关模式，不提供真实工具调用能力。）"
    "检测到模型输出了工具调用协议文本，已为你熔断拦截。\n"
    "请切换到原生 Agent 模型执行命令/搜索/文件操作，"
    "或让我基于已有文本和视觉上下文给出分析建议。"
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


# A second, message-level check: an assistant message carrying a structured
# tool_calls / function_call field is a hard pseudo-tool signal regardless of
# the prose. (Phase 1: we never claim to execute these.)
def _has_structured_tool_call_field(delta: dict[str, Any]) -> bool:
    tc = delta.get("tool_calls")
    fc = delta.get("function_call")
    return bool(tc) or bool(fc)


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
# 4. Streaming guard: buffer the leading content until we can make a decision,
#    then either flush the buffer (clean) or emit the notice (blocked).
# ---------------------------------------------------------------------------
# How many leading content chars we buffer before committing to a decision.
# Pseudo tool-call fragments open within the first few tokens (<tool_call,
# {"name":..., "arguments":...}), so 512 chars is generous yet keeps latency low
# for the common clean case. Reasoning chunks are NEVER buffered — they pass
# straight through so the thinking stream stays live.
_STREAM_INSPECT_WINDOW = 512


@dataclass
class StreamGuardState:
    """Mutable state carried across deltas by :func:`guard_stream`."""

    decided: bool = False
    blocked: bool = False
    buffer: list[str] = field(default_factory=list)
    buffered_len: int = 0
    # Whether we have already emitted the blocked notice (so we only send once).
    notice_sent: bool = False
    # Whether *any* content delta has been seen (used to suppress a trailing
    # empty finish when we replaced everything).
    saw_content: bool = False


def guard_stream(
    deltas: Iterator[dict[str, Any]],
    logger=None,
) -> Iterator[dict[str, Any]]:
    """Filter a main-model delta stream, blocking pseudo tool-call output.

    Strategy:
      * ``reasoning`` deltas are forwarded immediately (the thinking stream must
        stay live; tool-call protocols only appear in the *content*, not the
        thinking, and even if they did, leaking thinking text is harmless).
      * The leading content is buffered up to ``_STREAM_INSPECT_WINDOW`` chars.
        As soon as a pseudo tool-call pattern is found (or the buffer fills
        without one), we decide:
          - clean  -> flush the buffer as content, then forward the rest raw.
          - blocked-> drop the buffer, emit the notice once, then suppress all
            further *content* deltas (usage / finish_reason still pass through
            so the SSE lifecycle stays well-formed).
      * A structured ``tool_calls`` / ``function_call`` field on any delta is an
        immediate block.
    """
    state = StreamGuardState()

    for delta in deltas:
        # Structured tool-call field -> hard block immediately.
        if _has_structured_tool_call_field(delta):
            state.decided = True
            state.blocked = True
            if not state.notice_sent:
                yield {"content": _BLOCKED_NOTICE}
                state.notice_sent = True
            if logger is not None:
                try:
                    logger.debug("pseudo_tool_call_blocked reason=structured_tool_calls_field")
                except Exception:  # noqa: BLE001
                    pass
            # Drop this delta's tool_calls and continue to drain (so usage /
            # finish_reason still arrive), but never emit content again.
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
                out = {k: v for k, v in delta.items() if k != "content"}
                if out:
                    yield out
            else:
                # Already decided clean: forward everything raw.
                if has_content:
                    state.saw_content = True
                yield delta
            continue

        # Not yet decided and this delta carries content -> buffer + inspect.
        if has_content:
            state.buffer.append(content)
            state.buffered_len += len(content)
            joined = "".join(state.buffer)
            v = detect_pseudo_tool_call(joined)
            if v.blocked:
                state.decided = True
                state.blocked = True
                if not state.notice_sent:
                    yield {"content": v.replacement}
                    state.notice_sent = True
                if logger is not None:
                    try:
                        logger.debug("pseudo_tool_call_blocked reason=pattern_match")
                    except Exception:  # noqa: BLE001
                        pass
                # The rest of THIS delta (reasoning/usage) still flows, just not
                # the content portion.
                rest = {k: val for k, val in delta.items() if k != "content"}
                if rest:
                    yield rest
                continue
            # Not blocked yet: flush once we've buffered enough to be confident.
            if state.buffered_len >= _STREAM_INSPECT_WINDOW:
                state.decided = True
                state.blocked = False
                yield {"content": joined}
                # Forward any other keys on this delta (reasoning/usage/finish).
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
