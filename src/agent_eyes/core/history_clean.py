"""History context cleaner (context-safety fix, problem 2).

ZCode and most OpenAI-compatible clients re-send the FULL conversation history
on every request. That history may carry contamination from earlier turns:

  * Agent Eyes internal progress hints ("[Agent Eyes] 已检测到图片……")
  * Injected visual-context system blocks from a previous image turn
  * Pseudo tool-call protocol text the main model emitted earlier
    (``<tool_call>`` / ``invoke`` / ``tool_calls`` JSON …)
  * Stale assistant answers from a *different* task/image

If we forward that history verbatim, the main model gets pulled toward the old
task and re-emits pseudo tool calls. This module cleans the history BEFORE it
reaches the main model, without throwing away the legitimate conversational
context — and, crucially, without throwing away the agent client's REAL tool
history.

Cleaning is conservative, structural, and tool-mode-aware:

  * The CURRENT user turn (the last user message) is NEVER edited — that is the
    question we must answer.
  * A fresh visual-context block for the CURRENT turn is injected by the
    pipeline AFTER cleaning, so cleaning must not strip it. We only strip
    OLD visual-context blocks (those belonging to earlier turns).
  * Old ``[Agent Eyes]`` progress hints are dropped from assistant/system
    content (every mode — they are never conversation content).
  * Old pseudo tool-call protocol text in assistant content is scrubbed
    (replaced with a short neutral note) in ``block_fake_text_only`` and
    ``disabled`` modes. In ``passthrough`` mode it is left untouched.
  * Tool/function role messages and assistant ``tool_calls`` / ``function_call``
    FIELDS are preserved in ``passthrough`` / ``block_fake_text_only`` (they are
    the agent client's real tool history) and stripped only in ``disabled``
    mode.

This module is provider/client-agnostic: it operates purely on the OpenAI
messages list shape.
"""

from __future__ import annotations

import re
import json
from typing import Any

from .tool_guard import (
    DEFAULT_TOOL_MODE,
    TOOL_MODE_BLOCK_FAKE_TEXT,
    TOOL_MODE_DISABLED,
    TOOL_MODE_PASSTHROUGH,
    detect_pseudo_tool_call,
    normalize_tool_mode,
)

# ---------------------------------------------------------------------------
# Markers for Agent Eyes' own internal progress hints. These are short stage
# notices the gateway streams to the client so the user sees activity; they
# must NOT be fed back to the main model as if they were conversation content.
# We match both the normal progress tag and the legacy error tag on a line,
# anywhere in a message's text.
_AGENT_EYES_HINT_RE = re.compile(
    r"^[ \t]*\[Agent Eyes(?: 错误)?\][^\n]*(?:\n|$)",
    re.MULTILINE,
)
# Also catch progress hints that landed mid-message (after a newline).
_AGENT_EYES_HINT_INLINE_RE = re.compile(
    r"\n[ \t]*\[Agent Eyes(?: 错误)?\][^\n]*",
)

# The visual-context block header the pipeline injects. Any system message
# whose content starts with this header is an OLD injected context (the fresh
# one is injected AFTER cleaning, so it is not present yet at clean time).
VISUAL_CONTEXT_HEADER = (
    "以下是 Agent Eyes 视觉模型为本轮图片生成的视觉上下文"
)
# Backwards-compatible private name used by existing offline regressions.
_VISUAL_CONTEXT_HEADER = VISUAL_CONTEXT_HEADER

# Short neutral replacement for scrubbed pseudo tool-call text in old assistant
# turns. Keeps the conversational turn intact without re-inducing tool calls.
_SCRUBBED_NOTE = "（上一轮包含不支持的工具调用文本，已清理。）"

# Minimum length of assistant text before we bother scrubbing it.
_MIN_SCRUB_LEN = 8


def clean_history_for_main_model(
    messages: list[dict[str, Any]],
    tool_mode: str = DEFAULT_TOOL_MODE,
) -> list[dict[str, Any]]:
    """Return a cleaned copy of ``messages`` safe to forward to the main model.

    Rules (see module docstring):
      * The last user message is preserved verbatim (the current question).
      * Old ``[Agent Eyes]`` progress hints are stripped from every message
        (every mode — they are never conversation content).
      * OLD visual-context system blocks (injected in earlier turns) are
        dropped. The fresh one for the current turn is injected by the pipeline
        AFTER this cleaning, so it is not present yet.
      * Old pseudo tool-call protocol text in assistant turns is replaced with
        a short neutral note (the turn is kept so the conversation shape is
        preserved) in ``block_fake_text_only`` and ``disabled`` modes. In
        ``passthrough`` mode it is left untouched.
      * Tool/function role messages and assistant ``tool_calls`` /
        ``function_call`` fields are PRESERVED in ``passthrough`` and
        ``block_fake_text_only`` (the agent client's real tool history) and
        stripped only in ``disabled`` mode.
      * Empty messages produced by cleaning are dropped (they would only add
        noise), EXCEPT an assistant turn that became empty is replaced with the
        scrubbed note so the role sequence stays valid.

    Never mutates the input.
    """
    if not messages:
        return messages

    mode = normalize_tool_mode(tool_mode)
    strip_tool_history = mode == TOOL_MODE_DISABLED
    scrub_fake_text = mode in (TOOL_MODE_BLOCK_FAKE_TEXT, TOOL_MODE_DISABLED)

    # Index of the last user message — everything from here on is the current
    # turn and is preserved verbatim (the pipeline may inject fresh context
    # just before it; that happens after cleaning).
    last_user_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, dict) and m.get("role") == "user":
            last_user_idx = i
            break

    # The pipeline injects the CURRENT turn's visual context as a system message
    # immediately BEFORE the last user message. We must NOT strip it (it belongs
    # to this turn). Any OTHER visual-context system message is from an earlier
    # turn (ZCode re-sends full history) and must be dropped. Identify the
    # current-turn context block as the system message directly preceding the
    # last user message whose content starts with the context header.
    current_ctx_idx = -1
    if last_user_idx > 0:
        prev = messages[last_user_idx - 1]
        if (
            isinstance(prev, dict)
            and prev.get("role") == "system"
            and isinstance(prev.get("content"), str)
            and prev["content"].strip().startswith(_VISUAL_CONTEXT_HEADER)
        ):
            current_ctx_idx = last_user_idx - 1

    out: list[dict[str, Any]] = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            out.append(msg)
            continue

        role = str(msg.get("role") or "")

        # Current user turn: preserve verbatim (the question we must answer).
        if i == last_user_idx:
            out.append(msg)
            continue

        # The current turn's freshly-injected visual context: preserve verbatim.
        if i == current_ctx_idx:
            out.append(msg)
            continue

        # Tool / function role messages are the agent client's real tool history.
        # Preserve them unless we are in disabled mode (where tools are off).
        if role in ("tool", "function"):
            if strip_tool_history:
                continue
            out.append(msg)
            continue

        content = msg.get("content")
        contained_internal_hint = _contains_agent_eyes_hint(content)

        # Assistant turns carrying structured tool_calls / function_call fields:
        # in disabled mode drop the fields, keep the prose (cleaned below). In
        # the other modes preserve the fields — they are real tool calls.
        if strip_tool_history:
            cleaned_msg = {k: v for k, v in msg.items() if k not in ("tool_calls", "function_call")}
        else:
            cleaned_msg = dict(msg)

        if isinstance(content, str):
            new_content = _clean_text_content(content, scrub_fake_text)
        elif isinstance(content, list):
            new_content = _clean_list_content(content, scrub_fake_text)
        else:
            new_content = content

        # Drop OLD visual-context system blocks entirely.
        if (
            role == "system"
            and isinstance(new_content, str)
            and new_content.strip().startswith(_VISUAL_CONTEXT_HEADER)
        ):
            continue

        # Drop now-empty non-user messages (cleaning removed everything useful),
        # but keep an assistant turn as a short note so the role sequence stays
        # valid (a hole would confuse some models).
        if (
            role == "assistant"
            and (new_content == "" or new_content == [] or new_content is None)
        ):
            if contained_internal_hint:
                continue
            cleaned_msg["content"] = _SCRUBBED_NOTE
            out.append(cleaned_msg)
            continue
        if role == "system" and (new_content == "" or new_content == [] or new_content is None):
            continue

        cleaned_msg["content"] = new_content
        out.append(cleaned_msg)

    return out


def current_visual_evidence(messages: list[dict[str, Any]]) -> str | None:
    """Return the prepared request's structural visual-context block, if any."""
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "system":
            continue
        content = message.get("content")
        if (
            isinstance(content, str)
            and content.strip().startswith(VISUAL_CONTEXT_HEADER)
        ):
            return content
    return None


def current_visual_evidence_packet(
    messages: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Parse the protected current-turn evidence JSON from prepared messages."""
    evidence = current_visual_evidence(messages)
    if evidence is None:
        return None
    match = re.search(r"```json\s*(\{.*\})\s*```", evidence, re.DOTALL)
    if match is None:
        return None
    try:
        packet = json.loads(match.group(1))
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(packet, dict) or packet.get("type") != "current_turn_visual_evidence":
        return None
    return packet


def current_visual_evidence_hashes(messages: list[dict[str, Any]]) -> list[str]:
    """Return ordered image hashes bound to the protected current-turn packet."""
    packet = current_visual_evidence_packet(messages)
    if packet is None:
        return []
    hashes = packet.get("current_turn_image_hashes")
    if not isinstance(hashes, list):
        return []
    return [value for value in hashes if isinstance(value, str) and value]


def current_visual_evidence_ids(messages: list[dict[str, Any]]) -> list[str]:
    """Return evidence hashes carried by the protected current-turn packet."""
    packet = current_visual_evidence_packet(messages)
    if packet is None:
        return []
    hashes = packet.get("evidence_hashes")
    if not isinstance(hashes, list):
        return []
    return [value for value in hashes if isinstance(value, str) and value]


def _clean_text_content(text: str, scrub_fake_text: bool) -> str:
    """Strip Agent Eyes hints + (optionally) scrub pseudo tool-call fragments."""
    if not text:
        return text
    # Drop whole-line [Agent Eyes] progress hints (always — never conversation).
    out = _AGENT_EYES_HINT_RE.sub("", text)
    out = _AGENT_EYES_HINT_INLINE_RE.sub("", out)
    # If what remains contains a pseudo tool-call protocol fragment, replace the
    # WHOLE message with the neutral note. Partial surgery is unsafe: a
    # half-removed <tool_call> body could re-induce the model. We only do this
    # when the fragment is unambiguous (the guard's structural patterns), so a
    # clean prose answer that merely mentions "bash" is untouched.
    if scrub_fake_text and len(out) >= _MIN_SCRUB_LEN:
        v = detect_pseudo_tool_call(out)
        if v.blocked:
            return _SCRUBBED_NOTE
    return out


def _contains_agent_eyes_hint(content: Any) -> bool:
    """Return whether content contains gateway-only progress/error text."""
    if isinstance(content, str):
        return _AGENT_EYES_HINT_RE.search(content) is not None
    if isinstance(content, list):
        for block in content:
            if isinstance(block, str) and _AGENT_EYES_HINT_RE.search(block):
                return True
            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str) and _AGENT_EYES_HINT_RE.search(text):
                    return True
    return False


def _clean_list_content(content: list[Any], scrub_fake_text: bool) -> list[Any]:
    """Clean a multipart content list: drop image blocks, clean text parts.

    Old image_url blocks in history are dropped (the current turn's images are
    handled by the pipeline; history images would just bloat the prompt and
    risk cross-image pollution). Text parts are cleaned individually.
    """
    out: list[Any] = []
    for block in content:
        if isinstance(block, dict):
            btype = block.get("type")
            if btype in ("image_url", "image"):
                # Drop history image blocks. The current turn's images live in
                # the last user message, which is preserved verbatim above.
                continue
            if btype in ("text", "input_text", "output_text"):
                t = block.get("text")
                if isinstance(t, str):
                    cleaned = _clean_text_content(t, scrub_fake_text)
                    if cleaned:
                        nb = dict(block)
                        nb["text"] = cleaned
                        out.append(nb)
                else:
                    out.append(block)
            else:
                out.append(block)
        elif isinstance(block, str):
            cleaned = _clean_text_content(block, scrub_fake_text)
            if cleaned:
                out.append(cleaned)
        else:
            out.append(block)
    return out
