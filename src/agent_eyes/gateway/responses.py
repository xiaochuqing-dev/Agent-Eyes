"""Codex Responses API compatibility layer (spec V1.1).

Codex (desktop / CLI) talks to POST /v1/responses instead of
/v1/chat/completions. This module:

  1. Converts a Responses-API request (``input`` + ``instructions`` +
     ``max_output_tokens`` ...) into the internal ``messages`` dict the
     existing Router already understands — so dual routing, vision pipeline,
     B-layer, logging all keep working unchanged.
  2. Shapes the Router's :class:`RoutedResponse` back into a Responses-API
     style JSON object that Codex can read (text / status / model / usage).
  3. Provides a streaming adapter that re-emits Router deltas as
     Responses-API SSE events (response.created / output_text.delta /
     response.completed).

No core logic is duplicated: everything delegates to ``router.handle`` /
``router.handle_stream``.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Iterator


def _ts() -> int:
    return int(time.time())


def _resp_id() -> str:
    return "resp_" + uuid.uuid4().hex[:24]


# ---------------------------------------------------------------------------
# Request conversion: Responses API -> internal messages list
# ---------------------------------------------------------------------------
def responses_request_to_chat(body: dict[str, Any]) -> dict[str, Any]:
    """Convert a /v1/responses body into the dict the Router expects.

    The Router reads ``model`` (for routing) and ``messages`` (for content).
    Responses API uses ``input`` (string or array of message items) plus an
    optional ``instructions`` (system/developer prompt) and
    ``max_output_tokens``. We normalize all of these into the chat shape and
    keep the original ``stream`` flag.
    """
    model = str(body.get("model") or "agent-eyes-main-vision")
    instructions = body.get("instructions")
    raw_input = body.get("input")

    messages: list[dict[str, Any]] = []

    # instructions -> a leading system/developer message.
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})
    elif isinstance(instructions, list):
        for item in instructions:
            text = _extract_text_from_item(item)
            if text:
                messages.append({"role": "system", "content": text})

    # input can be a plain string, or an array of message items.
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            msg = _input_item_to_message(item)
            if msg is not None:
                messages.append(msg)

    # If still empty, fall back to empty user message (Router will 400).
    if not messages:
        messages.append({"role": "user", "content": ""})

    chat_body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": bool(body.get("stream", False)),
    }
    # max_output_tokens (Responses API) -> max_completion_tokens (our kwarg).
    if body.get("max_output_tokens") is not None:
        chat_body["max_completion_tokens"] = body["max_output_tokens"]
    # Forward a few harmless params if Codex sent them.
    for k in ("temperature", "top_p"):
        if body.get(k) is not None:
            chat_body[k] = body[k]

    return chat_body


def _extract_text_from_item(item: Any) -> str:
    """Pull text out of a Responses-API content item (string or {type,text})."""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        if item.get("type") in ("input_text", "text", "output_text"):
            return str(item.get("text", ""))
        # Some clients send {"role":...,"content":[{"type":"text","text":...}]}
        content = item.get("content")
        if isinstance(content, list):
            parts = [_extract_text_from_item(c) for c in content]
            return "\n".join(p for p in parts if p)
        if isinstance(content, str):
            return content
    return ""


def _input_item_to_message(item: Any) -> dict[str, Any] | None:
    """Convert one Responses-API input item to a chat message dict.

    Handles the common shapes Codex sends:
      - {"role": "user", "content": "text"}
      - {"role": "user", "content": [{"type":"input_text","text":"..."}]}
      - {"role": "user", "content": [{"type":"input_image","image_url":"..."}]}
      - {"type": "message", "role": "user", "content": [...]}
    """
    if isinstance(item, str):
        return {"role": "user", "content": item}
    if not isinstance(item, dict):
        return None

    role = str(item.get("role") or "user")
    content = item.get("content")

    # content can be a plain string.
    if isinstance(content, str):
        return {"role": role, "content": content}

    # content can be a list of typed parts (text / image).
    if isinstance(content, list):
        parts: list[dict[str, Any]] = []
        for part in content:
            if not isinstance(part, dict):
                if isinstance(part, str):
                    parts.append({"type": "text", "text": part})
                continue
            ptype = part.get("type")
            if ptype in ("input_text", "text", "output_text"):
                parts.append({"type": "text", "text": str(part.get("text", ""))})
            elif ptype in ("input_image", "image", "image_url"):
                # image_url may be a string or {url: ...}
                iu = part.get("image_url") or part.get("url")
                url = iu.get("url") if isinstance(iu, dict) else iu
                if url:
                    parts.append({"type": "image_url", "image_url": {"url": url}})
        return {"role": role, "content": parts}

    return {"role": role, "content": _extract_text_from_item(item)}


# ---------------------------------------------------------------------------
# Response shaping: RoutedResponse -> Responses-API JSON
# ---------------------------------------------------------------------------
def shape_responses_non_stream(resp, model_name: str) -> dict[str, Any]:
    """Turn a RoutedResponse into a Responses-API style object."""
    resp_id = _resp_id()
    text = resp.content or ""
    # Responses API output is an array of output items; the main one is a
    # message with a content array of text parts.
    output: list[dict[str, Any]] = []
    if text:
        output.append(
            {
                "type": "message",
                "id": "msg_" + uuid.uuid4().hex[:24],
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            }
        )
    # Include reasoning if present (Codex can surface it).
    if getattr(resp, "reasoning", None):
        output.append(
            {
                "type": "reasoning",
                "id": "rs_" + uuid.uuid4().hex[:24],
                "summary": [{"type": "summary_text", "text": resp.reasoning}],
            }
        )

    usage = resp.usage or {}
    return {
        "id": resp_id,
        "object": "response",
        "created_at": _ts(),
        "model": model_name,
        "status": "completed",
        "output": output,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
        },
    }


# ---------------------------------------------------------------------------
# Streaming: Router deltas -> Responses-API SSE events
# ---------------------------------------------------------------------------
def _sse(event_type: str, data: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def responses_sse_stream(
    router,
    request: dict[str, Any],
    model_name: str,
) -> Iterator[str]:
    """Yield Responses-API style SSE events for a streaming request."""
    resp_id = _resp_id()
    msg_id = "msg_" + uuid.uuid4().hex[:24]

    # response.created
    yield _sse(
        "response.created",
        {
            "id": resp_id,
            "object": "response",
            "created_at": _ts(),
            "model": model_name,
            "status": "in_progress",
            "output": [],
        },
    )
    # output_item.added (the assistant message shell)
    yield _sse(
        "response.output_item.added",
        {
            "output_index": 0,
            "item": {
                "type": "message",
                "id": msg_id,
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        },
    )
    # content_part.added
    yield _sse(
        "response.content_part.added",
        {"item_id": msg_id, "output_index": 0, "content_index": 0,
         "part": {"type": "output_text", "text": ""}},
    )

    last_usage: dict[str, int] | None = None
    for delta in router.handle_stream(request):
        if "progress" in delta:
            yield _sse(
                "response.output_text.delta",
                {"item_id": msg_id, "output_index": 0, "content_index": 0,
                 "delta": delta["progress"] + "\n"},
            )
            continue
        if "error" in delta:
            # Emit an error event then complete.
            yield _sse(
                "response.failed",
                {"id": resp_id, "object": "response", "model": model_name,
                 "status": "failed", "error": {"message": delta["error"]}},
            )
            yield "data: [DONE]\n\n"
            return
        content = delta.get("content")
        reasoning = delta.get("reasoning")
        finish = delta.get("finish_reason")
        usage = delta.get("usage")
        if usage:
            last_usage = usage
        if content:
            yield _sse(
                "response.output_text.delta",
                {"item_id": msg_id, "output_index": 0, "content_index": 0,
                 "delta": content},
            )
        # reasoning is forwarded as text deltas too (Codex shows it inline).
        if reasoning:
            yield _sse(
                "response.output_text.delta",
                {"item_id": msg_id, "output_index": 0, "content_index": 0,
                 "delta": reasoning},
            )
        if finish:
            break

    # content_part.done / output_item.done / response.completed
    yield _sse(
        "response.content_part.done",
        {"item_id": msg_id, "output_index": 0, "content_index": 0,
         "part": {"type": "output_text", "text": ""}},
    )
    yield _sse(
        "response.output_item.done",
        {"output_index": 0, "item": {"type": "message", "id": msg_id,
         "status": "completed", "role": "assistant",
         "content": [{"type": "output_text", "text": ""}]}},
    )
    u = last_usage or {}
    yield _sse(
        "response.completed",
        {
            "id": resp_id,
            "object": "response",
            "created_at": _ts(),
            "model": model_name,
            "status": "completed",
            "output": [],
            "usage": {
                "input_tokens": int(u.get("prompt_tokens", 0)),
                "output_tokens": int(u.get("completion_tokens", 0)),
                "total_tokens": int(u.get("total_tokens", 0)),
            },
        },
    )
    yield "data: [DONE]\n\n"
