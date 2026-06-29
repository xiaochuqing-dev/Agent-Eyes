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
# Streaming: stable "fetch full response, then wrap into complete SSE lifecycle".
#
# Per spec: do NOT rely on live token streaming from the provider for Codex.
# Instead, get the full non-streaming RoutedResponse first, then emit a
# guaranteed-complete Responses-API SSE event sequence. This eliminates
# "stream closed before response.completed" caused by upstream stream hiccups.
# ---------------------------------------------------------------------------
def _sse(event_type: str, data: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


import logging as _logging

_resp_logger = _logging.getLogger("agent_eyes.responses")


def _log(level: int, msg: str) -> None:
    """Lightweight logging that never includes API keys."""
    _resp_logger.log(level, msg)


def responses_sse_stream(
    router,
    request: dict[str, Any],
    model_name: str,
) -> Iterator[str]:
    """Yield a complete Responses-API SSE lifecycle for a streaming request.

    Stable strategy (spec section 3): internally call the NON-streaming
    ``router.handle()`` to get the full answer, then wrap it into a full SSE
    event sequence. This guarantees response.completed + [DONE] are always sent
    and the connection never closes prematurely.
    """
    resp_id = _resp_id()
    msg_id = "msg_" + uuid.uuid4().hex[:24]

    _log(20, f"[responses] stream=true 收到请求, model={model_name}")

    # Determine route for logging without calling any model.
    try:
        route = router.resolve_route(request)
    except Exception:
        route = "vision_to_main"
    _log(20, f"[responses] 路由={route}")

    # ---- 1. response.created (status in_progress) ----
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

    # ---- 2. output_item.added ----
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

    # ---- 3. content_part.added ----
    yield _sse(
        "response.content_part.added",
        {"item_id": msg_id, "output_index": 0, "content_index": 0,
         "part": {"type": "output_text", "text": ""}},
    )

    # ---- 4. Get the full response internally (non-streaming, stable) ----
    # Force stream=False so the router uses the stable non-streaming path.
    inner_request = dict(request)
    inner_request["stream"] = False
    text = ""
    reasoning = ""
    usage: dict[str, int] = {}
    failed = False
    fail_msg = ""
    fail_layer = "responses_adapter"

    try:
        resp = router.handle(inner_request)
    except Exception as exc:  # noqa: BLE001
        # router itself blew up — record and fall through to failed event.
        fail_layer = "router"
        fail_msg = f"router error: {type(exc).__name__}"
        failed = True
        _log(40, f"[responses] router 失败 layer={fail_layer}: {fail_msg}")
    else:
        if getattr(resp, "error", None):
            # Provider/vision/main error surfaced through RoutedResponse.
            failed = True
            fail_msg = resp.error
            fail_layer = getattr(resp, "error_kind", "provider_error") or "provider_error"
            _log(40, f"[responses] 路由返回错误 layer={fail_layer}: {fail_msg[:120]}")
        else:
            text = resp.content or ""
            reasoning = getattr(resp, "reasoning", "") or ""
            usage = resp.usage or {}
            _log(20, f"[responses] 成功, text长度={len(text)}, usage={usage}")

    # ---- 5. error path: response.failed + [DONE] ----
    if failed:
        yield _sse(
            "response.failed",
            {
                "id": resp_id,
                "object": "response",
                "model": model_name,
                "status": "failed",
                "error": {"message": fail_msg, "type": fail_layer},
                "output": [],
            },
        )
        _log(20, "[responses] 已发送 response.failed")
        yield "data: [DONE]\n\n"
        _log(20, "[responses] 已发送 [DONE] (失败路径)")
        return

    # ---- 6. output_text.delta (emit full text as one or more deltas) ----
    # Send reasoning first (if any), then the answer text, as deltas.
    if reasoning:
        yield _sse(
            "response.output_text.delta",
            {"item_id": msg_id, "output_index": 0, "content_index": 0,
             "delta": reasoning},
        )
    if text:
        # Split very long text into chunks so no single SSE frame is enormous.
        for i in range(0, len(text), 1000):
            yield _sse(
                "response.output_text.delta",
                {"item_id": msg_id, "output_index": 0, "content_index": 0,
                 "delta": text[i : i + 1000]},
            )

    # ---- 7. output_text.done ----
    yield _sse(
        "response.output_text.done",
        {"item_id": msg_id, "output_index": 0, "content_index": 0,
         "text": text},
    )

    # ---- 8. content_part.done ----
    yield _sse(
        "response.content_part.done",
        {"item_id": msg_id, "output_index": 0, "content_index": 0,
         "part": {"type": "output_text", "text": text}},
    )

    # ---- 9. output_item.done ----
    yield _sse(
        "response.output_item.done",
        {"output_index": 0,
         "item": {
             "type": "message",
             "id": msg_id,
             "status": "completed",
             "role": "assistant",
             "content": [{"type": "output_text", "text": text}],
         }},
    )

    # ---- 10. response.completed ----
    yield _sse(
        "response.completed",
        {
            "id": resp_id,
            "object": "response",
            "created_at": _ts(),
            "model": model_name,
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": msg_id,
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
            "usage": {
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            },
        },
    )
    _log(20, "[responses] 已发送 response.completed")

    # ---- 11. [DONE] ----
    yield "data: [DONE]\n\n"
    _log(20, "[responses] 已发送 [DONE] (成功路径)")
