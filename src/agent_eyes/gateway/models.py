"""OpenAI-compatible response shaping (spec section 5).

Turns a RoutedResponse (or streaming deltas) into the exact JSON the client
expects: choices[].message with content (+ reasoning_content), usage, etc.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from ..core.router import RoutedResponse


def _chat_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex[:24]


def _ts() -> int:
    return int(time.time())


def shape_non_stream(resp: RoutedResponse, model_name: str) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
    if resp.reasoning:
        message["reasoning_content"] = resp.reasoning
    # Forward real structured tool calls (the agent client's protocol). These
    # are kept separate from content and never routed through the text guard.
    if getattr(resp, "tool_calls", None):
        message["tool_calls"] = resp.tool_calls
    if getattr(resp, "function_call", None):
        message["function_call"] = resp.function_call
    return {
        "id": _chat_id(),
        "object": "chat.completion",
        "created": _ts(),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": resp.finish_reason or "stop",
            }
        ],
        "usage": {
            "prompt_tokens": int(resp.usage.get("prompt_tokens", 0)),
            "completion_tokens": int(resp.usage.get("completion_tokens", 0)),
            "total_tokens": int(
                resp.usage.get(
                    "total_tokens",
                    int(resp.usage.get("prompt_tokens", 0))
                    + int(resp.usage.get("completion_tokens", 0)),
                )
            ),
        },
    }


def stream_chunk(
    model_name: str,
    *,
    content: str | None = None,
    reasoning: str | None = None,
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
    tool_calls: Any = None,
    function_call: Any = None,
) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    if content is not None:
        delta["content"] = content
    # Forward real structured tool calls on the delta (agent client protocol).
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    if function_call is not None:
        delta["function_call"] = function_call
    chunk: dict[str, Any] = {
        "id": _chat_id(),
        "object": "chat.completion.chunk",
        "created": _ts(),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        chunk["usage"] = {
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
        }
    return chunk


def models_list(*model_names: str) -> dict[str, Any]:
    """Advertise one or more model names (dual-route: main-vision + direct)."""
    data = [
        {
            "id": name,
            "object": "model",
            "created": _ts(),
            "owned_by": "agent-eyes",
        }
        for name in model_names
    ]
    return {"object": "list", "data": data}
