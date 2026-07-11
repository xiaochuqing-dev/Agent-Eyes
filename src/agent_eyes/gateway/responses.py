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
import os as _os
import queue
import threading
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
        pending_reasoning = ""
        pending_assistant: dict[str, Any] | None = None
        for item in raw_input:
            if isinstance(item, dict) and item.get("type") == "reasoning":
                pending_reasoning = _extract_reasoning_text(item)
                continue
            msg = _input_item_to_message(item)
            if msg is None:
                continue
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                if pending_assistant is None:
                    pending_assistant = msg
                else:
                    pending_assistant["tool_calls"].extend(msg["tool_calls"])
                if pending_reasoning:
                    pending_assistant["reasoning_content"] = pending_reasoning
                    pending_reasoning = ""
                continue
            if pending_assistant is not None:
                messages.append(pending_assistant)
                pending_assistant = None
            if msg is not None:
                if pending_reasoning and msg.get("role") == "assistant":
                    msg["reasoning_content"] = pending_reasoning
                    pending_reasoning = ""
                messages.append(msg)
        if pending_assistant is not None:
            messages.append(pending_assistant)

    # If still empty, fall back to empty user message (Router will 400).
    if not messages:
        messages.append({"role": "user", "content": ""})

    chat_body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": bool(body.get("stream", False)),
        "_preserve_reasoning": True,
    }
    # max_output_tokens (Responses API) -> max_completion_tokens (our kwarg).
    if body.get("max_output_tokens") is not None:
        chat_body["max_completion_tokens"] = body["max_output_tokens"]
    # Forward a few harmless params if Codex sent them.
    for k in ("temperature", "top_p"):
        if body.get(k) is not None:
            chat_body[k] = body[k]
    # Responses uses flat function definitions while Chat Completions nests
    # each definition under ``function``. Convert the compatible subset so an
    # OpenAI-compatible upstream does not reject Codex's request schema.
    tools = _responses_tools_to_chat(body.get("tools"))
    if tools:
        chat_body["tools"] = tools
        tool_choice = _responses_tool_choice_to_chat(body.get("tool_choice"))
        if tool_choice is not None:
            chat_body["tool_choice"] = tool_choice
        if body.get("parallel_tool_calls") is not None:
            chat_body["parallel_tool_calls"] = body["parallel_tool_calls"]

    return chat_body


def _responses_tools_to_chat(raw_tools: Any) -> list[dict[str, Any]]:
    """Convert Responses function tools to Chat Completions definitions.

    Namespace, web-search, and other Responses-only tool types require a full
    result bridge and are intentionally left out of this minimal adapter.
    """
    if not isinstance(raw_tools, list):
        return []
    converted: list[dict[str, Any]] = []
    for tool in raw_tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        nested = tool.get("function")
        if isinstance(nested, dict) and nested.get("name"):
            converted.append({"type": "function", "function": dict(nested)})
            continue
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            continue
        function: dict[str, Any] = {
            "name": name,
            "parameters": tool.get("parameters")
            if isinstance(tool.get("parameters"), dict)
            else {"type": "object", "properties": {}},
        }
        if isinstance(tool.get("description"), str):
            function["description"] = tool["description"]
        if tool.get("strict") is not None:
            function["strict"] = bool(tool["strict"])
        converted.append({"type": "function", "function": function})
    return converted


def _responses_tool_choice_to_chat(raw_choice: Any) -> Any:
    """Convert a named Responses function choice; preserve string choices."""
    if isinstance(raw_choice, str):
        return raw_choice
    if not isinstance(raw_choice, dict) or raw_choice.get("type") != "function":
        return None
    nested = raw_choice.get("function")
    name = nested.get("name") if isinstance(nested, dict) else raw_choice.get("name")
    if not isinstance(name, str) or not name:
        return None
    return {"type": "function", "function": {"name": name}}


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


def _extract_reasoning_text(item: dict[str, Any]) -> str:
    """提取需要随工具调用回传给 DeepSeek 的推理内容。"""
    parts = item.get("summary") or item.get("content") or []
    if isinstance(parts, str):
        return parts
    if not isinstance(parts, list):
        return ""
    return "\n".join(
        str(part.get("text") or part.get("content") or "")
        for part in parts
        if isinstance(part, dict) and (part.get("text") or part.get("content"))
    )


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

    item_type = item.get("type")
    if item_type == "function_call":
        name = item.get("name")
        call_id = item.get("call_id") or item.get("id")
        arguments = item.get("arguments", "{}")
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments, ensure_ascii=False)
        if isinstance(name, str) and name and isinstance(call_id, str) and call_id:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": str(arguments)},
                    }
                ],
            }
        return None
    if item_type == "function_call_output":
        call_id = item.get("call_id")
        output = item.get("output", "")
        if not isinstance(output, str):
            output = json.dumps(output, ensure_ascii=False)
        if isinstance(call_id, str) and call_id:
            return {"role": "tool", "tool_call_id": call_id, "content": output}
        return None

    role = str(item.get("role") or "user")
    # Codex/OpenAI Responses API uses "developer" role, but DeepSeek/GLM and
    # most OpenAI-compatible providers only accept system/user/assistant/tool.
    # Map "developer" -> "system" (they serve the same purpose).
    if role == "developer":
        role = "system"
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
    normalized_calls = _normalized_tool_calls(
        getattr(resp, "tool_calls", None), getattr(resp, "function_call", None)
    )
    if normalized_calls and getattr(resp, "reasoning", None):
        output.append(_responses_reasoning_item(str(resp.reasoning)))
    for call in normalized_calls:
        output.append(_responses_function_item(call, status="completed"))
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
    if not normalized_calls and getattr(resp, "reasoning", None):
        output.append(_responses_reasoning_item(str(resp.reasoning)))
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


def _normalized_tool_calls(tool_calls: Any, function_call: Any = None) -> list[dict[str, str]]:
    """统一 Chat Completions 工具调用，保留调用编号。"""
    raw_calls = tool_calls if isinstance(tool_calls, list) else []
    if not raw_calls and isinstance(function_call, dict):
        raw_calls = [{"id": "call_" + uuid.uuid4().hex[:24], "function": function_call}]
    normalized: list[dict[str, str]] = []
    for raw in raw_calls:
        if not isinstance(raw, dict):
            continue
        function = raw.get("function") if isinstance(raw.get("function"), dict) else {}
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        arguments = function.get("arguments", "{}")
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments, ensure_ascii=False)
        call_id = raw.get("id")
        if not isinstance(call_id, str) or not call_id:
            call_id = "call_" + uuid.uuid4().hex[:24]
        normalized.append(
            {"call_id": call_id, "name": name, "arguments": str(arguments)}
        )
    return normalized


def _responses_function_item(call: dict[str, str], status: str) -> dict[str, Any]:
    """生成 Codex 可执行的 Responses function_call 项。"""
    return {
        "id": "fc_" + uuid.uuid4().hex[:24],
        "type": "function_call",
        "status": status,
        "call_id": call["call_id"],
        "name": call["name"],
        "arguments": call["arguments"],
    }


def _responses_reasoning_item(reasoning: str) -> dict[str, Any]:
    """生成可在下一轮回传的 Responses reasoning 项。"""
    return {
        "id": "rs_" + uuid.uuid4().hex[:24],
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": reasoning}],
    }


def _merge_stream_tool_calls(
    buffers: dict[int, dict[str, str]], raw_calls: Any
) -> None:
    """按 index 合并流式工具名称和参数片段。"""
    if not isinstance(raw_calls, list):
        return
    for position, raw in enumerate(raw_calls):
        if not isinstance(raw, dict):
            continue
        index = raw.get("index") if isinstance(raw.get("index"), int) else position
        current = buffers.setdefault(
            index, {"call_id": "", "name": "", "arguments": ""}
        )
        if raw.get("id"):
            current["call_id"] = str(raw["id"])
        function = raw.get("function") if isinstance(raw.get("function"), dict) else {}
        if function.get("name"):
            current["name"] += str(function["name"])
        if function.get("arguments"):
            current["arguments"] += str(function["arguments"])


# ---------------------------------------------------------------------------
# Diagnostic logging (spec section 1 / 2): AGENT_EYES_DEBUG_RESPONSES=1 enables
# safe, redacted logging of Codex requests + the exact SSE event sequence sent.
# ---------------------------------------------------------------------------
import logging as _logging
import os as _os

_resp_logger = _logging.getLogger("agent_eyes.responses")
_DEBUG = _os.environ.get("AGENT_EYES_DEBUG_RESPONSES", "") == "1"
_FAKE_OK = _os.environ.get("AGENT_EYES_RESPONSES_FAKE_OK", "") == "1"

# Error log: ALWAYS written (even without DEBUG), so exe users can diagnose
# response.failed without setting env vars. Only logs errors, never full keys.
_ERROR_LOG_PATH = None


def _error_log_path():
    global _ERROR_LOG_PATH
    if _ERROR_LOG_PATH is None:
        try:
            from ..config.storage import default_data_dir
            _ERROR_LOG_PATH = default_data_dir() / "responses_errors.log"
        except Exception:
            _ERROR_LOG_PATH = None
    return _ERROR_LOG_PATH


def _log_error(msg: str) -> None:
    """Always log errors to file (no env var needed). Never logs API keys."""
    from datetime import datetime
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    _resp_logger.error(line)
    p = _error_log_path()
    if p is not None:
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

_DIAG_PATH = None


def _diag_path():
    """Lazy path for the responses debug log under the .agent-eyes data dir."""
    global _DIAG_PATH
    if _DIAG_PATH is None:
        try:
            from ..config.storage import default_data_dir
            _DIAG_PATH = default_data_dir() / "responses_debug.log"
        except Exception:
            _DIAG_PATH = None
    return _DIAG_PATH


def _diag_log(msg: str) -> None:
    """Write a diagnostic line to the responses debug log (always, when DEBUG=1)."""
    if not _DEBUG:
        return
    from datetime import datetime
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    _resp_logger.info(line)
    p = _diag_path()
    if p is not None:
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def _summarize_request(body: dict[str, Any], headers: dict[str, str]) -> str:
    """Build a safe, redacted summary of a Codex Responses request."""
    def has(key):
        return "yes" if body.get(key) is not None else "no"

    # input type
    inp = body.get("input")
    if isinstance(inp, str):
        inp_type = f"string(len={len(inp)})"
    elif isinstance(inp, list):
        inp_type = f"array(len={len(inp)})"
    else:
        inp_type = str(type(inp).__name__)

    # redact Authorization / API key from headers
    safe_headers = {}
    for k, v in (headers or {}).items():
        kl = k.lower()
        if kl in ("authorization", "api-key", "x-api-key") or "key" in kl:
            safe_headers[k] = "***redacted***"
        else:
            safe_headers[k] = v

    # Codex extra fields (spec section 5) — log presence. tools/tool_choice/
    # parallel_tool_calls are now FORWARDED to the main model (passthrough /
    # block_fake_text_only modes) so Codex keeps its tool capability; the rest
    # are still ignored safely.
    extra_fields = [
        "tools", "tool_choice", "parallel_tool_calls", "reasoning", "store",
        "include", "previous_response_id", "metadata", "text",
    ]
    present_extra = [f for f in extra_fields if body.get(f) is not None]

    return (
        f"REQ method=POST path=/v1/responses stream={has('stream')} "
        f"model={body.get('model')} input_type={inp_type} "
        f"instructions={has('instructions')} max_output_tokens={body.get('max_output_tokens')} "
        f"extra_fields_present={present_extra} headers={safe_headers}"
    )


# ---------------------------------------------------------------------------
# Streaming: stable "fetch full response, then wrap into complete SSE lifecycle".
# ---------------------------------------------------------------------------
def _sse(event_type: str, data: dict[str, Any]) -> str:
    """Format one SSE event block: event: line + data: line + blank line."""
    raw = f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
    if _DEBUG:
        _diag_log(f"SSE event={event_type} keys={sorted(data.keys())}")
    return raw


def responses_sse_stream(
    router,
    request: dict[str, Any],
    model_name: str,
    raw_body: dict[str, Any] | None = None,
    raw_headers: dict[str, str] | None = None,
) -> Iterator[str]:
    """Yield a complete Responses-API SSE lifecycle for a streaming request.

    Each event's data JSON carries ``type`` (matching the event name) and a
    monotonically increasing ``sequence_number``. The response.created /
    in_progress / completed events nest the full response object under a
    ``response`` key (not at the data top level) — this is the structure Codex
    expects. See the spec fix doc section 2/3.
    """
    resp_id = _resp_id()
    msg_id = "msg_" + uuid.uuid4().hex[:24]
    _seq = 0  # sequence counter

    def _next_seq() -> int:
        nonlocal _seq
        _seq += 1
        return _seq

    # Build a full response object (reused across created/in_progress/completed).
    def _response_obj(status: str, text: str | None = None, usage: dict | None = None) -> dict[str, Any]:
        content = []
        if text is not None:
            content = [{"type": "output_text", "text": text, "annotations": []}]
        return {
            "id": resp_id,
            "object": "response",
            "created_at": _ts(),
            "model": model_name,
            "status": status,
            "output": [
                {
                    "id": msg_id,
                    "type": "message",
                    "status": status,
                    "role": "assistant",
                    "content": content,
                }
            ],
            "output_text": text,
            "usage": usage or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        }

    send_done = _os.environ.get("AGENT_EYES_RESPONSES_SEND_DONE", "1") != "0"

    # ---- Diagnostic: log the real Codex request summary ----
    if raw_body is not None:
        _diag_log(_summarize_request(raw_body, raw_headers or {}))

    fake_ok = _FAKE_OK
    try:
        route = router.resolve_route(request)
    except Exception:
        route = "vision_to_main"
    _diag_log(f"STREAM model={model_name} route={route} stream=true fake_ok={fake_ok} send_done={send_done}")

    # ---- 1. response.created (immediate) ----
    yield _sse(
        "response.created",
        {
            "type": "response.created",
            "sequence_number": _next_seq(),
            "response": _response_obj("in_progress"),
        },
    )
    _diag_log("SENT response.created (immediate)")

    # ---- 2. response.in_progress ----
    yield _sse(
        "response.in_progress",
        {
            "type": "response.in_progress",
            "sequence_number": _next_seq(),
            "response": _response_obj("in_progress"),
        },
    )

    # ---- 3. Consume the shared Router stream in a background thread. ----
    # The queue lets this adapter send heartbeats while the provider is waiting
    # without replacing Router.handle_stream's cleanup and per-turn isolation.
    text = ""
    usage: dict[str, int] = {}
    failed = False
    fail_msg = ""
    fail_layer = "responses_adapter"
    stream_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
    stop_event = threading.Event()
    router_stream = None
    text_started = False
    tool_call_buffers: dict[int, dict[str, str]] = {}
    reasoning_text = ""

    def _text_start_events() -> list[str]:
        nonlocal text_started
        if text_started:
            return []
        text_started = True
        return [
            _sse(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "sequence_number": _next_seq(),
                    "output_index": 0,
                    "item": {
                        "id": msg_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                },
            ),
            _sse(
                "response.content_part.added",
                {
                    "type": "response.content_part.added",
                    "sequence_number": _next_seq(),
                    "item_id": msg_id,
                    "output_index": 0,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
            ),
        ]

    def _text_delta(delta_text: str) -> str:
        return _sse(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "sequence_number": _next_seq(),
                "item_id": msg_id,
                "output_index": 0,
                "content_index": 0,
                "delta": delta_text,
            },
        )

    if fake_ok:
        text = "ok"
        _diag_log("FAKE_OK: skipping providers, returning 'ok'")
        yield from _text_start_events()
        yield _text_delta(text)
    else:
        inner_request = dict(request)
        inner_request["stream"] = True

        def _consume_router_stream():
            nonlocal router_stream
            try:
                router_stream = router.handle_stream(inner_request)
                for delta in router_stream:
                    if stop_event.is_set():
                        break
                    stream_queue.put(("delta", delta))
            except Exception as exc:  # noqa: BLE001
                stream_queue.put(("exception", exc))
            finally:
                if router_stream is not None:
                    close = getattr(router_stream, "close", None)
                    if callable(close):
                        close()
                stream_queue.put(("done", None))

        worker = threading.Thread(target=_consume_router_stream, daemon=True)
        worker.start()
        _diag_log("shared router stream worker started")

        heartbeat_interval = 1.5
        try:
            while True:
                try:
                    kind, payload = stream_queue.get(timeout=heartbeat_interval)
                except queue.Empty:
                    yield ": keepalive\n\n"
                    continue

                if kind == "done":
                    break
                if kind == "exception":
                    failed = True
                    fail_layer = "router"
                    fail_msg = f"router error: {type(payload).__name__}: {payload}"
                    break

                delta = payload if isinstance(payload, dict) else {}
                if delta.get("error"):
                    failed = True
                    fail_msg = str(delta["error"])
                    fail_layer = str(delta.get("error_kind") or "provider_error")
                    break
                if delta.get("tool_calls"):
                    _merge_stream_tool_calls(tool_call_buffers, delta["tool_calls"])
                if delta.get("reasoning"):
                    reasoning_text += str(delta["reasoning"])
                if delta.get("function_call"):
                    legacy = delta["function_call"]
                    if isinstance(legacy, dict):
                        current = tool_call_buffers.setdefault(
                            0, {"call_id": "", "name": "", "arguments": ""}
                        )
                        current["call_id"] = current["call_id"] or (
                            "call_" + uuid.uuid4().hex[:24]
                        )
                        current["name"] += str(legacy.get("name") or "")
                        current["arguments"] += str(legacy.get("arguments") or "")
                delta_text = delta.get("content")
                if delta.get("progress"):
                    delta_text = str(delta["progress"]) + "\n"
                if delta_text:
                    delta_text = str(delta_text)
                    text += delta_text
                    yield from _text_start_events()
                    yield _text_delta(delta_text)
                if delta.get("usage"):
                    usage = delta["usage"]
        finally:
            stop_event.set()

        if failed:
            _diag_log(f"ERROR layer={fail_layer}: {str(fail_msg)[:120]}")
            _log_error(f"ERROR layer={fail_layer} msg={str(fail_msg)[:300]}")
        else:
            _diag_log(f"OK text_len={len(text)} usage={usage}")

    # ---- 4. error path ----
    if failed:
        _failed_resp = _response_obj("failed")
        _failed_resp["error"] = {
            "code": fail_layer,
            "message": str(fail_msg)[:300],
            "stage": fail_layer,
        }
        yield _sse(
            "response.failed",
            {
                "type": "response.failed",
                "sequence_number": _next_seq(),
                "response": _failed_resp,
            },
        )
        _diag_log(
            f"SENT response.failed | stage={fail_layer} "
            f"msg={str(fail_msg)[:200]}"
        )
        if send_done:
            yield "data: [DONE]\n\n"
            _diag_log("SENT [DONE] (error path)")
        return

    # ---- 5. 完成文本或函数调用输出 ----
    completed_output: list[dict[str, Any]] = []
    normalized_calls = [
        call
        for _, call in sorted(tool_call_buffers.items())
        if call.get("name")
    ]
    if reasoning_text and normalized_calls:
        reasoning_item = _responses_reasoning_item(reasoning_text)
        yield _sse(
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "sequence_number": _next_seq(),
                "output_index": 0,
                "item": reasoning_item,
            },
        )
        yield _sse(
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "sequence_number": _next_seq(),
                "output_index": 0,
                "item": reasoning_item,
            },
        )
        completed_output.append(reasoning_item)
    output_offset = len(completed_output)
    for index, call in enumerate(normalized_calls, start=output_offset):
        call["call_id"] = call.get("call_id") or (
            "call_" + uuid.uuid4().hex[:24]
        )
        call["arguments"] = call.get("arguments") or "{}"
        item = _responses_function_item(call, status="in_progress")
        yield _sse(
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "sequence_number": _next_seq(),
                "output_index": index,
                "item": item,
            },
        )
        yield _sse(
            "response.function_call_arguments.delta",
            {
                "type": "response.function_call_arguments.delta",
                "sequence_number": _next_seq(),
                "item_id": item["id"],
                "output_index": index,
                "delta": call["arguments"],
            },
        )
        yield _sse(
            "response.function_call_arguments.done",
            {
                "type": "response.function_call_arguments.done",
                "sequence_number": _next_seq(),
                "item_id": item["id"],
                "output_index": index,
                "arguments": call["arguments"],
            },
        )
        item["status"] = "completed"
        yield _sse(
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "sequence_number": _next_seq(),
                "output_index": index,
                "item": item,
            },
        )
        completed_output.append(item)

    if not normalized_calls:
        yield from _text_start_events()
        yield _sse(
            "response.output_text.done",
            {
                "type": "response.output_text.done",
                "sequence_number": _next_seq(),
                "item_id": msg_id,
                "output_index": 0,
                "content_index": 0,
                "text": text,
            },
        )
        yield _sse(
            "response.content_part.done",
            {
                "type": "response.content_part.done",
                "sequence_number": _next_seq(),
                "item_id": msg_id,
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": text, "annotations": []},
            },
        )
        message_item = {
            "id": msg_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
        yield _sse(
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "sequence_number": _next_seq(),
                "output_index": 0,
                "item": message_item,
            },
        )
        completed_output.append(message_item)

    # ---- 6. response.completed ----
    completed_usage = {
        "input_tokens": int(usage.get("prompt_tokens", 0)),
        "output_tokens": int(usage.get("completion_tokens", 0)),
        "total_tokens": int(usage.get("total_tokens", 0)),
    }
    completed_response = _response_obj("completed", text=text, usage=completed_usage)
    completed_response["output"] = completed_output
    completed_response["output_text"] = text if not normalized_calls else ""
    completed_data = {
        "type": "response.completed",
        "sequence_number": _next_seq(),
        "response": completed_response,
    }
    yield _sse("response.completed", completed_data)
    _diag_log(
        f"SENT response.completed | type={completed_data['type']} "
        f"seq={completed_data['sequence_number']} "
        f"response.status={completed_data['response']['status']} "
        f"response.output_text={completed_data['response']['output_text']!r} "
        f"output_count={len(completed_output)}"
    )

    # ---- 7. [DONE] (optional, controlled by AGENT_EYES_RESPONSES_SEND_DONE) ----
    if send_done:
        yield "data: [DONE]\n\n"
        _diag_log("SENT [DONE] (success path)")
    else:
        _diag_log("SKIPPED [DONE] (send_done=0)")
