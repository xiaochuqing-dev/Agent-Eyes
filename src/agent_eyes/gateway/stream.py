"""SSE streaming helpers (spec section 12 / 13).

Wraps the Router's delta generator into an SSE byte stream the client reads as
text/event-stream. Progress hints are emitted as ordinary content deltas (so
every OpenAI-compatible client shows them), and reasoning/content are forwarded
as separate delta fields to preserve the thinking stream.
"""

from __future__ import annotations

import json
from typing import Any, Iterator

from .models import stream_chunk


def _sse(obj: dict[str, Any]) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def sse_stream(
    router,
    request: dict[str, Any],
    model_name: str,
) -> Iterator[str]:
    """Yield SSE-formatted strings for a streaming chat completion."""
    # Optional leading role chunk (some clients expect an assistant role delta).
    yield _sse(
        stream_chunk(model_name, content=None)
    )

    last_usage: dict[str, int] | None = None
    saw_finish = False
    for delta in router.handle_stream(request):
        if "progress" in delta:
            # Emit progress as a normal content delta so it renders in clients.
            yield _sse(stream_chunk(model_name, content=delta["progress"] + "\n"))
            continue
        if "error" in delta:
            # Emit an error chunk then terminate. We send it as content so the
            # user actually sees it, and also stop the stream.
            msg = delta["error"]
            yield _sse(stream_chunk(model_name, content=f"\n[Agent Eyes 错误] {msg}\n"))
            if not saw_finish:
                yield _sse(stream_chunk(model_name, finish_reason="stop"))
            yield "data: [DONE]\n\n"
            return
        content = delta.get("content")
        reasoning = delta.get("reasoning")
        finish = delta.get("finish_reason")
        usage = delta.get("usage")
        # Forward real structured tool calls (agent client protocol). These are
        # never routed through the text guard; the guard already passed them
        # through untouched.
        tool_calls = delta.get("tool_calls")
        function_call = delta.get("function_call")
        if usage:
            last_usage = usage
        if finish:
            saw_finish = True
        if (
            content is None
            and reasoning is None
            and finish is None
            and not usage
            and tool_calls is None
            and function_call is None
        ):
            continue
        yield _sse(
            stream_chunk(
                model_name,
                content=content,
                reasoning=reasoning,
                finish_reason=finish,
                usage=usage if finish else None,
                tool_calls=tool_calls,
                function_call=function_call,
            )
        )
    # If the provider never sent a finish_reason, emit one now (with usage) so
    # clients see a clean stop. Avoid a duplicate when we already saw one.
    if not saw_finish:
        yield _sse(stream_chunk(model_name, finish_reason="stop", usage=last_usage))
    elif last_usage is not None:
        # Provider finished but didn't attach usage to the finish chunk.
        yield _sse(stream_chunk(model_name, usage=last_usage))
    yield "data: [DONE]\n\n"
