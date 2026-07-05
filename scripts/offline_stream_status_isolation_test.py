"""Offline regressions for stream errors and Agent Eyes status isolation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from agent_eyes.config.settings import ProviderConfig  # noqa: E402
from agent_eyes.core.history_clean import clean_history_for_main_model  # noqa: E402
from agent_eyes.gateway.stream import sse_stream  # noqa: E402
from agent_eyes.providers.base import BaseProvider, ProviderError  # noqa: E402


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_unread_stream_error_body_is_consumed() -> None:
    provider = BaseProvider(
        ProviderConfig(
            provider="test-provider",
            api_key="secret",
            base_url="https://provider.invalid/v1",
            model="test-model",
        )
    )
    response = httpx.Response(
        502,
        headers={"content-type": "application/json"},
        stream=httpx.ByteStream(
            b'{"error":{"message":"upstream unavailable","type":"upstream_error"}}'
        ),
    )

    try:
        provider._raise_for_status(response)
    except ProviderError as exc:
        _assert(exc.kind == "upstream_error", f"unexpected error kind: {exc.kind}")
        _assert("upstream unavailable" in str(exc), f"unexpected message: {exc}")
    except httpx.ResponseNotRead as exc:
        raise AssertionError("unread streaming response leaked ResponseNotRead") from exc
    else:
        raise AssertionError("expected ProviderError for HTTP 502")

    _assert(response.is_stream_consumed, "error response body was not consumed")


def test_sse_stream_interrupt_has_one_clean_finish() -> None:
    class InterruptingRouter:
        def handle_stream(self, request):
            yield {"content": "partial"}
            raise httpx.ResponseNotRead()

    chunks = list(sse_stream(InterruptingRouter(), {"stream": True}, "test-model"))
    joined = "".join(chunks)
    _assert("ResponseNotRead" not in joined, joined)
    _assert(joined.count("上游模型响应中断，请稍后重试。") == 1, joined)
    _assert("provider_stream_error" not in joined, joined)
    _assert(chunks[-1] == "data: [DONE]\n\n", "stream did not end with [DONE]")

    finish_count = 0
    for chunk in chunks:
        if not chunk.startswith("data: ") or chunk == "data: [DONE]\n\n":
            continue
        payload = json.loads(chunk[len("data: ") :])
        if payload["choices"][0].get("finish_reason"):
            finish_count += 1
    _assert(finish_count == 1, f"expected one finish chunk, got {finish_count}")


def test_history_drops_progress_and_error_text() -> None:
    messages = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "[Agent Eyes] 已收到请求，正在判断路由……"},
        {
            "role": "assistant",
            "content": (
                "真正回答。\n"
                "[Agent Eyes 错误] 流式处理失败：ResponseNotRead\n"
                "保留结尾。"
            ),
        },
        {"role": "user", "content": "继续说"},
    ]

    cleaned = clean_history_for_main_model(messages)
    serialized = json.dumps(cleaned, ensure_ascii=False)
    _assert("[Agent Eyes]" not in serialized, serialized)
    _assert("[Agent Eyes 错误]" not in serialized, serialized)
    _assert("ResponseNotRead" not in serialized, serialized)
    _assert("真正回答。" in serialized and "保留结尾。" in serialized, serialized)
    _assert(
        not any(
            item.get("role") == "assistant"
            and item.get("content") == "（上一轮包含不支持的工具调用文本，已清理。）"
            for item in cleaned
        ),
        f"internal-only turn left a conversational placeholder: {serialized}",
    )


def main() -> int:
    tests = [
        test_unread_stream_error_body_is_consumed,
        test_sse_stream_interrupt_has_one_clean_finish,
        test_history_drops_progress_and_error_text,
    ]
    failures: list[str] = []
    for test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{test.__name__}: {type(exc).__name__}: {exc}")
            print(f"[FAIL] {failures[-1]}")
        else:
            print(f"[PASS] {test.__name__}")
    if failures:
        print(f"failed {len(failures)}/{len(tests)}")
        return 1
    print(f"passed {len(tests)}/{len(tests)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
