"""Offline regressions for per-turn isolation and main-stream recovery."""

from __future__ import annotations

import base64
import io
import json
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from PIL import Image  # noqa: E402

from agent_eyes.config.settings import NET_DIRECT, ProviderConfig, Settings  # noqa: E402
from agent_eyes.core.cost import CostTracker  # noqa: E402
from agent_eyes.core.request_state import RequestState  # noqa: E402
from agent_eyes.core.router import Router  # noqa: E402
from agent_eyes.gateway.stream import sse_stream  # noqa: E402
from agent_eyes.logs.usage_logger import UsageLogger  # noqa: E402
from agent_eyes.providers.base import ProviderCallResult, ProviderError  # noqa: E402
import agent_eyes.core.router as router_mod  # noqa: E402
import agent_eyes.core.vision_pipeline as pipeline_mod  # noqa: E402


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_request_state_is_fresh_and_cleanup_is_local() -> None:
    first = RequestState.create(route="vision_to_main")
    second = RequestState.create(route="vision_to_main")
    first.current_turn_image_hashes.append("image-a")
    first.stream_buffer.append("partial")
    first.pending_delta = {"content": "partial"}

    first.cleanup()

    _assert(first.request_id != second.request_id, "request ids were reused")
    _assert(first.stream_closed and first.cleanup_done, "first state was not cleaned")
    _assert(first.stream_buffer == [], "stream buffer survived cleanup")
    _assert(first.pending_delta is None, "pending delta survived cleanup")
    _assert(second.current_turn_image_hashes == [], "cleanup mutated another request")


def _image_url(color: str) -> str:
    output = io.BytesIO()
    Image.new("RGB", (3, 3), color).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


URL_A = _image_url("red")
URL_B = _image_url("blue")


def _image_block(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def _packet(label: str) -> str:
    return json.dumps(
        {
            "visual_summary": label,
            "visible_evidence": [f"evidence-{label}"],
            "readable_text": [],
            "spatial_or_structural_context": [],
            "task_relevant_observations": [],
            "uncertain_parts": [],
            "handoff_to_main_model": [],
        },
        ensure_ascii=False,
    )


class RecordingVision:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def generate_context(self, system_prompt, user_text, images, binding):
        hashes = [image.sha256 for image in images]
        self.calls.append(hashes)
        return ProviderCallResult(
            content=_packet(f"image-{len(self.calls)}"),
            usage={"prompt_tokens": 1, "completion_tokens": 1},
            finish_reason="stop",
        )


class RecordingMain:
    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def forward(self, messages, **kwargs):
        self.calls.append(messages)
        return ProviderCallResult(content="ok", finish_reason="stop")

    def forward_stream(self, messages, **kwargs):
        self.calls.append(messages)
        yield {"content": "ok"}
        yield {"finish_reason": "stop"}


def _make_router(main_provider: RecordingMain | None = None) -> tuple[
    Router,
    RecordingVision,
    RecordingMain,
    UsageLogger,
    tempfile.TemporaryDirectory,
]:
    settings = Settings()
    settings.log_mode = "debug"
    settings.cache_enabled = True
    settings.progress_mode = "compact"
    settings.vision = ProviderConfig(
        provider="fake",
        api_key="test-key",
        base_url="https://vision.invalid",
        model="vision",
        net_mode=NET_DIRECT,
    )
    settings.main = ProviderConfig(
        provider="fake",
        api_key="test-key",
        base_url="https://main.invalid",
        model="main",
        net_mode=NET_DIRECT,
    )
    vision = RecordingVision()
    main = main_provider or RecordingMain()
    pipeline_mod.make_vision_provider = lambda _config: vision
    router_mod.make_main_provider = lambda _config: main
    temp = tempfile.TemporaryDirectory()
    logger = UsageLogger(settings, path=Path(temp.name) / "usage.jsonl")
    return Router(settings, CostTracker(settings), logger), vision, main, logger, temp


def _request(urls: list[str] | None, text: str, *, stream: bool = False) -> dict:
    content: str | list[dict]
    if urls:
        content = [{"type": "text", "text": text}] + [_image_block(url) for url in urls]
    else:
        content = text
    return {
        "model": "agent-eyes-main-vision",
        "stream": stream,
        "messages": [{"role": "user", "content": content}],
    }


def _has_visual_context(messages: list[dict]) -> bool:
    return any(
        isinstance(message, dict)
        and message.get("role") == "system"
        and "以下是 Agent Eyes 视觉模型为本轮图片生成的视觉上下文" in str(message.get("content", ""))
        for message in messages
    )


def test_router_creates_distinct_request_states() -> None:
    router, _vision, _main, logger, temp = _make_router()
    try:
        request = {
            "model": "agent-eyes-main-vision",
            "messages": [{"role": "user", "content": "你好，只回复 ok"}],
        }
        router.handle(request)
        router.handle(request)
        lifecycle = [
            entry["message"]
            for entry in logger.read_recent(20)
            if entry.get("role") == "debug"
            and str(entry.get("message", "")).startswith("request_lifecycle ")
        ]
        ids = [part.split("=", 1)[1] for line in lifecycle for part in line.split() if part.startswith("request_id=")]
        _assert(len(ids) == 2, f"expected two lifecycle logs, got {lifecycle}")
        _assert(len(set(ids)) == 2, f"request ids were reused: {ids}")
    finally:
        temp.cleanup()


def test_plain_text_after_images_has_no_visual_evidence() -> None:
    router, vision, main, _logger, temp = _make_router()
    try:
        router.handle(_request([URL_A, URL_B], "分别说明"))
        calls_after_images = len(vision.calls)
        router.handle(_request(None, "你会不会唱歌？"))
        _assert(len(vision.calls) == calls_after_images, "plain text called vision")
        _assert(not _has_visual_context(main.calls[-1]), "old context polluted plain text")
    finally:
        temp.cleanup()


class MissingEvidencePipeline:
    def __init__(self, delegate) -> None:
        self.delegate = delegate

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def run(self, messages, **kwargs):
        result = self.delegate.run(messages, **kwargs)
        if result.packet is not None:
            result.rewritten_messages = self.delegate.strip_images(messages)
        return result


def test_current_image_missing_evidence_fails_closed() -> None:
    router, _vision, main, _logger, temp = _make_router()
    router.pipeline = MissingEvidencePipeline(router.pipeline)
    try:
        response = router.handle(_request([URL_A], "这是什么？"))
        _assert(response.error_kind == "image_error", f"unexpected result: {response}")
        _assert(main.calls == [], "main model was called without visual evidence")
    finally:
        temp.cleanup()


class FailBeforeOutputThenComplete(RecordingMain):
    def __init__(self) -> None:
        super().__init__()
        self.stream_calls = 0
        self.complete_calls = 0

    def forward_stream(self, messages, **kwargs):
        self.stream_calls += 1
        self.calls.append(messages)
        raise ProviderError("stream failed", kind="provider_stream_error")
        yield  # pragma: no cover - keep this a generator

    def forward(self, messages, **kwargs):
        self.complete_calls += 1
        self.calls.append(messages)
        return ProviderCallResult(content="ok", finish_reason="stop")


class EmitThenFail(FailBeforeOutputThenComplete):
    def forward_stream(self, messages, **kwargs):
        self.stream_calls += 1
        self.calls.append(messages)
        yield {"content": "partial"}
        raise ProviderError("stream failed", kind="provider_stream_error")


class FailStreamAndFallback(FailBeforeOutputThenComplete):
    def forward(self, messages, **kwargs):
        self.complete_calls += 1
        self.calls.append(messages)
        raise ProviderError("fallback internals", kind="connection_error")


def _stream_content(chunks: list[dict]) -> str:
    return "".join(str(chunk.get("content", "")) for chunk in chunks)


def test_stream_failure_before_output_falls_back_once() -> None:
    main = FailBeforeOutputThenComplete()
    router, _vision, _main, logger, temp = _make_router(main)
    try:
        chunks = list(router.handle_stream(_request(None, "你好，只回复 ok", stream=True)))
        _assert(_stream_content(chunks) == "ok", str(chunks))
        _assert(main.stream_calls == 1, f"stream calls: {main.stream_calls}")
        _assert(main.complete_calls == 1, f"fallback calls: {main.complete_calls}")
        _assert(main.calls[0] is main.calls[1], "fallback rebuilt the prepared messages")
        lifecycle = [
            str(entry.get("message", ""))
            for entry in logger.read_recent(20)
            if str(entry.get("message", "")).startswith("request_lifecycle ")
        ]
        _assert(len(lifecycle) == 1, str(lifecycle))
        _assert("first_token_received=true" in lifecycle[0], lifecycle[0])
        _assert("fallback_attempted=true" in lifecycle[0], lifecycle[0])
        _assert("fallback_success=true" in lifecycle[0], lifecycle[0])
    finally:
        temp.cleanup()


def test_image_stream_fallback_does_not_repeat_vision() -> None:
    main = FailBeforeOutputThenComplete()
    router, vision, _main, _logger, temp = _make_router(main)
    try:
        chunks = list(router.handle_stream(_request([URL_A], "这是什么？", stream=True)))
        _assert("ok" in _stream_content(chunks), str(chunks))
        _assert(len(vision.calls) == 1, f"vision was repeated: {vision.calls}")
        _assert(main.complete_calls == 1, f"fallback calls: {main.complete_calls}")
    finally:
        temp.cleanup()


def test_stream_failure_after_output_does_not_fallback() -> None:
    main = EmitThenFail()
    router, _vision, _main, _logger, temp = _make_router(main)
    try:
        chunks = list(router.handle_stream(_request(None, "讲个笑话", stream=True)))
        _assert(main.complete_calls == 0, "fallback duplicated partial output")
        _assert(sum("error" in chunk for chunk in chunks) == 1, str(chunks))
    finally:
        temp.cleanup()


def test_failed_fallback_returns_clean_error() -> None:
    main = FailStreamAndFallback()
    router, _vision, _main, _logger, temp = _make_router(main)
    try:
        chunks = list(router.handle_stream(_request(None, "讲个笑话", stream=True)))
        serialized = json.dumps(chunks, ensure_ascii=False)
        _assert("上游模型响应中断，请稍后重试。" in serialized, serialized)
        _assert("fallback internals" not in serialized, serialized)
        _assert("ProviderError" not in serialized, serialized)
        _assert(main.complete_calls == 1, f"fallback calls: {main.complete_calls}")
    finally:
        temp.cleanup()


class CloseTrackingIterator:
    def __init__(self) -> None:
        self.closed = False
        self.sent = False

    def __iter__(self):
        return self

    def __next__(self):
        if self.sent:
            raise StopIteration
        self.sent = True
        return {"content": "partial"}

    def close(self) -> None:
        self.closed = True


def test_sse_close_propagates_to_router_iterator() -> None:
    tracked = CloseTrackingIterator()

    class TrackingRouter:
        def handle_stream(self, request):
            return tracked

    stream = sse_stream(TrackingRouter(), {"stream": True}, "test-model")
    next(stream)  # assistant role
    next(stream)  # first model delta
    stream.close()
    _assert(tracked.closed, "SSE close did not close the router iterator")


class FailFirstRequestThenSucceed(FailBeforeOutputThenComplete):
    def forward_stream(self, messages, **kwargs):
        self.stream_calls += 1
        self.calls.append(messages)
        if self.stream_calls == 1:
            raise ProviderError("stream failed", kind="provider_stream_error")
        yield {"content": "recovered"}
        yield {"finish_reason": "stop"}

    def forward(self, messages, **kwargs):
        self.complete_calls += 1
        self.calls.append(messages)
        raise ProviderError("fallback failed", kind="connection_error")


def test_failed_turn_cleanup_does_not_pollute_retry() -> None:
    main = FailFirstRequestThenSucceed()
    router, _vision, _main, logger, temp = _make_router(main)
    try:
        first = list(router.handle_stream(_request(None, "讲个笑话", stream=True)))
        second = list(router.handle_stream(_request(None, "讲个笑话", stream=True)))
        _assert(any("error" in chunk for chunk in first), str(first))
        _assert(_stream_content(second) == "recovered", str(second))
        lifecycle = [
            str(entry.get("message", ""))
            for entry in logger.read_recent(40)
            if str(entry.get("message", "")).startswith("request_lifecycle ")
        ]
        _assert(len(lifecycle) == 2, str(lifecycle))
        _assert(all("cleanup_done=true" in line for line in lifecycle), str(lifecycle))
        ids = [part for line in lifecycle for part in line.split() if part.startswith("request_id=")]
        _assert(len(set(ids)) == 2, str(ids))
        serialized = "\n".join(lifecycle)
        _assert("讲个笑话" not in serialized, "request content leaked into diagnostics")
        for field in (
            "current_turn_has_image=",
            "current_turn_images_count=",
            "explicit_reference_previous_image=",
            "visual_evidence_injected=",
            "main_payload_has_visual_evidence=",
            "stream_started=",
            "first_token_received=",
            "stream_completed=",
            "stream_error_type=",
            "fallback_attempted=",
            "fallback_success=",
            "cleanup_done=",
        ):
            _assert(all(field in line for line in lifecycle), f"missing {field}: {lifecycle}")
    finally:
        temp.cleanup()


def main() -> int:
    tests = [
        test_request_state_is_fresh_and_cleanup_is_local,
        test_router_creates_distinct_request_states,
        test_plain_text_after_images_has_no_visual_evidence,
        test_current_image_missing_evidence_fails_closed,
        test_stream_failure_before_output_falls_back_once,
        test_image_stream_fallback_does_not_repeat_vision,
        test_stream_failure_after_output_does_not_fallback,
        test_failed_fallback_returns_clean_error,
        test_sse_close_propagates_to_router_iterator,
        test_failed_turn_cleanup_does_not_pollute_retry,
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
