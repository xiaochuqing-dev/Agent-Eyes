"""Offline regressions for vision receipts and fail-closed evidence handoff."""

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
from agent_eyes.core.history_clean import current_visual_evidence_hashes  # noqa: E402
from agent_eyes.core.router import Router  # noqa: E402
from agent_eyes.logs.usage_logger import UsageLogger  # noqa: E402
from agent_eyes.providers.base import ProviderCallResult  # noqa: E402
from agent_eyes.utils.image import resolve_all_images  # noqa: E402
import agent_eyes.core.router as router_mod  # noqa: E402
import agent_eyes.core.vision_pipeline as pipeline_mod  # noqa: E402


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _image_url(color: str) -> str:
    output = io.BytesIO()
    Image.new("RGB", (3, 3), color).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


URL_A = _image_url("red")
URL_B = _image_url("blue")
SEQUENCE_URLS = [_image_url(color) for color in ("red", "blue", "green", "yellow", "purple", "orange")]


def _block(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def _hash(url: str) -> str:
    return resolve_all_images([_block(url)])[0].sha256


HASH_A = _hash(URL_A)
HASH_B = _hash(URL_B)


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


class Vision:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.failed_hashes: set[str] = set()

    def generate_context(self, system_prompt, user_text, images, binding):
        hashes = [image.sha256 for image in images]
        self.calls.append(hashes)
        if any(image_hash in self.failed_hashes for image_hash in hashes):
            return ProviderCallResult(content="unusable", raw={"choices": [{}]})
        return ProviderCallResult(
            content=_packet(hashes[0][:8]),
            raw={"choices": [{"message": {"content": "redacted-in-test"}}]},
            usage={"prompt_tokens": 1, "completion_tokens": 1},
            finish_reason="stop",
        )


class Main:
    def __init__(self) -> None:
        self.calls: list[list[dict]] = []
        self.kwargs: list[dict] = []

    def forward(self, messages, **kwargs):
        self.calls.append(messages)
        self.kwargs.append(kwargs)
        return ProviderCallResult(content="ok", finish_reason="stop")

    def forward_stream(self, messages, **kwargs):
        self.calls.append(messages)
        self.kwargs.append(kwargs)
        yield {"content": "ok"}
        yield {"finish_reason": "stop"}


def _make_router(*, policy: str = "strict"):
    settings = Settings()
    settings.log_mode = "debug"
    settings.vision_failure_policy = policy
    settings.cache_enabled = True
    settings.progress_mode = "silent"
    settings.vision = ProviderConfig(
        provider="minimax", api_key="k", base_url="https://vision.invalid", model="vision", net_mode=NET_DIRECT
    )
    settings.main = ProviderConfig(
        provider="fake", api_key="k", base_url="https://main.invalid", model="main", net_mode=NET_DIRECT
    )
    vision = Vision()
    main = Main()
    pipeline_mod.make_vision_provider = lambda _config: vision
    router_mod.make_main_provider = lambda _config: main
    temp = tempfile.TemporaryDirectory()
    logger = UsageLogger(settings, path=Path(temp.name) / "usage.jsonl")
    router = Router(settings, CostTracker(settings), logger)
    return router, vision, main, logger, temp


def _request(urls: list[str] | None, text: str = "这是什么？", *, tools: bool = False) -> dict:
    if urls is None:
        content: str | list[dict] = text
    else:
        content = ([] if text == "" else [{"type": "text", "text": text}]) + [_block(url) for url in urls]
    request = {
        "model": "agent-eyes-main-vision",
        "messages": [{"role": "user", "content": content}],
    }
    if tools:
        request["tools"] = [{"type": "function", "function": {"name": "list_files", "parameters": {}}}]
        request["tool_choice"] = "auto"
    return request


def test_fresh_and_cached_receipts() -> None:
    router, vision, main, _logger, temp = _make_router()
    try:
        cls = router.pipeline.classify_last_user_images([_block(URL_A)])
        first = router.pipeline.run(_request([URL_A])["messages"], last_user_blocks=[_block(URL_A)], classification=cls)
        receipt = first.vision_receipts[0]
        _assert(receipt.image_hash == HASH_A, str(receipt))
        _assert(receipt.vision_called and receipt.vision_raw_received, str(receipt))
        _assert(receipt.vision_parse_success and receipt.visual_evidence_exists, str(receipt))
        _assert(receipt.retry_count == 0 and receipt.final_status == "success", str(receipt))
        _assert(bool(receipt.evidence_hash), str(receipt))
        _assert(current_visual_evidence_hashes(first.rewritten_messages) == [HASH_A], str(first.rewritten_messages))

        cls2 = router.pipeline.classify_last_user_images([_block(URL_A)])
        cached = router.pipeline.run(_request([URL_A])["messages"], last_user_blocks=[_block(URL_A)], classification=cls2)
        cached_receipt = cached.vision_receipts[0]
        _assert(cached_receipt.cache_hit and not cached_receipt.vision_called, str(cached_receipt))
        _assert(cached_receipt.final_status == "cached", str(cached_receipt))
        _assert(len(vision.calls) == 1, str(vision.calls))
        _assert(main.calls == [], "pipeline-only test unexpectedly called main")
    finally:
        temp.cleanup()


def test_image_only_and_tools() -> None:
    router, _vision, main, _logger, temp = _make_router()
    try:
        response = router.handle(_request([URL_A], "", tools=True))
        _assert(response.error is None, str(response.error))
        user_content = str(main.calls[-1][-1].get("content"))
        _assert("用户本轮只上传了图片，没有额外文字" in user_content, user_content)
        _assert("tools" in main.kwargs[-1] and main.kwargs[-1].get("tool_choice") == "auto", str(main.kwargs[-1]))
    finally:
        temp.cleanup()


def test_strict_failure_and_partial_policy() -> None:
    router, vision, main, _logger, temp = _make_router(policy="strict")
    try:
        vision.failed_hashes.add(HASH_B)
        response = router.handle(_request([URL_A, URL_B], "分别说明"))
        _assert(response.error_kind == "image_error" and "第 2 张" in str(response.error), str(response))
        _assert(main.calls == [], "strict mode called main after one image failed")
        _assert(vision.calls.count([HASH_B]) == 2, f"retry count was not bounded to one: {vision.calls}")
    finally:
        temp.cleanup()

    router, vision, main, _logger, temp = _make_router(policy="partial")
    try:
        vision.failed_hashes.add(HASH_B)
        response = router.handle(_request([URL_A, URL_B], "分别说明"))
        _assert(response.error is None and len(main.calls) == 1, str(response))
        evidence = "\n".join(str(m.get("content", "")) for m in main.calls[-1] if m.get("role") == "system")
        _assert(HASH_A in evidence and HASH_B in evidence and '"final_status": "failed"' in evidence, evidence[:800])
    finally:
        temp.cleanup()


def test_diagnostics_and_plain_text_isolation() -> None:
    router, vision, main, logger, temp = _make_router()
    try:
        router.handle(_request([URL_A]))
        calls = len(vision.calls)
        router.handle(_request(None, "继续说明刚才那张图"))
        historical = "\n".join(
            str(message.get("content", ""))
            for message in main.calls[-1]
            if message.get("role") == "system"
        )
        _assert('"evidence_source": "historical_images"' in historical, historical[:500])
        router.handle(_request(None, "你会不会唱歌？"))
        _assert(len(vision.calls) == calls, "plain text called vision")
        _assert(current_visual_evidence_hashes(main.calls[-1]) == [], "plain text received old visual evidence")
        diagnostics = [entry for entry in logger.read_recent(40) if entry.get("role") == "diagnostic"]
        _assert(any(entry.get("event") == "vision_receipt" for entry in diagnostics), str(diagnostics))
        _assert(any(entry.get("event") == "main_visual_evidence_validation" for entry in diagnostics), str(diagnostics))
        serialized = json.dumps(diagnostics, ensure_ascii=False)
        _assert("data:image" not in serialized and "redacted-in-test" not in serialized, serialized)
    finally:
        temp.cleanup()


class TamperedEvidencePipeline:
    def __init__(self, delegate) -> None:
        self.delegate = delegate

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def run(self, messages, **kwargs):
        result = self.delegate.run(messages, **kwargs)
        if result.packet is not None and result.rewritten_messages:
            result.rewritten_messages = [
                {
                    **message,
                    "content": (
                        str(message.get("content", "")).replace(HASH_A, "0" * 64)
                        if message.get("role") == "system"
                        else message.get("content")
                    ),
                }
                for message in result.rewritten_messages
            ]
        return result


def test_hash_tamper_fails_closed() -> None:
    router, _vision, main, _logger, temp = _make_router()
    router.pipeline = TamperedEvidencePipeline(router.pipeline)
    try:
        response = router.handle(_request([URL_A]))
        _assert(response.error_kind == "image_error", str(response))
        _assert(main.calls == [], "main was called after payload hash mismatch")
    finally:
        temp.cleanup()


def test_six_consecutive_images_do_not_cross_bind() -> None:
    router, vision, main, logger, temp = _make_router()
    try:
        expected_hashes = [_hash(url) for url in SEQUENCE_URLS]
        for image_hash, url in zip(expected_hashes, SEQUENCE_URLS):
            response = router.handle(_request([url]))
            _assert(response.error is None, str(response.error))
            _assert(current_visual_evidence_hashes(main.calls[-1]) == [image_hash], str(main.calls[-1]))
        _assert(vision.calls == [[image_hash] for image_hash in expected_hashes], str(vision.calls))
        validations = [
            entry
            for entry in logger.read_recent(100)
            if entry.get("event") == "main_visual_evidence_validation"
            and entry.get("current_turn_has_image")
        ]
        _assert(len(validations) == 6, str(validations))
        _assert(all(not entry.get("fail_closed_triggered") for entry in validations), str(validations))
    finally:
        temp.cleanup()


def main() -> int:
    tests = [
        test_fresh_and_cached_receipts,
        test_image_only_and_tools,
        test_strict_failure_and_partial_policy,
        test_diagnostics_and_plain_text_isolation,
        test_hash_tamper_fails_closed,
        test_six_consecutive_images_do_not_cross_bind,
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
