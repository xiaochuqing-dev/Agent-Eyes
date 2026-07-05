"""Offline regression tests for ordered multi-image visual context handling."""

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
from agent_eyes.core.router import Router  # noqa: E402
from agent_eyes.logs.usage_logger import UsageLogger  # noqa: E402
from agent_eyes.providers.base import ProviderCallResult  # noqa: E402
from agent_eyes.utils.image import resolve_all_images  # noqa: E402
import agent_eyes.core.router as router_mod  # noqa: E402
import agent_eyes.core.vision_pipeline as pipeline_mod  # noqa: E402


class Reporter:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        if condition:
            self.passed += 1
            print(f"  [PASS] {name}")
        else:
            self.failed += 1
            print(f"  [FAIL] {name}: {detail}")

    def result(self) -> int:
        total = self.passed + self.failed
        print(f"\n通过 {self.passed}/{total}，失败 {self.failed}/{total}")
        return 1 if self.failed else 0


R = Reporter()


def _image_url(color: str) -> str:
    out = io.BytesIO()
    Image.new("RGB", (3, 3), color).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


URL_A = _image_url("red")
URL_B = _image_url("blue")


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


class RecordingVision:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.failed_hashes: set[str] = set()

    def generate_context(self, system_prompt, user_text, images, binding):
        hashes = [image.sha256 for image in images]
        self.calls.append(hashes)
        if any(image_hash in self.failed_hashes for image_hash in hashes):
            return ProviderCallResult(
                content="not a usable visual packet",
                reasoning=None,
                usage={"prompt_tokens": 1, "completion_tokens": 1},
                finish_reason="stop",
            )
        label = "image-a" if hashes == [HASH_A] else "image-b" if hashes == [HASH_B] else "combined"
        return ProviderCallResult(
            content=_packet(label),
            reasoning=None,
            usage={"prompt_tokens": 1, "completion_tokens": 1},
            finish_reason="stop",
        )


class RecordingMain:
    def __init__(self) -> None:
        self.calls = 0
        self.last_messages: list[dict] = []
        self.last_kwargs: dict = {}

    def forward(self, messages, **kwargs):
        self.calls += 1
        self.last_messages = messages
        self.last_kwargs = kwargs
        return ProviderCallResult(
            content="main answer",
            reasoning=None,
            usage={},
            finish_reason="stop",
        )

    def forward_stream(self, messages, **kwargs):
        self.calls += 1
        self.last_messages = messages
        self.last_kwargs = kwargs
        yield {"content": "main answer"}
        yield {"finish_reason": "stop", "usage": {}}


def _make_router():
    settings = Settings()
    settings.cache_enabled = True
    settings.vision_failure_policy = "partial"
    settings.progress_mode = "compact"
    settings.vision = ProviderConfig(
        provider="fake", api_key="k", base_url="https://vision.invalid", model="vision", net_mode=NET_DIRECT
    )
    settings.main = ProviderConfig(
        provider="fake", api_key="k", base_url="https://main.invalid", model="main", net_mode=NET_DIRECT
    )
    vision = RecordingVision()
    main = RecordingMain()
    pipeline_mod.make_vision_provider = lambda _config: vision
    router_mod.make_main_provider = lambda _config: main
    temp = tempfile.TemporaryDirectory()
    logger = UsageLogger(settings, path=Path(temp.name) / "usage.jsonl")
    router = Router(settings, CostTracker(settings), logger)
    router._test_tempdir = temp
    return router, vision, main


def _request(urls: list[str] | None = None, text: str = "分别说明这些图片", *, stream=False, tools=False):
    content: str | list[dict]
    if urls:
        content = [{"type": "text", "text": text}] + [_block(url) for url in urls]
    else:
        content = text
    request = {
        "model": "agent-eyes-main-vision",
        "stream": stream,
        "messages": [{"role": "user", "content": content}],
    }
    if tools:
        request["tools"] = [{"type": "function", "function": {"name": "list_files", "parameters": {}}}]
        request["tool_choice"] = "auto"
    return request


def _context(main: RecordingMain) -> str:
    return "\n".join(
        str(message.get("content", ""))
        for message in main.last_messages
        if isinstance(message, dict) and message.get("role") == "system"
    )


def test_two_new_images() -> None:
    print("[1] 两张新图逐张识别并按顺序合并")
    router, vision, main = _make_router()
    response = router.handle(_request([URL_A, URL_B], tools=True))
    context = _context(main)
    R.check("请求成功", response.error is None, str(response.error))
    R.check("逐图调用 vision", vision.calls == [[HASH_A], [HASH_B]], str(vision.calls))
    R.check("注入两张图的有序上下文", "image-a" in context and "image-b" in context, context[:300])
    R.check("主模型知道图片总数", '"total_images": 2' in context, context[:300])
    R.check("工具字段保持", "tools" in main.last_kwargs and main.last_kwargs.get("tool_choice") == "auto")


def test_mixed_and_all_cached() -> None:
    print("[2] 缓存图与新图正确合并；全缓存不调用 vision")
    router, vision, main = _make_router()
    router.handle(_request([URL_A]))
    vision.calls.clear()
    mixed = router.handle(_request([URL_A, URL_B]))
    mixed_context = _context(main)
    R.check("混合场景仅识别新图", vision.calls == [[HASH_B]], str(vision.calls))
    R.check("混合场景包含缓存图与新图", mixed.error is None and "image-a" in mixed_context and "image-b" in mixed_context, mixed_context[:300])
    vision.calls.clear()
    cached = router.handle(_request([URL_A, URL_B]))
    cached_context = _context(main)
    R.check("全缓存不调用 vision", vision.calls == [], str(vision.calls))
    R.check("全缓存仍注入两图上下文", cached.error is None and "image-a" in cached_context and "image-b" in cached_context, cached_context[:300])


def test_partial_and_total_failure() -> None:
    print("[3] 单图失败允许 partial success；全部失败不调用 main")
    router, vision, main = _make_router()
    vision.failed_hashes.add(HASH_B)
    partial = router.handle(_request([URL_A, URL_B]))
    context = _context(main)
    R.check("部分失败仍成功", partial.error is None and main.calls == 1, str(partial.error))
    R.check("上下文标明第2张失败", '"image_index": 2' in context and '"error"' in context, context[:400])

    router2, vision2, main2 = _make_router()
    vision2.failed_hashes.update((HASH_A, HASH_B))
    failed = router2.handle(_request([URL_A, URL_B]))
    R.check("全部失败返回错误", failed.error is not None, "missing error")
    R.check("全部失败不调用 main", main2.calls == 0, str(main2.calls))


def test_followups_plain_text_and_stream() -> None:
    print("[4] 多图追问复用；普通文本不污染；流式仍可用")
    router, vision, main = _make_router()
    router.handle(_request([URL_A, URL_B]))
    vision.calls.clear()
    followup = router.handle(_request(None, "继续比较刚才那两张图"))
    R.check("多图追问不重新识别", followup.error is None and vision.calls == [], str(vision.calls))
    R.check("多图追问复用两图上下文", "image-a" in _context(main) and "image-b" in _context(main), _context(main)[:300])
    plain = router.handle(_request(None, "你好"))
    R.check("普通文本不注入旧图", plain.error is None and "image-a" not in _context(main) and "image-b" not in _context(main), _context(main)[:300])

    stream_router, stream_vision, stream_main = _make_router()
    chunks = list(stream_router.handle_stream(_request([URL_A, URL_B], stream=True)))
    R.check("流式多图逐图识别", stream_vision.calls == [[HASH_A], [HASH_B]], str(stream_vision.calls))
    R.check("流式返回主模型内容", any(chunk.get("content") for chunk in chunks), str(chunks))
    R.check("流式主模型收到两图", "image-a" in _context(stream_main) and "image-b" in _context(stream_main), _context(stream_main)[:300])


def main() -> int:
    print("Agent Eyes — 多图片视觉上下文离线回归测试\n")
    test_two_new_images()
    test_mixed_and_all_cached()
    test_partial_and_total_failure()
    test_followups_plain_text_and_stream()
    return R.result()


if __name__ == "__main__":
    raise SystemExit(main())
