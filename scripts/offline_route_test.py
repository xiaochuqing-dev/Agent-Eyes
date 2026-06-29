"""Offline dual-route regression tests for Agent Eyes.

Runs WITHOUT any network / real model / gateway. It verifies the explicit
routing (vision_direct vs vision_to_main) using FAKE providers that record
which provider was called, and asserts the routing rules from the dual-route
spec:

  1. model=agent-eyes-vision-direct  -> vision called, main NEVER called
  2. model=agent-eyes-main-vision    -> vision + B-layer + main called
  3. direct + no image (pure text)   -> vision called, main NOT called
  4. main + no image (pure text)     -> main called, vision NOT called
  5. direct + long output            -> not rejected, no JSON parse, no main
  6. context + long visual output    -> not business-rejected; parse/partial

Run:
    python scripts/offline_route_test.py
or via scripts/run-offline-vision-tests.bat (runs both parser + route tests).
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from agent_eyes.config.settings import Settings, ProviderConfig, NET_DIRECT  # noqa: E402
from agent_eyes.core.router import Router  # noqa: E402
from agent_eyes.logs.usage_logger import UsageLogger  # noqa: E402
from agent_eyes.core.cost import CostTracker  # noqa: E402
from agent_eyes.providers import main_provider as mp_mod  # noqa: E402
from agent_eyes.providers import vision_provider as vp_mod  # noqa: E402
from agent_eyes.providers.base import ProviderCallResult, ProviderError  # noqa: E402
import agent_eyes.core.router as router_mod  # noqa: E402
import agent_eyes.core.vision_pipeline as pipeline_mod  # noqa: E402


# ---------------------------------------------------------------------------
# Reporter (same minimal harness as the parser test).
# ---------------------------------------------------------------------------
class Reporter:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        if cond:
            self.passed += 1
            print(f"  [PASS] {name}")
        else:
            self.failed += 1
            self.failures.append(name + (f" — {detail}" if detail else ""))
            print(f"  [FAIL] {name} — {detail}")

    def summary(self) -> int:
        total = self.passed + self.failed
        print()
        print("=" * 60)
        print(f"  通过 {self.passed}/{total}  失败 {self.failed}/{total}")
        if self.failures:
            print("  失败项:")
            for f in self.failures:
                print(f"    - {f}")
        print("=" * 60)
        return 0 if self.failed == 0 else 1


R = Reporter()


# ---------------------------------------------------------------------------
# Fake providers that RECORD what was called.
# ---------------------------------------------------------------------------
class RecordingVision(vp_mod.VisionProvider):
    def __init__(self, prov_cfg, *, response_text="{}"):
        super().__init__(prov_cfg)
        self.response_text = response_text
        self.called = 0
        self.last_system_prompt = ""
        self.last_user_text = ""

    def generate_context(self, system_prompt, user_text, images, binding):
        self.called += 1
        self.last_system_prompt = system_prompt
        self.last_user_text = user_text
        return ProviderCallResult(
            content=self.response_text,
            reasoning=None,
            usage={"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
            finish_reason="stop",
        )

    def stream(self, messages, **kw):
        self.called += 1
        self.last_system_prompt = messages[0].get("content", "") if messages else ""
        yield {"content": self.response_text}
        yield {"finish_reason": "stop", "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}}


class RecordingMain(mp_mod.MainProvider):
    def __init__(self, prov_cfg, *, response_text="main answer"):
        super().__init__(prov_cfg)
        self.response_text = response_text
        self.called = 0

    def forward(self, messages, **kw):
        self.called += 1
        return ProviderCallResult(
            content=self.response_text,
            reasoning="rt",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            finish_reason="stop",
        )

    def forward_stream(self, messages, **kw):
        self.called += 1
        yield {"content": self.response_text}
        yield {"finish_reason": "stop", "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def _make_router(vision_text: str = "{}", main_text: str = "main answer"):
    """Build a Router wired with recording fakes."""
    s = Settings()
    s.vision = ProviderConfig(provider="minimax", api_key="k", base_url="https://x/v1", model="MiniMax-M3", net_mode=NET_DIRECT)
    s.main = ProviderConfig(provider="deepseek", api_key="k", base_url="https://x", model="deepseek-chat", net_mode=NET_DIRECT)
    s.vision_level = "standard"
    s.log_mode = "debug"

    fake_vision_holder: dict = {}
    fake_main_holder: dict = {}

    def make_vision(prov):
        fake_vision_holder["p"] = RecordingVision(prov, response_text=vision_text)
        return fake_vision_holder["p"]

    def make_main(prov):
        fake_main_holder["p"] = RecordingMain(prov, response_text=main_text)
        return fake_main_holder["p"]

    # Patch the factories in BOTH namespaces:
    #  - router_mod.make_vision_provider  -> used by the DIRECT route
    #  - pipeline_mod.make_vision_provider -> used by the TO_MAIN route (B-layer)
    #  - router_mod.make_main_provider     -> used by the TO_MAIN route
    router_mod.make_vision_provider = make_vision
    pipeline_mod.make_vision_provider = make_vision
    router_mod.make_main_provider = make_main

    logger = UsageLogger(s, path=Path(__file__).resolve().parent / "_offline_route_usage.jsonl")
    cost = CostTracker(s)
    router = Router(s, cost, logger)
    return router, fake_vision_holder, fake_main_holder


def _main_called(mh):
    """Number of times main provider was called (0 if never instantiated)."""
    p = mh.get("p")
    return p.called if p is not None else 0


def _vision_called(vh):
    p = vh.get("p")
    return p.called if p is not None else 0




def _png_data_url() -> str:
    png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M8AAAMBAQDJ/pLvAAAAAElFTkSuQmCC")
    return "data:image/png;base64," + base64.b64encode(png).decode()


# ---------------------------------------------------------------------------
# 1. direct route: vision called, main NEVER called, direct prompt used
# ---------------------------------------------------------------------------
def test_direct_with_image():
    print("[1] direct + 图片：只调 vision，不调 main，用 direct prompt")
    # Give vision a plain-text (non-JSON) answer — direct mode must NOT parse it.
    router, vh, mh = _make_router(vision_text="这是一张配置界面截图，有启动按钮。")
    img = [{"type": "image_url", "image_url": {"url": _png_data_url()}}]
    req = {"model": "agent-eyes-vision-direct",
           "messages": [{"role": "user", "content": [{"type": "text", "text": "描述这张图"}] + img}]}
    resp = router.handle(req)
    R.check("vision被调用", _vision_called(vh) == 1)
    R.check("main绝不被调用", _main_called(mh) == 0)
    R.check("用direct prompt", "视觉直返模型" in (vh["p"].last_system_prompt if vh.get("p") else ""), (vh["p"].last_system_prompt if vh.get("p") else "")[:20])
    R.check("直接返回vision内容", resp.content == "这是一张配置界面截图，有启动按钮。")
    R.check("response_mode=direct", resp.response_mode == "vision_direct")
    R.check("无错误", resp.error is None)


# ---------------------------------------------------------------------------
# 2. main route: vision + B-layer + main called, context prompt used
# ---------------------------------------------------------------------------
def test_main_with_image():
    print("[2] main + 图片：vision + B层 + main，用 context prompt")
    pkt = json.dumps({
        "visual_summary": "一张截图", "visible_evidence": ["按钮"], "readable_text": ["启动"],
        "spatial_or_structural_context": [], "task_relevant_observations": [],
        "uncertain_parts": [], "handoff_to_main_model": [],
    }, ensure_ascii=False)
    router, vh, mh = _make_router(vision_text=pkt, main_text="根据截图，已分析完毕。")
    img = [{"type": "image_url", "image_url": {"url": _png_data_url()}}]
    req = {"model": "agent-eyes-main-vision",
           "messages": [{"role": "user", "content": [{"type": "text", "text": "分析这张图"}] + img}]}
    resp = router.handle(req)
    R.check("vision被调用", _vision_called(vh) == 1)
    R.check("main被调用", _main_called(mh) == 1)
    R.check("用context prompt", "视觉上下文生成器" in (vh["p"].last_system_prompt if vh.get("p") else ""))
    R.check("返回main内容", resp.content == "根据截图，已分析完毕。")
    R.check("response_mode=to_main", resp.response_mode == "vision_to_main")


# ---------------------------------------------------------------------------
# 3. direct + no image (pure text): vision called, main NOT called
# ---------------------------------------------------------------------------
def test_direct_no_image():
    print("[3] direct + 纯文本：调 vision 文本回答，不调 main，不假装有图")
    router, vh, mh = _make_router(vision_text="直接回答：你好。")
    req = {"model": "agent-eyes-vision-direct",
           "messages": [{"role": "user", "content": "你好"}]}
    resp = router.handle(req)
    R.check("vision被调用", _vision_called(vh) == 1)
    R.check("main不被调用", _main_called(mh) == 0)
    R.check("返回vision内容", resp.content == "直接回答：你好。")


# ---------------------------------------------------------------------------
# 4. main + no image (pure text): main called, vision NOT called
# ---------------------------------------------------------------------------
def test_main_no_image():
    print("[4] main + 纯文本：走主模型，不调 vision")
    router, vh, mh = _make_router(main_text="主模型直接回答。")
    req = {"model": "agent-eyes-main-vision",
           "messages": [{"role": "user", "content": "你好"}]}
    resp = router.handle(req)
    R.check("vision不被调用", _vision_called(vh) == 0)
    R.check("main被调用", _main_called(mh) == 1)
    R.check("返回main内容", resp.content == "主模型直接回答。")


# ---------------------------------------------------------------------------
# 5. direct + long output: not rejected, no JSON parse, no main
# ---------------------------------------------------------------------------
def test_direct_long_output():
    print("[5] direct + 长文本：不因长度失败，不做JSON解析，不调main")
    long_text = "这是逐字转写。" * 200  # very long
    router, vh, mh = _make_router(vision_text=long_text)
    img = [{"type": "image_url", "image_url": {"url": _png_data_url()}}]
    req = {"model": "agent-eyes-vision-direct",
           "messages": [{"role": "user", "content": [{"type": "text", "text": "完整OCR"}] + img}]}
    resp = router.handle(req)
    R.check("不因长度失败", resp.error is None, str(resp.error))
    R.check("main不被调用", _main_called(mh) == 0)
    R.check("长内容完整返回", resp.content == long_text)
    R.check("未做JSON解析(原样返回)", resp.content.startswith("这是逐字转写。"))


# ---------------------------------------------------------------------------
# 6. context + long visual output: not business-rejected; parse/partial works
# ---------------------------------------------------------------------------
def test_context_long_output():
    print("[6] context + 长视觉输出：不因业务长度丢弃；能解析则解析")
    # A long but valid JSON packet — must parse and be used, not rejected.
    many_items = [{"visible_evidence": f"证据{i}"} for i in range(50)]
    long_pkt = json.dumps({
        "visual_summary": "信息量很大的图",
        "visible_evidence": [f"证据{i}" for i in range(50)],
        "readable_text": [f"文字{i}" for i in range(50)],
        "spatial_or_structural_context": [],
        "task_relevant_observations": [],
        "uncertain_parts": [],
        "handoff_to_main_model": ["关注证据"],
    }, ensure_ascii=False)
    router, vh, mh = _make_router(vision_text=long_pkt, main_text="已基于长上下文分析。")
    img = [{"type": "image_url", "image_url": {"url": _png_data_url()}}]
    req = {"model": "agent-eyes-main-vision",
           "messages": [{"role": "user", "content": [{"type": "text", "text": "完整分析"}] + img}]}
    resp = router.handle(req)
    R.check("不因长度丢弃", resp.error is None, str(resp.error))
    R.check("vision被调用", _vision_called(vh) == 1)
    R.check("main被调用", _main_called(mh) == 1)
    R.check("长上下文注入主模型", "已基于长上下文分析。" in resp.content)

    # 6b: truncated long output -> partial, not business-rejected
    router2, vh2, mh2 = _make_router(
        vision_text='{"visual_summary":"长图截断","visible_evidence":["a","b","c',
        main_text="partial ok",
    )
    req2 = {"model": "agent-eyes-main-vision",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "分析"}] + img}]}
    resp2 = router2.handle(req2)
    R.check("截断长输出走partial不丢弃", resp2.error is None, str(resp2.error))
    R.check("partial后仍调main", _main_called(mh2) == 1)


# ---------------------------------------------------------------------------
# 7. streaming direct: main never called
# ---------------------------------------------------------------------------
def test_direct_stream():
    print("[7] direct 流式：vision被调用，main不被调用")
    router, vh, mh = _make_router(vision_text="流式直返内容")
    req = {"model": "agent-eyes-vision-direct", "stream": True,
           "messages": [{"role": "user", "content": "你好"}]}
    chunks = list(router.handle_stream(req))
    R.check("vision被调用", _vision_called(vh) == 1)
    R.check("main不被调用", _main_called(mh) == 0)
    R.check("有内容chunk", any("content" in c for c in chunks))


def main() -> int:
    print("Agent Eyes — 离线双路由测试 (不调用任何真实 API)")
    print()
    test_direct_with_image()
    print()
    test_main_with_image()
    print()
    test_direct_no_image()
    print()
    test_main_no_image()
    print()
    test_direct_long_output()
    print()
    test_context_long_output()
    print()
    test_direct_stream()
    # cleanup temp log
    p = Path(__file__).resolve().parent / "_offline_route_usage.jsonl"
    if p.exists():
        p.unlink()
    return R.summary()


if __name__ == "__main__":
    sys.exit(main())
