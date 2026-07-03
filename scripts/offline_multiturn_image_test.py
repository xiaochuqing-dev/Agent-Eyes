"""Offline multi-turn image-routing regression tests for Agent Eyes.

Runs WITHOUT any network / real model / gateway. It verifies the multi-turn
stale-image fix (see agent_eyes_fix_stale_image_routing_multiturn.txt):

  Scenario 1: single-turn image          -> vision called once
  Scenario 2: turn-2 plain text          -> vision NOT called again, plain main
  Scenario 3: turn-2 references prev img -> vision NOT called, reuse context
  Scenario 4: re-upload same image       -> vision call hits cache (no re-burn)
  Scenario 5: re-upload a new image      -> vision called, fresh context

Run:
    python scripts/offline_multiturn_image_test.py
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
from agent_eyes.providers.base import ProviderCallResult  # noqa: E402
import agent_eyes.core.router as router_mod  # noqa: E402
import agent_eyes.core.vision_pipeline as pipeline_mod  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal reporter (same style as the other offline tests).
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


class RecordingMain(mp_mod.MainProvider):
    def __init__(self, prov_cfg, *, response_text="main answer"):
        super().__init__(prov_cfg)
        self.response_text = response_text
        self.called = 0
        self.last_messages = None

    def forward(self, messages, **kw):
        self.called += 1
        self.last_messages = messages
        return ProviderCallResult(
            content=self.response_text,
            reasoning="rt",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            finish_reason="stop",
        )

    def forward_stream(self, messages, **kw):
        self.called += 1
        self.last_messages = messages
        yield {"content": self.response_text}
        yield {"finish_reason": "stop", "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def _make_router(vision_text: str = "{}", main_text: str = "main answer"):
    """Build a Router wired with recording fakes. Cache is ENABLED.

    The factories cache a SINGLE fake instance per router so that call counts
    accumulate across multiple ``router.handle()`` calls within the same
    multi-turn scenario (the real Router rebuilds a provider each call, but the
    fakes only need to persist their counters).
    """
    s = Settings()
    s.vision = ProviderConfig(provider="minimax", api_key="k", base_url="https://x/v1", model="MiniMax-M3", net_mode=NET_DIRECT)
    s.main = ProviderConfig(provider="deepseek", api_key="k", base_url="https://x", model="deepseek-chat", net_mode=NET_DIRECT)
    s.vision_level = "standard"
    s.log_mode = "debug"
    s.cache_enabled = True  # ensure cache reuse path is exercisable

    fake_vision_holder: dict = {}
    fake_main_holder: dict = {}

    def make_vision(prov):
        if "p" not in fake_vision_holder:
            fake_vision_holder["p"] = RecordingVision(prov, response_text=vision_text)
        return fake_vision_holder["p"]

    def make_main(prov):
        if "p" not in fake_main_holder:
            fake_main_holder["p"] = RecordingMain(prov, response_text=main_text)
        return fake_main_holder["p"]

    router_mod.make_vision_provider = make_vision
    pipeline_mod.make_vision_provider = make_vision
    router_mod.make_main_provider = make_main

    logger = UsageLogger(s, path=Path(__file__).resolve().parent / "_offline_multiturn_usage.jsonl")
    cost = CostTracker(s)
    router = Router(s, cost, logger)
    return router, fake_vision_holder, fake_main_holder


def _vision_called(vh):
    p = vh.get("p")
    return p.called if p is not None else 0


def _main_called(mh):
    p = mh.get("p")
    return p.called if p is not None else 0


# Two distinct tiny PNGs (1x1) so we can tell "same image" from "new image".
_PNG_A = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M8AAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)
_PNG_B = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8z8BQCC0AAZ+ZpRMAAAAASUVORK5CYII="
)


def _img_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


def _packet_json(summary: str = "一张截图") -> str:
    return json.dumps({
        "visual_summary": summary,
        "visible_evidence": ["按钮"],
        "readable_text": ["启动"],
        "spatial_or_structural_context": [],
        "task_relevant_observations": [],
        "uncertain_parts": [],
        "handoff_to_main_model": [],
    }, ensure_ascii=False)


def _user_text_msg(text: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _user_img_msg(text: str, url: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": text},
                                        {"type": "image_url", "image_url": {"url": url}}]}


def _assistant_msg(text: str) -> dict:
    return {"role": "assistant", "content": text}


# ---------------------------------------------------------------------------
# Scenario 1: single-turn image -> vision called once
# ---------------------------------------------------------------------------
def test_scenario_1_single_turn_image():
    print("[场景1] 单轮发图：vision 调用 1 次，正常生成视觉上下文")
    router, vh, mh = _make_router(vision_text=_packet_json("一张截图"), main_text="已分析完毕。")
    req = {"model": "agent-eyes-main-vision",
           "messages": [_user_img_msg("请描述这张图", _img_url(_PNG_A))]}
    resp = router.handle(req)
    R.check("vision被调用1次", _vision_called(vh) == 1, f"实际 {_vision_called(vh)}")
    R.check("main被调用1次", _main_called(mh) == 1, f"实际 {_main_called(mh)}")
    R.check("无错误", resp.error is None, str(resp.error))
    R.check("返回main内容", resp.content == "已分析完毕。")
    R.check("vision_used=True", resp.vision_used is True)
    R.check("had_images=True", resp.had_images is True)


# ---------------------------------------------------------------------------
# Scenario 2: turn-2 plain text (no image ref) -> vision NOT called again
# ---------------------------------------------------------------------------
def test_scenario_2_plain_text_followup():
    print("[场景2] 第二轮普通纯文本追问：不再调 vision，走纯文本主模型")
    router, vh, mh = _make_router(vision_text=_packet_json("一张截图"), main_text="主模型回答。")
    # Turn 1: image
    messages = [_user_img_msg("请描述这张图", _img_url(_PNG_A))]
    router.handle({"model": "agent-eyes-main-vision", "messages": messages})
    v1 = _vision_called(vh)

    # Turn 2: plain text, no reference to the image. History includes the image.
    messages2 = list(messages) + [
        _assistant_msg("主模型回答。"),
        _user_text_msg("你能帮我做什么？"),
    ]
    resp2 = router.handle({"model": "agent-eyes-main-vision", "messages": messages2})

    R.check("vision调用次数未增加", _vision_called(vh) == v1, f"t1={v1} t2={_vision_called(vh)}")
    R.check("main被调用(第2次)", _main_called(mh) == 2, f"实际 {_main_called(mh)}")
    R.check("无错误", resp2.error is None, str(resp2.error))
    R.check("had_images=False", resp2.had_images is False)
    R.check("vision_used=False", resp2.vision_used is False)
    # Plain-text follow-up must NOT inject any old visual context system message.
    injected = [m for m in (mh["p"].last_messages or [])
                if isinstance(m, dict) and m.get("role") == "system"
                and "视觉上下文" in str(m.get("content", ""))]
    R.check("未注入旧视觉上下文", len(injected) == 0, f"注入了 {len(injected)} 条")


# ---------------------------------------------------------------------------
# Scenario 3: turn-2 references previous image -> reuse context, no vision call
# ---------------------------------------------------------------------------
def test_scenario_3_reference_previous_image():
    print("[场景3] 第二轮明确引用上一张图：不调 vision，复用旧视觉上下文")
    router, vh, mh = _make_router(vision_text=_packet_json("一张截图"), main_text="基于旧图继续分析。")
    # Turn 1: image
    messages = [_user_img_msg("请描述这张图", _img_url(_PNG_A))]
    router.handle({"model": "agent-eyes-main-vision", "messages": messages})
    v1 = _vision_called(vh)

    # Turn 2: text that explicitly references the previous image.
    messages2 = list(messages) + [
        _assistant_msg("基于旧图继续分析。"),
        _user_text_msg("继续分析这张图里还有什么"),
    ]
    resp2 = router.handle({"model": "agent-eyes-main-vision", "messages": messages2})

    R.check("vision调用次数未增加", _vision_called(vh) == v1, f"t1={v1} t2={_vision_called(vh)}")
    R.check("main被调用(第2次)", _main_called(mh) == 2, f"实际 {_main_called(mh)}")
    R.check("无错误", resp2.error is None, str(resp2.error))
    R.check("had_images=False", resp2.had_images is False)
    R.check("vision_used=False", resp2.vision_used is False)
    # Reuse path: a visual-context system message IS injected (from cache).
    injected = [m for m in (mh["p"].last_messages or [])
                if isinstance(m, dict) and m.get("role") == "system"
                and "视觉上下文" in str(m.get("content", ""))]
    R.check("复用了旧视觉上下文", len(injected) == 1, f"注入了 {len(injected)} 条")


# ---------------------------------------------------------------------------
# Scenario 4: re-upload the SAME image -> cache hit, vision provider NOT called
# ---------------------------------------------------------------------------
def test_scenario_4_reupload_same_image():
    print("[场景4] 重新上传同一张图：命中缓存，不重复烧视觉 token")
    router, vh, mh = _make_router(vision_text=_packet_json("一张截图"), main_text="再次分析。")
    url = _img_url(_PNG_A)
    # Turn 1
    router.handle({"model": "agent-eyes-main-vision",
                   "messages": [_user_img_msg("请描述这张图", url)]})
    v1 = _vision_called(vh)

    # Turn 2: re-upload the SAME image bytes (same data URL -> same hash).
    router.handle({"model": "agent-eyes-main-vision",
                   "messages": [_user_img_msg("再看一次这张图", url)]})
    v2 = _vision_called(vh)

    # Cache hit means the vision PROVIDER is not called a second time, even
    # though the pipeline "ran" (it found the cached packet).
    R.check("vision provider只调用1次(缓存命中)", v2 == v1, f"t1={v1} t2={v2}")
    R.check("main被调用2次", _main_called(mh) == 2, f"实际 {_main_called(mh)}")


# ---------------------------------------------------------------------------
# Scenario 5: re-upload a NEW image -> vision called, fresh context
# ---------------------------------------------------------------------------
def test_scenario_5_reupload_new_image():
    print("[场景5] 重新上传新图片：识别为新图，调用视觉模型，生成新上下文")
    router, vh, mh = _make_router(vision_text=_packet_json("另一张截图"), main_text="新图分析。")
    # Turn 1: image A
    router.handle({"model": "agent-eyes-main-vision",
                   "messages": [_user_img_msg("第一张图", _img_url(_PNG_A))]})
    v1 = _vision_called(vh)

    # Turn 2: a DIFFERENT image B (different bytes -> different hash).
    resp2 = router.handle({"model": "agent-eyes-main-vision",
                           "messages": [_user_img_msg("第二张图", _img_url(_PNG_B))]})
    v2 = _vision_called(vh)

    R.check("vision被再次调用(新图)", v2 == v1 + 1, f"t1={v1} t2={v2}")
    R.check("无错误", resp2.error is None, str(resp2.error))
    R.check("had_images=True", resp2.had_images is True)
    R.check("vision_used=True", resp2.vision_used is True)


# ---------------------------------------------------------------------------
# Scenario 6 (streaming): plain-text follow-up must emit NO vision progress
# ---------------------------------------------------------------------------
def test_scenario_6_stream_plain_text_no_vision_progress():
    print("[场景6] 流式第二轮普通纯文本：无视觉阶段进度提示")
    router, vh, mh = _make_router(vision_text=_packet_json("一张截图"), main_text="流式主模型回答。")
    messages = [_user_img_msg("请描述这张图", _img_url(_PNG_A))]
    list(router.handle_stream({"model": "agent-eyes-main-vision", "stream": True, "messages": messages}))
    v1 = _vision_called(vh)

    messages2 = list(messages) + [
        _assistant_msg("流式主模型回答。"),
        _user_text_msg("下一步呢"),
    ]
    chunks = list(router.handle_stream(
        {"model": "agent-eyes-main-vision", "stream": True, "messages": messages2}))

    R.check("vision调用次数未增加", _vision_called(vh) == v1, f"t1={v1} t2={_vision_called(vh)}")
    progress_chunks = [c for c in chunks if "progress" in c]
    vision_progress = [c for c in progress_chunks if "Agent Eyes" in c.get("progress", "")]
    R.check("无视觉阶段进度提示", len(vision_progress) == 0,
            f"出现 {len(vision_progress)} 条: {vision_progress}")
    R.check("有内容输出", any("content" in c for c in chunks))


# ---------------------------------------------------------------------------
# Scenario 7 (streaming): reference previous image emits reuse progress
# ---------------------------------------------------------------------------
def test_scenario_7_stream_reference_reuse_progress():
    print("[场景7] 流式第二轮引用上一张图：复用提示，不调 vision")
    router, vh, mh = _make_router(vision_text=_packet_json("一张截图"), main_text="流式继续分析。")
    messages = [_user_img_msg("请描述这张图", _img_url(_PNG_A))]
    list(router.handle_stream({"model": "agent-eyes-main-vision", "stream": True, "messages": messages}))
    v1 = _vision_called(vh)

    messages2 = list(messages) + [
        _assistant_msg("流式继续分析。"),
        _user_text_msg("上一张图里还有什么"),
    ]
    chunks = list(router.handle_stream(
        {"model": "agent-eyes-main-vision", "stream": True, "messages": messages2}))

    R.check("vision调用次数未增加", _vision_called(vh) == v1, f"t1={v1} t2={_vision_called(vh)}")
    reuse_progress = [c for c in chunks if "progress" in c
                      and "复用" in c.get("progress", "")]
    R.check("有复用进度提示", len(reuse_progress) == 1,
            f"出现 {len(reuse_progress)} 条")


def main() -> int:
    print("Agent Eyes — 离线多轮图片路由测试 (不调用任何真实 API)")
    print()
    test_scenario_1_single_turn_image()
    print()
    test_scenario_2_plain_text_followup()
    print()
    test_scenario_3_reference_previous_image()
    print()
    test_scenario_4_reupload_same_image()
    print()
    test_scenario_5_reupload_new_image()
    print()
    test_scenario_6_stream_plain_text_no_vision_progress()
    print()
    test_scenario_7_stream_reference_reuse_progress()
    # cleanup temp log
    p = Path(__file__).resolve().parent / "_offline_multiturn_usage.jsonl"
    if p.exists():
        p.unlink()
    return R.summary()


if __name__ == "__main__":
    sys.exit(main())
