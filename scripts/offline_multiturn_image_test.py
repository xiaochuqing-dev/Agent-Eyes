"""Offline multi-turn image-routing regression tests for Agent Eyes.

Runs WITHOUT any network / real model / gateway. It verifies the multi-turn
stale-image fix (see agent_eyes_fix_stale_image_routing_multiturn.txt) and the
hash-dedupe fix (see agent_eyes_fix_image_hash_dedupe_routing.txt):

  Scenario 1:  single-turn image          -> vision called once
  Scenario 2:  turn-2 plain text          -> vision NOT called again, plain main
  Scenario 3:  turn-2 references prev img -> vision NOT called, reuse context
  Scenario 4:  re-upload same image       -> vision call hits cache (no re-burn)
  Scenario 5:  re-upload a new image      -> vision called, fresh context
  Scenario 6:  stream turn-2 plain text   -> no vision progress
  Scenario 7:  stream turn-2 reference    -> reuse progress, no vision call
  Scenario 8:  ZCode re-attaches OLD image to last user msg + plain text
              -> hash dedupe: NOT re-called, images stripped, no injection
  Scenario 9:  ZCode re-attaches OLD image + user references it
              -> reuse cached context, no vision call
  Scenario 10: stream variant of scenario 8
  Scenario 11: new image B after prior image A -> vision called for B only
  Scenario 12: multi-turn plain project chat after an image -> never re-calls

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
    resp2 = router.handle({"model": "agent-eyes-main-vision",
                           "messages": [_user_img_msg("下一步呢？", url)]})
    v2 = _vision_called(vh)

    # Cache hit means the vision PROVIDER is not called a second time, even
    # though the pipeline "ran" (it found the cached packet).
    R.check("vision provider只调用1次(缓存命中)", v2 == v1, f"t1={v1} t2={v2}")
    R.check("main被调用2次", _main_called(mh) == 2, f"实际 {_main_called(mh)}")
    R.check("当前轮缓存图仍计为有图", resp2.had_images is True)
    injected = [m for m in (mh["p"].last_messages or [])
                if isinstance(m, dict) and m.get("role") == "system"
                and "视觉上下文" in str(m.get("content", ""))]
    R.check("当前轮缓存图复用视觉上下文", len(injected) == 1, str(injected))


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
    R.check("compact纯文本无Agent Eyes进度", len(progress_chunks) == 0,
            f"出现 {len(progress_chunks)} 条: {progress_chunks}")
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


# ---------------------------------------------------------------------------
# Scenario 8 (hash-dedupe): ZCode re-attaches the OLD image to the last user
# message on a plain-text follow-up. The image now sits in BOTH history and
# the current turn. Hash dedupe must NOT re-call the vision model.
# ---------------------------------------------------------------------------
def test_scenario_8_zcode_reattaches_old_image_plain_text():
    print("[场景8] ZCode 把旧图重塞进最新 user 消息 + 普通文本：不重调 vision")
    router, vh, mh = _make_router(vision_text=_packet_json("一张截图"), main_text="主模型回答。")
    url = _img_url(_PNG_A)
    # Turn 1: real image upload
    router.handle({"model": "agent-eyes-main-vision",
                   "messages": [_user_img_msg("请描述这张图", url)]})
    v1 = _vision_called(vh)

    # Turn 2: ZCode re-attaches the SAME old image to the latest user message
    # even though the user only typed plain text. History also keeps the image.
    messages2 = [
        _user_img_msg("请描述这张图", url),
        _assistant_msg("主模型回答。"),
        {"role": "user", "content": [
            {"type": "text", "text": "你能帮我做什么？"},
            {"type": "image_url", "image_url": {"url": url}},
        ]},
    ]
    resp2 = router.handle({"model": "agent-eyes-main-vision", "messages": messages2})

    R.check("vision调用次数未增加", _vision_called(vh) == v1,
            f"t1={v1} t2={_vision_called(vh)}")
    R.check("main被调用(第2次)", _main_called(mh) == 2, f"实际 {_main_called(mh)}")
    R.check("无错误", resp2.error is None, str(resp2.error))
    R.check("当前轮附件命中缓存仍算有图", resp2.had_images is True)
    R.check("vision_used=False", resp2.vision_used is False)
    # Current-turn attachment presence wins over wording: reuse its exact hash.
    injected = [m for m in (mh["p"].last_messages or [])
                if isinstance(m, dict) and m.get("role") == "system"
                and "视觉上下文" in str(m.get("content", ""))]
    R.check("当前轮缓存图已注入精确视觉上下文", len(injected) == 1,
            f"注入了 {len(injected)} 条")
    # The re-attached stale image blocks must be stripped before the main call.
    sent_imgs = sum(
        1 for m in (mh["p"].last_messages or [])
        if isinstance(m, dict) and isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") in ("image_url", "image")
    )
    R.check("旧图片块已剥离", sent_imgs == 0, f"仍残留 {sent_imgs} 个图片块")


# ---------------------------------------------------------------------------
# Scenario 9 (hash-dedupe): ZCode re-attaches the OLD image AND the user
# references it -> reuse cached context (no vision call).
# ---------------------------------------------------------------------------
def test_scenario_9_zcode_reattaches_old_image_reference():
    print("[场景9] ZCode 把旧图重塞进最新 user 消息 + 引用旧图：复用缓存，不重调 vision")
    router, vh, mh = _make_router(vision_text=_packet_json("一张截图"), main_text="继续分析。")
    url = _img_url(_PNG_A)
    router.handle({"model": "agent-eyes-main-vision",
                   "messages": [_user_img_msg("请描述这张图", url)]})
    v1 = _vision_called(vh)

    messages2 = [
        _user_img_msg("请描述这张图", url),
        _assistant_msg("继续分析。"),
        {"role": "user", "content": [
            {"type": "text", "text": "继续分析这张图里还有什么"},
            {"type": "image_url", "image_url": {"url": url}},
        ]},
    ]
    resp2 = router.handle({"model": "agent-eyes-main-vision", "messages": messages2})

    R.check("vision调用次数未增加", _vision_called(vh) == v1,
            f"t1={v1} t2={_vision_called(vh)}")
    R.check("main被调用(第2次)", _main_called(mh) == 2, f"实际 {_main_called(mh)}")
    R.check("无错误", resp2.error is None, str(resp2.error))
    R.check("had_images=True", resp2.had_images is True)
    R.check("vision_used=False", resp2.vision_used is False)
    injected = [m for m in (mh["p"].last_messages or [])
                if isinstance(m, dict) and m.get("role") == "system"
                and "视觉上下文" in str(m.get("content", ""))]
    R.check("复用了旧视觉上下文", len(injected) == 1, f"注入了 {len(injected)} 条")


# ---------------------------------------------------------------------------
# Scenario 10 (hash-dedupe, streaming): ZCode re-attaches old image + plain
# text -> cached-current-image progress, vision not called.
# ---------------------------------------------------------------------------
def test_scenario_10_stream_zcode_reattaches_old_image():
    print("[场景10] 流式：ZCode 重塞旧图 + 普通文本：复用缓存，不调 vision")
    router, vh, mh = _make_router(vision_text=_packet_json("一张截图"), main_text="流式主模型回答。")
    url = _img_url(_PNG_A)
    list(router.handle_stream({"model": "agent-eyes-main-vision", "stream": True,
                               "messages": [_user_img_msg("请描述这张图", url)]}))
    v1 = _vision_called(vh)

    messages2 = [
        _user_img_msg("请描述这张图", url),
        _assistant_msg("流式主模型回答。"),
        {"role": "user", "content": [
            {"type": "text", "text": "下一步呢"},
            {"type": "image_url", "image_url": {"url": url}},
        ]},
    ]
    chunks = list(router.handle_stream(
        {"model": "agent-eyes-main-vision", "stream": True, "messages": messages2}))

    R.check("vision调用次数未增加", _vision_called(vh) == v1,
            f"t1={v1} t2={_vision_called(vh)}")
    reuse_progress = [c for c in chunks if "progress" in c
                      and "复用当前图片" in c.get("progress", "")]
    R.check("有当前图片缓存复用提示", len(reuse_progress) == 1,
            f"出现 {len(reuse_progress)} 条: {reuse_progress}")
    R.check("有内容输出", any("content" in c for c in chunks))


# ---------------------------------------------------------------------------
# Scenario 11 (hash-dedupe): upload a NEW image after a prior one -> vision
# called again for the new hash only.
# ---------------------------------------------------------------------------
def test_scenario_11_new_image_after_prior():
    print("[场景11] 先发图A，再发新图B(且B重塞进最新消息)：只对新图调一次 vision")
    router, vh, mh = _make_router(vision_text=_packet_json("另一张截图"), main_text="新图分析。")
    url_a = _img_url(_PNG_A)
    url_b = _img_url(_PNG_B)
    router.handle({"model": "agent-eyes-main-vision",
                   "messages": [_user_img_msg("第一张图", url_a)]})
    v1 = _vision_called(vh)

    # Turn 2: a genuinely new image B (ZCode may also still carry A in history).
    messages2 = [
        _user_img_msg("第一张图", url_a),
        _assistant_msg("新图分析。"),
        _user_img_msg("第二张图", url_b),
    ]
    resp2 = router.handle({"model": "agent-eyes-main-vision", "messages": messages2})
    v2 = _vision_called(vh)

    R.check("vision对新图再调一次", v2 == v1 + 1, f"t1={v1} t2={v2}")
    R.check("无错误", resp2.error is None, str(resp2.error))
    R.check("had_images=True", resp2.had_images is True)
    R.check("vision_used=True", resp2.vision_used is True)


# ---------------------------------------------------------------------------
# Scenario 12 (hash-dedupe): multi-turn plain-text project chat after an image
# never re-triggers vision and never injects old context.
# ---------------------------------------------------------------------------
def test_scenario_12_multiturn_plain_project_chat():
    print("[场景12] 发图后连续多轮纯文本项目聊天：全程不调 vision，不注入旧上下文")
    router, vh, mh = _make_router(vision_text=_packet_json("一张截图"), main_text="主模型回答。")
    url = _img_url(_PNG_A)
    messages = [_user_img_msg("请描述这张图", url)]
    router.handle({"model": "agent-eyes-main-vision", "messages": messages})
    v1 = _vision_called(vh)

    followups = ["下一步怎么做？", "你能帮我写代码吗？", "帮我总结一下。"]
    for i, q in enumerate(followups, start=2):
        messages = messages + [
            _assistant_msg("主模型回答。"),
            _user_text_msg(q),
        ]
        resp = router.handle({"model": "agent-eyes-main-vision", "messages": messages})
        R.check(f"第{i}轮vision未再调用", _vision_called(vh) == v1,
                f"v1={v1} now={_vision_called(vh)}")
        R.check(f"第{i}轮had_images=False", resp.had_images is False)
        R.check(f"第{i}轮vision_used=False", resp.vision_used is False)
        injected = [m for m in (mh["p"].last_messages or [])
                    if isinstance(m, dict) and m.get("role") == "system"
                    and "视觉上下文" in str(m.get("content", ""))]
        R.check(f"第{i}轮未注入旧视觉上下文", len(injected) == 0, f"注入了 {len(injected)} 条")


def test_scenario_13_cached_hash_attachment_reference():
    print("[场景13] 当前轮以image_hash引用缓存图：精确复用，不重调vision")
    router, vh, mh = _make_router(vision_text=_packet_json("一张截图"), main_text="缓存图回答。")
    router.handle({
        "model": "agent-eyes-main-vision",
        "messages": [_user_img_msg("请描述这张图", _img_url(_PNG_A))],
    })
    vision_calls = _vision_called(vh)
    image_hash = router.pipeline.last_image_hashes[0]

    response = router.handle({
        "model": "agent-eyes-main-vision",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "再说一次"},
                {"type": "image", "image_hash": image_hash},
            ],
        }],
    })
    R.check("hash引用未重调vision", _vision_called(vh) == vision_calls)
    R.check("hash引用仍调用主模型", _main_called(mh) == 2, str(_main_called(mh)))
    R.check("hash引用无错误", response.error is None, str(response.error))
    R.check("hash引用仍计为有图", response.had_images is True)
    injected = [m for m in (mh["p"].last_messages or [])
                if isinstance(m, dict) and m.get("role") == "system"
                and "视觉上下文" in str(m.get("content", ""))]
    R.check("hash引用复用精确上下文", len(injected) == 1, str(injected))


def test_scenario_14_current_image_cache_binding_missing():
    print("[场景14] 当前轮缓存图绑定缺失：明确报错，不降级纯文本")
    router, vh, mh = _make_router(vision_text=_packet_json("一张截图"), main_text="回答。")
    url = _img_url(_PNG_A)
    router.handle({
        "model": "agent-eyes-main-vision",
        "messages": [_user_img_msg("请描述这张图", url)],
    })
    main_calls = _main_called(mh)
    router.pipeline.context_by_hash.clear()

    response = router.handle({
        "model": "agent-eyes-main-vision",
        "messages": [_user_img_msg("再说一次", url)],
    })
    R.check("缓存绑定缺失返回image_error", response.error_kind == "image_error")
    R.check("缓存绑定缺失错误清晰", "缓存视觉上下文缺失" in (response.error or ""), response.error or "")
    R.check("缓存绑定缺失不调用主模型", _main_called(mh) == main_calls)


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
    print()
    test_scenario_8_zcode_reattaches_old_image_plain_text()
    print()
    test_scenario_9_zcode_reattaches_old_image_reference()
    print()
    test_scenario_10_stream_zcode_reattaches_old_image()
    print()
    test_scenario_11_new_image_after_prior()
    print()
    test_scenario_12_multiturn_plain_project_chat()
    print()
    test_scenario_13_cached_hash_attachment_reference()
    print()
    test_scenario_14_current_image_cache_binding_missing()
    # cleanup temp log
    p = Path(__file__).resolve().parent / "_offline_multiturn_usage.jsonl"
    if p.exists():
        p.unlink()
    return R.summary()


if __name__ == "__main__":
    sys.exit(main())
