"""Offline phase-1 regression tests: visual context binding + pseudo tool-call guard.

Runs WITHOUT any network / real model / gateway. Verifies the two phase-1
safety fixes (see agent_eyes_phase1_context_binding_toolcall_guard.txt):

  Context safety (visual context must be bound to a concrete image hash):
    1. new image            -> vision called, context bound to that hash
    2. two different images -> turn-2 uses ONLY image-B's context (no A leak)
    3. image resolve fails  -> FAIL CLOSED: safety error, never reuse old ctx
    4. plain-text follow-up -> no vision call, no old-context injection
    5. reference prev image -> reuse cached context (no vision re-call)
    6. reference prev image but cache missing -> fail closed (no substitution)

  Pseudo tool-call guard:
    7. non-stream: <tool_call> output -> blocked, notice returned
    8. stream: <tool_call> output -> blocked, notice emitted, raw suppressed
    9. clean prose mentioning "WebSearch"/"bash" -> NOT blocked (no false pos.)

Plus tool-field handling:
   10. request carries tools/tool_choice -> FORWARDED to main (default mode
       preserves real tool capability); stripped only in disabled mode

Run:
    python scripts/offline_context_binding_toolcall_test.py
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
# Fake providers that RECORD what was called and what messages they received.
# ---------------------------------------------------------------------------
class RecordingVision(vp_mod.VisionProvider):
    """Vision provider returning a packet whose visual_summary echoes the hash.

    Each call records the resolved image hashes it was called with, so the
    cross-image-pollution assertions can check WHICH image's context was used.
    """
    def __init__(self, prov_cfg):
        super().__init__(prov_cfg)
        self.called = 0
        self.last_hashes: list[str] = []
        self.last_system_prompt = ""
        self.last_user_text = ""

    def generate_context(self, system_prompt, user_text, images, binding):
        self.called += 1
        self.last_system_prompt = system_prompt
        self.last_user_text = user_text
        # Echo the image hashes into the summary so we can tell A's context
        # from B's context by inspecting what the main model received.
        hs = [r.sha256[:8] for r in images]
        self.last_hashes = [r.sha256 for r in images]
        packet = {
            "visual_summary": f"截图证据 hashes={hs}",
            "visible_evidence": ["按钮"],
            "readable_text": ["启动"],
            "spatial_or_structural_context": [],
            "task_relevant_observations": [],
            "uncertain_parts": [],
            "handoff_to_main_model": [],
        }
        return ProviderCallResult(
            content=json.dumps(packet, ensure_ascii=False),
            reasoning=None,
            usage={"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
            finish_reason="stop",
        )

    def stream(self, messages, **kw):
        self.called += 1
        yield {"content": "{}"}
        yield {"finish_reason": "stop", "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}}


class RecordingMain(mp_mod.MainProvider):
    """Main provider returning a fixed response_text, recording the messages."""
    def __init__(self, prov_cfg, *, response_text="main answer"):
        super().__init__(prov_cfg)
        self.response_text = response_text
        self.called = 0
        self.last_messages = None
        self.last_kwargs = None

    def forward(self, messages, **kw):
        self.called += 1
        self.last_messages = messages
        self.last_kwargs = kw
        return ProviderCallResult(
            content=self.response_text,
            reasoning="rt",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            finish_reason="stop",
        )

    def forward_stream(self, messages, **kw):
        self.called += 1
        self.last_messages = messages
        self.last_kwargs = kw
        # Stream the response_text in one chunk (the guard buffers + inspects).
        yield {"content": self.response_text}
        yield {"finish_reason": "stop", "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def _make_router(main_text: str = "main answer"):
    """Build a Router wired with recording fakes. Cache enabled."""
    s = Settings()
    s.vision = ProviderConfig(provider="minimax", api_key="k", base_url="https://x/v1", model="MiniMax-M3", net_mode=NET_DIRECT)
    s.main = ProviderConfig(provider="deepseek", api_key="k", base_url="https://x", model="deepseek-chat", net_mode=NET_DIRECT)
    s.vision_level = "standard"
    s.log_mode = "debug"
    s.cache_enabled = True

    vh: dict = {}
    mh: dict = {}
    def mkv(p):
        if "p" not in vh:
            vh["p"] = RecordingVision(p)
        return vh["p"]
    def mkm(p):
        if "p" not in mh:
            mh["p"] = RecordingMain(p, response_text=main_text)
        return mh["p"]
    router_mod.make_vision_provider = mkv
    pipeline_mod.make_vision_provider = mkv
    router_mod.make_main_provider = mkm

    logger = UsageLogger(s, path=Path(__file__).resolve().parent / "_offline_ctx_guard_usage.jsonl")
    cost = CostTracker(s)
    router = Router(s, cost, logger)
    return router, vh, mh


def _vision_called(vh):
    p = vh.get("p")
    return p.called if p else 0


def _main_called(mh):
    p = mh.get("p")
    return p.called if p else 0


# Two distinct tiny PNGs so A != B by hash.
_PNG_A = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M8AAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)
_PNG_B = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8z8BQCC0AAZ+ZpRMAAAAASUVORK5CYII="
)


def _img_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


def _user_text_msg(text: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _user_img_msg(text: str, url: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": text},
                                        {"type": "image_url", "image_url": {"url": url}}]}


def _assistant_msg(text: str) -> dict:
    return {"role": "assistant", "content": text}


def _normalized_hash_of(data: bytes) -> str:
    """Compute the hash the pipeline actually keys on (over normalized bytes).

    Mirrors utils.image._normalize_bytes: PIL re-encodes the image, so the hash
    differs from the raw-bytes hash. Used so assertions compare against the
    same hash the cache / context_by_hash registry uses.
    """
    import hashlib
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.load()
    out = io.BytesIO()
    if im.mode in ("RGBA", "LA", "P"):
        im.convert("RGBA").save(out, format="PNG")
    else:
        im.convert("RGB").save(out, format="JPEG", quality=85)
    return hashlib.sha256(out.getvalue()).hexdigest()


def _injected_context_text(mh) -> str:
    """Return the visual-context system message text injected to main, or ''."""
    for m in (mh["p"].last_messages or []):
        if isinstance(m, dict) and m.get("role") == "system" and "视觉上下文" in str(m.get("content", "")):
            return str(m.get("content", ""))
    return ""


# ---------------------------------------------------------------------------
# Scenario 1: new image -> vision called once, context bound to that hash
# ---------------------------------------------------------------------------
def test_scenario_1_new_image_bound():
    print("[场景1] 新图片：vision 调用 1 次，视觉上下文绑定该图 hash")
    router, vh, mh = _make_router(main_text="已分析风景图。")
    url = _img_url(_PNG_A)
    resp = router.handle({"model": "agent-eyes-main-vision",
                          "messages": [_user_img_msg("这是什么", url)]})
    R.check("vision被调用1次", _vision_called(vh) == 1, f"实际 {_vision_called(vh)}")
    R.check("无错误", resp.error is None, str(resp.error))
    R.check("had_images=True", resp.had_images is True)
    R.check("vision_used=True", resp.vision_used is True)
    # The injected context must reference THIS image's hash.
    ctx = _injected_context_text(mh)
    nh = _normalized_hash_of(_PNG_A)
    h8 = nh[:8]
    R.check("上下文绑定当前图hash", h8 in ctx, f"ctx={ctx[:120]}")
    # And the binding registry must have this hash.
    R.check("context_by_hash注册", nh in router.pipeline.context_by_hash)


# ---------------------------------------------------------------------------
# Scenario 2: two different images -> turn-2 uses ONLY image-B's context
# ---------------------------------------------------------------------------
def test_scenario_2_different_images_no_leak():
    print("[场景2] 连续上传不同图片：第二轮只用图B上下文，不串入图A")
    router, vh, mh = _make_router(main_text="分析完毕。")
    url_a = _img_url(_PNG_A)
    url_b = _img_url(_PNG_B)
    h8a = _normalized_hash_of(_PNG_A)[:8]
    h8b = _normalized_hash_of(_PNG_B)[:8]

    # Turn 1: image A
    router.handle({"model": "agent-eyes-main-vision",
                   "messages": [_user_img_msg("第一张图", url_a)]})
    v1 = _vision_called(vh)

    # Turn 2: image B (a genuinely different image)
    resp2 = router.handle({"model": "agent-eyes-main-vision",
                           "messages": [_user_img_msg("第二张图", url_b)]})
    v2 = _vision_called(vh)
    R.check("vision对新图再调一次", v2 == v1 + 1, f"t1={v1} t2={v2}")
    R.check("无错误", resp2.error is None, str(resp2.error))
    ctx2 = _injected_context_text(mh)
    # B's context must be present, A's must NOT.
    R.check("第二轮上下文含图B hash", h8b in ctx2, f"ctx={ctx2[:120]}")
    R.check("第二轮上下文不含图A hash", h8a not in ctx2, f"ctx={ctx2[:120]}")


# ---------------------------------------------------------------------------
# Scenario 3: image resolve fails -> FAIL CLOSED (no old-context fallback)
# ---------------------------------------------------------------------------
def test_scenario_3_image_resolve_fail_closed():
    print("[场景3] 图片解析失败：fail closed，不回退旧图上下文")
    router, vh, mh = _make_router(main_text="主模型回答。")
    # Turn 1: a real image so a cached context exists to "fall back" to.
    router.handle({"model": "agent-eyes-main-vision",
                   "messages": [_user_img_msg("第一张图", _img_url(_PNG_A))]})
    v1 = _vision_called(vh)
    m1 = _main_called(mh)

    # Turn 2: an unreadable image (ftp url -> ImageFetchError). The system MUST
    # NOT fall back to image A's context; it must return a safety error.
    messages2 = [
        _user_img_msg("第一张图", _img_url(_PNG_A)),
        _assistant_msg("主模型回答。"),
        {"role": "user", "content": [
            {"type": "text", "text": "看看这张图"},
            {"type": "image_url", "image_url": {"url": "ftp://x/not-a-real-image.png"}},
        ]},
    ]
    resp2 = router.handle({"model": "agent-eyes-main-vision", "messages": messages2})
    R.check("返回安全错误", resp2.error is not None, str(resp2.error))
    R.check("错误含fail-closed说明", "无法安全读取本轮图片" in (resp2.error or ""), resp2.error or "")
    R.check("error_kind=image_error", resp2.error_kind == "image_error", resp2.error_kind)
    R.check("vision未再调用", _vision_called(vh) == v1, f"v1={v1} now={_vision_called(vh)}")
    R.check("main未被调用", _main_called(mh) == m1, f"m1={m1} now={_main_called(mh)}")


# ---------------------------------------------------------------------------
# Scenario 4: no-image plain-text follow-up -> no vision, no old context
# ---------------------------------------------------------------------------
def test_scenario_4_plain_text_no_injection():
    print("[场景4] 无图普通聊天：不调 vision，不注入旧视觉上下文")
    router, vh, mh = _make_router(main_text="我能帮你做很多事。")
    # Prior image turn.
    router.handle({"model": "agent-eyes-main-vision",
                   "messages": [_user_img_msg("描述这张图", _img_url(_PNG_A))]})
    v1 = _vision_called(vh)

    messages2 = [
        _user_img_msg("描述这张图", _img_url(_PNG_A)),
        _assistant_msg("我能帮你做很多事。"),
        _user_text_msg("你能帮我做什么？"),
    ]
    resp2 = router.handle({"model": "agent-eyes-main-vision", "messages": messages2})
    R.check("vision未再调用", _vision_called(vh) == v1, f"v1={v1} now={_vision_called(vh)}")
    R.check("main被调用", _main_called(mh) == 2, f"实际 {_main_called(mh)}")
    R.check("无错误", resp2.error is None, str(resp2.error))
    R.check("had_images=False", resp2.had_images is False)
    R.check("vision_used=False", resp2.vision_used is False)
    R.check("未注入旧视觉上下文", _injected_context_text(mh) == "", "注入了旧上下文")


# ---------------------------------------------------------------------------
# Scenario 5: reference previous image -> reuse cached context (no vision call)
# ---------------------------------------------------------------------------
def test_scenario_5_reference_reuse():
    print("[场景5] 无图但明确追问上一张图：复用缓存，不重新调 vision")
    router, vh, mh = _make_router(main_text="基于旧图继续。")
    url = _img_url(_PNG_A)
    router.handle({"model": "agent-eyes-main-vision",
                   "messages": [_user_img_msg("描述这张图", url)]})
    v1 = _vision_called(vh)
    h8 = _normalized_hash_of(_PNG_A)[:8]

    messages2 = [
        _user_img_msg("描述这张图", url),
        _assistant_msg("基于旧图继续。"),
        _user_text_msg("继续分析这张图里还有什么"),
    ]
    resp2 = router.handle({"model": "agent-eyes-main-vision", "messages": messages2})
    R.check("vision未再调用", _vision_called(vh) == v1, f"v1={v1} now={_vision_called(vh)}")
    R.check("main被调用", _main_called(mh) == 2, f"实际 {_main_called(mh)}")
    R.check("无错误", resp2.error is None, str(resp2.error))
    ctx = _injected_context_text(mh)
    R.check("复用了旧视觉上下文", ctx != "", "未注入")
    R.check("复用上下文是原图A的", h8 in ctx, f"ctx={ctx[:120]}")


# ---------------------------------------------------------------------------
# Scenario 6: reference previous image but cache missing -> fail closed
# ---------------------------------------------------------------------------
def test_scenario_6_reference_no_cache_fail_closed():
    print("[场景6] 追问上一张图但缓存不存在：fail closed，不胡乱替代")
    router, vh, mh = _make_router(main_text="回答。")
    # NO prior image was ever processed. User asks about "this image" anyway.
    resp = router.handle({"model": "agent-eyes-main-vision",
                          "messages": [_user_text_msg("继续分析这张图里还有什么")]})
    R.check("vision未被调用", _vision_called(vh) == 0, f"实际 {_vision_called(vh)}")
    R.check("main被调用(纯文本兜底)", _main_called(mh) == 1, f"实际 {_main_called(mh)}")
    R.check("无错误(降级为纯文本)", resp.error is None, str(resp.error))
    # Critically: NO visual context was injected (no cache to reuse).
    R.check("未注入任何视觉上下文", _injected_context_text(mh) == "", "注入了上下文")
    R.check("had_images=False", resp.had_images is False)


# ---------------------------------------------------------------------------
# Scenario 7 (non-stream): pseudo <tool_call> output -> blocked
# ---------------------------------------------------------------------------
def test_scenario_7_pseudo_tool_call_nonstream():
    print("[场景7] 非流式伪工具调用：<tool_call> 被熔断，返回自然语言说明")
    bad_output = (
        "我来搜索一下。\n"
        '<tool_call name="WebSearch">\n{"query": "天气"}\n</tool_call>\n'
    )
    router, vh, mh = _make_router(main_text=bad_output)
    resp = router.handle({"model": "agent-eyes-main-vision",
                          "messages": [_user_text_msg("搜一下天气")]})
    R.check("main被调用", _main_called(mh) == 1)
    R.check("无错误", resp.error is None, str(resp.error))
    # The fake payload must be gone; a notice must be present.
    R.check("未泄漏WebSearch协议负载", 'name="WebSearch"' not in (resp.content or ""), resp.content or "")
    R.check("未泄漏</tool_call>", "</tool_call>" not in (resp.content or ""), resp.content or "")
    R.check("含熔断说明", "检测到模型试图" in (resp.content or ""), resp.content or "")


# ---------------------------------------------------------------------------
# Scenario 8 (stream): pseudo <function_calls> output -> blocked in stream
# ---------------------------------------------------------------------------
def test_scenario_8_pseudo_tool_call_stream():
    print("[场景8] 流式伪工具调用：熔断并发出说明，原始协议文本被抑制")
    bad_output = '<function_calls>\n<invoke name="bash">\n<parameter>ls</parameter>\n</invoke>\n</function_calls>'
    router, vh, mh = _make_router(main_text=bad_output)
    chunks = list(router.handle_stream(
        {"model": "agent-eyes-main-vision", "stream": True,
         "messages": [_user_text_msg("执行 ls")]}))
    joined = "".join(c.get("content", "") for c in chunks if "content" in c)
    R.check("未泄漏<function_calls>", "<function_calls>" not in joined, joined[:200])
    R.check("未泄漏<invoke", "<invoke" not in joined, joined[:200])
    R.check("含熔断说明", "检测到模型试图" in joined, joined[:200])


# ---------------------------------------------------------------------------
# Scenario 9 (no false positive): clean prose mentioning WebSearch/bash -> NOT blocked
# ---------------------------------------------------------------------------
def test_scenario_9_no_false_positive():
    print("[场景9] 干净文字提到 WebSearch/bash：不误判，正常返回")
    clean = (
        "你可以在浏览器里用 WebSearch 搜索信息，或者在终端用 bash 执行命令。"
        "但我这里只是给你建议，并不能真的调用这些工具。"
    )
    router, vh, mh = _make_router(main_text=clean)
    resp = router.handle({"model": "agent-eyes-main-vision",
                          "messages": [_user_text_msg("怎么搜东西")]})
    R.check("原样返回", resp.content == clean, (resp.content or "")[:120])
    R.check("未被熔断", "当前模式不支持工具调用" not in (resp.content or ""))

    # Stream variant: a longer clean answer that fills the buffer.
    long_clean = "你可以用 WebSearch 工具搜索，也可以用 bash 运行命令。" * 30
    router2, vh2, mh2 = _make_router(main_text=long_clean)
    chunks = list(router2.handle_stream(
        {"model": "agent-eyes-main-vision", "stream": True,
         "messages": [_user_text_msg("详细说说")]}))
    joined = "".join(c.get("content", "") for c in chunks if "content" in c)
    R.check("流式原样返回(含WebSearch/bash)", "WebSearch" in joined and "bash" in joined, joined[:120])
    R.check("流式未被熔断", "当前模式不支持工具调用" not in joined, joined[:120])


# ---------------------------------------------------------------------------
# Scenario 10 (tool passthrough): request carries tools/tool_choice ->
# FORWARDED to the main model in the default (block_fake_text_only) mode so
# agent clients keep their tool-calling capability.
# ---------------------------------------------------------------------------
def test_scenario_10_tool_fields_passthrough():
    print("[场景10] 请求携带 tools/tool_choice：默认模式透传给主模型（不剥离）")
    router, vh, mh = _make_router(main_text="纯文本回答。")
    body = {
        "model": "agent-eyes-main-vision",
        "messages": [_user_text_msg("你好")],
        "tools": [{"type": "function", "function": {"name": "WebSearch", "parameters": {}}}],
        "tool_choice": "auto",
        "parallel_tool_calls": True,
    }
    resp = router.handle(body)
    R.check("无错误", resp.error is None, str(resp.error))
    R.check("main被调用", _main_called(mh) == 1)
    # The forwarded kwargs MUST contain tools/tool_choice/parallel_tool_calls
    # (default block_fake_text_only mode preserves real tool fields).
    kw = mh["p"].last_kwargs or {}
    R.check("kwargs含tools", "tools" in kw, str(kw))
    R.check("kwargs含tool_choice", "tool_choice" in kw, str(kw))
    R.check("kwargs含parallel_tool_calls", "parallel_tool_calls" in kw, str(kw))
    # And in disabled mode they ARE stripped.
    router2, vh2, mh2 = _make_router(main_text="纯文本回答。")
    router2.settings.tool_mode = "disabled"
    router2.handle({
        "model": "agent-eyes-main-vision",
        "messages": [_user_text_msg("你好")],
        "tools": [{"type": "function", "function": {"name": "WebSearch", "parameters": {}}}],
        "tool_choice": "auto",
    })
    kw2 = mh2["p"].last_kwargs or {}
    R.check("disabled模式kwargs无tools", "tools" not in kw2, str(kw2))
    R.check("disabled模式kwargs无tool_choice", "tool_choice" not in kw2, str(kw2))


def main() -> int:
    print("Agent Eyes — 离线 视觉上下文绑定 + 伪工具调用熔断 测试 (不调用任何真实 API)")
    print()
    test_scenario_1_new_image_bound()
    print()
    test_scenario_2_different_images_no_leak()
    print()
    test_scenario_3_image_resolve_fail_closed()
    print()
    test_scenario_4_plain_text_no_injection()
    print()
    test_scenario_5_reference_reuse()
    print()
    test_scenario_6_reference_no_cache_fail_closed()
    print()
    test_scenario_7_pseudo_tool_call_nonstream()
    print()
    test_scenario_8_pseudo_tool_call_stream()
    print()
    test_scenario_9_no_false_positive()
    print()
    test_scenario_10_tool_fields_passthrough()
    # cleanup temp log
    p = Path(__file__).resolve().parent / "_offline_ctx_guard_usage.jsonl"
    if p.exists():
        p.unlink()
    return R.summary()


if __name__ == "__main__":
    sys.exit(main())
