"""Offline acceptance tests: preserve real tool calls, block fake tool text.

Runs WITHOUT any network / real model / gateway. Verifies the fix described in
agent_eyes_preserve_tools_block_fake_tool_text.txt (acceptance scenarios in
section 10):

  Scenario 1: ZCode executes a command
    - request carries tools/tool_choice -> FORWARDED to main (not stripped)
    - main returns a structured tool_calls -> PASSED THROUGH to the client
      (NOT replaced with "当前模式不支持工具调用")
  Scenario 2: ZCode reads files / inspects a project
    - tool capability NOT disabled; tools forwarded; no NO_TOOLS_CONSTRAINT
  Scenario 3: fake tool-call TEXT intercepted
    - main emits <tool_call>...</tool_call> as ordinary content text -> blocked
    - structured tool_calls are NOT affected
  Scenario 4: image analysis still works
    - new image -> vision called; current image's hash-bound context injected
  Scenario 5: old image cache still works
    - same image re-attached -> hash cache hit, no re-call; tools still pass
  Scenario 6: plain text still works
    - natural-language answer; no old visual context; no "不支持工具调用" notice

Plus tool-mode coverage:
  - default tool_mode == block_fake_text_only
  - disabled mode strips tools + injects constraint
  - passthrough mode forwards everything (even fake text not blocked)

Run:
    python scripts/offline_preserve_tools_block_fake_text_test.py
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
# Fake providers
# ---------------------------------------------------------------------------
class RecordingVision(vp_mod.VisionProvider):
    def __init__(self, prov_cfg):
        super().__init__(prov_cfg)
        self.called = 0

    def generate_context(self, system_prompt, user_text, images, binding):
        self.called += 1
        hs = [r.sha256[:8] for r in images]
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


class ToolMain(mp_mod.MainProvider):
    """Main provider whose forward() returns a STRUCTURED tool_calls.

    Models a real agent-capable main model that responds to "list files" with a
    real bash tool call (the agent client's protocol), NOT fake text.
    """
    def __init__(self, prov_cfg, *, response_text="main answer", tool_calls=None,
                 function_call=None, finish_reason="stop"):
        super().__init__(prov_cfg)
        self.response_text = response_text
        self.tool_calls = tool_calls
        self.function_call = function_call
        self.finish_reason = finish_reason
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
            finish_reason=self.finish_reason,
            tool_calls=self.tool_calls,
            function_call=self.function_call,
        )

    def forward_stream(self, messages, **kw):
        self.called += 1
        self.last_messages = messages
        self.last_kwargs = kw
        # Emit structured tool_calls as a delta (real tool call, passthrough).
        if self.tool_calls:
            yield {"tool_calls": self.tool_calls}
        if self.response_text:
            yield {"content": self.response_text}
        yield {"finish_reason": self.finish_reason,
               "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def _make_router(*, main_text="main answer", tool_calls=None, function_call=None,
                 finish_reason="stop", tool_mode=None):
    s = Settings()
    s.vision = ProviderConfig(provider="minimax", api_key="k", base_url="https://x/v1", model="MiniMax-M3", net_mode=NET_DIRECT)
    s.main = ProviderConfig(provider="deepseek", api_key="k", base_url="https://x", model="deepseek-chat", net_mode=NET_DIRECT)
    s.vision_level = "standard"
    s.log_mode = "debug"
    s.cache_enabled = True
    if tool_mode is not None:
        s.tool_mode = tool_mode

    vh: dict = {}
    mh: dict = {}
    def mkv(p):
        if "p" not in vh:
            vh["p"] = RecordingVision(p)
        return vh["p"]
    def mkm(p):
        if "p" not in mh:
            mh["p"] = ToolMain(p, response_text=main_text, tool_calls=tool_calls,
                               function_call=function_call, finish_reason=finish_reason)
        return mh["p"]
    router_mod.make_vision_provider = mkv
    pipeline_mod.make_vision_provider = mkv
    router_mod.make_main_provider = mkm

    logger = UsageLogger(s, path=Path(__file__).resolve().parent / "_offline_preserve_usage.jsonl")
    cost = CostTracker(s)
    router = Router(s, cost, logger)
    return router, vh, mh


_PNG_A = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M8AAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


def _img_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


def _user_text(text: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _user_img(text: str, url: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": text},
                                        {"type": "image_url", "image_url": {"url": url}}]}


def _assistant(text: str) -> dict:
    return {"role": "assistant", "content": text}


def _normalized_hash_of(data: bytes) -> str:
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


_BASH_TOOL_CALL = [{
    "id": "call_1",
    "type": "function",
    "function": {"name": "bash", "arguments": '{"command": "ls"}'},
}]


# ---------------------------------------------------------------------------
# Scenario 1: ZCode executes a command — real structured tool_calls pass through
# ---------------------------------------------------------------------------
def test_scenario_1_zcode_executes_command():
    print("[场景1] ZCode 执行命令：真实结构化 tool_calls 透传，不被熔断")
    router, vh, mh = _make_router(
        main_text="",
        tool_calls=_BASH_TOOL_CALL,
        finish_reason="tool_calls",
    )
    body = {
        "model": "agent-eyes-main-vision",
        "messages": [_user_text("查看当前目录文件")],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {}}}],
        "tool_choice": "auto",
    }
    resp = router.handle(body)
    R.check("无错误", resp.error is None, str(resp.error))
    # The structured tool_calls MUST be forwarded to the client.
    R.check("结构化tool_calls已透传", resp.tool_calls == _BASH_TOOL_CALL, str(resp.tool_calls))
    R.check("finish_reason=tool_calls", resp.finish_reason == "tool_calls", resp.finish_reason)
    # Must NOT contain the "当前模式不支持工具调用" notice.
    R.check("无不支持工具调用提示", "当前模式不支持工具调用" not in (resp.content or ""),
            resp.content or "")
    # And the tools/tool_choice were forwarded to the main model (not stripped).
    kw = mh["p"].last_kwargs or {}
    R.check("tools已转发主模型", "tools" in kw, str(kw))
    R.check("tool_choice已转发主模型", "tool_choice" in kw, str(kw))


# ---------------------------------------------------------------------------
# Scenario 1b: streaming — structured tool_calls pass through in stream
# ---------------------------------------------------------------------------
def test_scenario_1b_stream_tool_calls_passthrough():
    print("[场景1b] 流式：结构化 tool_calls 透传，不被熔断")
    router, vh, mh = _make_router(
        main_text="",
        tool_calls=_BASH_TOOL_CALL,
        finish_reason="tool_calls",
    )
    chunks = list(router.handle_stream({
        "model": "agent-eyes-main-vision", "stream": True,
        "messages": [_user_text("查看当前目录文件")],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {}}}],
    }))
    has_tc = any("tool_calls" in c for c in chunks)
    has_blocked = any("当前模式不支持工具调用" in c.get("content", "") for c in chunks)
    R.check("流式含结构化tool_calls", has_tc, str([c for c in chunks if "tool_calls" in c]))
    R.check("流式无熔断提示", not has_blocked, "结构化 tool_calls 不应被熔断")


# ---------------------------------------------------------------------------
# Scenario 2: ZCode reads files / inspects a project — tool capability intact
# ---------------------------------------------------------------------------
def test_scenario_2_zcode_reads_files():
    print("[场景2] ZCode 读文件/查项目：工具能力未被禁用，无 NO_TOOLS_CONSTRAINT")
    router, vh, mh = _make_router(main_text="我来读取项目文件。")
    body = {
        "model": "agent-eyes-main-vision",
        "messages": [_user_text("查看项目文件")],
        "tools": [{"type": "function", "function": {"name": "Read", "parameters": {}}}],
    }
    router.handle(body)
    msgs = mh["p"].last_messages
    # NO no-tools constraint system message in default mode.
    has_constraint = any(
        m.get("role") == "system" and "不支持工具调用" in str(m.get("content", ""))
        for m in msgs
    )
    R.check("未注入NO_TOOLS_CONSTRAINT", not has_constraint, "默认模式不应注入 no-tools 约束")
    # tools forwarded.
    kw = mh["p"].last_kwargs or {}
    R.check("tools已转发", "tools" in kw, str(kw))


# ---------------------------------------------------------------------------
# Scenario 3: fake tool-call TEXT intercepted (does not affect structured ones)
# ---------------------------------------------------------------------------
def test_scenario_3_fake_tool_text_blocked():
    print("[场景3] 普通文本里的伪工具调用被拦截；不影响结构化 tool_calls")
    # Main emits fake tool-call TEXT (not structured).
    fake_text = '我来执行\n<tool_call name="List">\n{"path":"C:/x"}\n</tool_call>'
    router, vh, mh = _make_router(main_text=fake_text)
    resp = router.handle({"model": "agent-eyes-main-vision",
                          "messages": [_user_text("列出文件")]})
    R.check("无错误", resp.error is None, str(resp.error))
    # The fake payload must be gone; a notice must be present.
    R.check("伪工具文本已拦截", "检测到模型试图" in (resp.content or ""), resp.content or "")
    R.check("未泄漏path负载", '"path":"C:/x"' not in (resp.content or ""), resp.content or "")
    R.check("未泄漏</tool_call>", "</tool_call>" not in (resp.content or ""), resp.content or "")

    # Structured tool_calls are NOT affected (separate path).
    router2, vh2, mh2 = _make_router(
        main_text="执行命令", tool_calls=_BASH_TOOL_CALL, finish_reason="tool_calls",
    )
    resp2 = router2.handle({"model": "agent-eyes-main-vision",
                            "messages": [_user_text("列出文件")]})
    R.check("结构化tool_calls不受影响", resp2.tool_calls == _BASH_TOOL_CALL, str(resp2.tool_calls))
    R.check("结构化回答内容保留", "执行命令" in (resp2.content or ""), resp2.content or "")


# ---------------------------------------------------------------------------
# Scenario 4: image analysis still works (vision called, hash-bound context)
# ---------------------------------------------------------------------------
def test_scenario_4_image_analysis():
    print("[场景4] 图文分析：视觉模型被调用，当前图 hash 绑定视觉上下文")
    router, vh, mh = _make_router(main_text="这是一张截图。")
    resp = router.handle({"model": "agent-eyes-main-vision",
                          "messages": [_user_img("这是什么", _img_url(_PNG_A))]})
    R.check("vision被调用1次", vh["p"].called == 1, f"实际 {vh['p'].called}")
    R.check("无错误", resp.error is None, str(resp.error))
    R.check("had_images=True", resp.had_images is True)
    R.check("vision_used=True", resp.vision_used is True)
    # The injected context must reference THIS image's hash.
    ctx = ""
    for m in (mh["p"].last_messages or []):
        if isinstance(m, dict) and m.get("role") == "system" and "视觉上下文" in str(m.get("content", "")):
            ctx = str(m.get("content", ""))
    h8 = _normalized_hash_of(_PNG_A)[:8]
    R.check("上下文绑定当前图hash", h8 in ctx, f"ctx={ctx[:120]}")


# ---------------------------------------------------------------------------
# Scenario 5: old image cache still works (no re-call; tools still pass)
# ---------------------------------------------------------------------------
def test_scenario_5_old_image_cache():
    print("[场景5] 旧图缓存：image_hash 命中缓存，不重复调视觉；工具仍透传")
    router, vh, mh = _make_router(main_text="基于旧图继续。")
    url = _img_url(_PNG_A)
    router.handle({"model": "agent-eyes-main-vision",
                   "messages": [_user_img("描述这张图", url)]})
    v1 = vh["p"].called

    # Turn 2: re-attach the same image + reference it + carry tools.
    msgs2 = [
        _user_img("描述这张图", url),
        _assistant("基于旧图继续。"),
        {"role": "user", "content": [
            {"type": "text", "text": "继续分析这张图"},
            {"type": "image_url", "image_url": {"url": url}},
        ]},
    ]
    body2 = {
        "model": "agent-eyes-main-vision",
        "messages": msgs2,
        "tools": [{"type": "function", "function": {"name": "Read", "parameters": {}}}],
    }
    resp2 = router.handle(body2)
    R.check("vision未再调用(缓存命中)", vh["p"].called == v1, f"v1={v1} now={vh['p'].called}")
    R.check("无错误", resp2.error is None, str(resp2.error))
    # Tools still forwarded even on a cache-reuse turn.
    kw = mh["p"].last_kwargs or {}
    R.check("工具仍透传", "tools" in kw, str(kw))


# ---------------------------------------------------------------------------
# Scenario 6: plain text still works (no old context, no "不支持工具调用")
# ---------------------------------------------------------------------------
def test_scenario_6_plain_text():
    print("[场景6] 纯文本：自然语言回答，不注入旧视觉上下文，无误提示")
    router, vh, mh = _make_router(main_text="我能帮你做很多事。")
    # Prior image turn so a cached context exists.
    router.handle({"model": "agent-eyes-main-vision",
                   "messages": [_user_img("描述这张图", _img_url(_PNG_A))]})
    v1 = vh["p"].called

    msgs2 = [
        _user_img("描述这张图", _img_url(_PNG_A)),
        _assistant("我能帮你做很多事。"),
        _user_text("你能帮我做什么？"),
    ]
    resp2 = router.handle({"model": "agent-eyes-main-vision", "messages": msgs2})
    R.check("vision未再调用", vh["p"].called == v1, f"v1={v1} now={vh['p'].called}")
    R.check("无错误", resp2.error is None, str(resp2.error))
    R.check("原样回答", resp2.content == "我能帮你做很多事。", (resp2.content or "")[:80])
    R.check("无误提示不支持工具调用", "当前模式不支持工具调用" not in (resp2.content or ""))
    # No old visual context injected.
    ctx_msgs = [m for m in (mh["p"].last_messages or [])
                if isinstance(m, dict) and m.get("role") == "system"
                and "以下是 Agent Eyes 视觉模型" in str(m.get("content", ""))]
    R.check("未注入旧视觉上下文", len(ctx_msgs) == 0, f"出现 {len(ctx_msgs)} 块")


# ---------------------------------------------------------------------------
# Tool-mode coverage
# ---------------------------------------------------------------------------
def test_tool_mode_defaults_and_disabled():
    print("[工具模式] 默认=block_fake_text_only；disabled 剥离+注入约束")
    from agent_eyes.core.tool_guard import (
        DEFAULT_TOOL_MODE, TOOL_MODE_BLOCK_FAKE_TEXT, TOOL_MODE_DISABLED,
        TOOL_MODE_PASSTHROUGH, normalize_tool_mode,
    )
    R.check("默认tool_mode=block_fake_text_only", DEFAULT_TOOL_MODE == TOOL_MODE_BLOCK_FAKE_TEXT)
    s = Settings()
    R.check("Settings默认tool_mode正确", s.tool_mode == TOOL_MODE_BLOCK_FAKE_TEXT)

    # disabled mode: strips tools + injects constraint.
    router, vh, mh = _make_router(main_text="纯文本。", tool_mode=TOOL_MODE_DISABLED)
    body = {
        "model": "agent-eyes-main-vision",
        "messages": [_user_text("你好")],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {}}}],
        "tool_choice": "auto",
    }
    router.handle(body)
    kw = mh["p"].last_kwargs or {}
    R.check("disabled剥离tools", "tools" not in kw, str(kw))
    R.check("disabled剥离tool_choice", "tool_choice" not in kw, str(kw))
    msgs = mh["p"].last_messages
    has_constraint = any(
        m.get("role") == "system" and "不支持工具调用" in str(m.get("content", ""))
        for m in msgs
    )
    R.check("disabled注入NO_TOOLS_CONSTRAINT", has_constraint, "disabled 应注入约束")


def test_passthrough_mode_no_text_block():
    print("[工具模式] passthrough：连伪工具文本也不拦截")
    from agent_eyes.core.tool_guard import TOOL_MODE_PASSTHROUGH
    fake_text = '<tool_call name="List">{"path":"C:/x"}</tool_call>'
    router, vh, mh = _make_router(main_text=fake_text, tool_mode=TOOL_MODE_PASSTHROUGH)
    resp = router.handle({"model": "agent-eyes-main-vision",
                          "messages": [_user_text("列出文件")]})
    # passthrough mode: fake text is NOT blocked.
    R.check("passthrough不拦截伪文本", "检测到模型试图" not in (resp.content or ""),
            resp.content or "")
    R.check("passthrough原样返回", "<tool_call" in (resp.content or ""), resp.content or "")


def main() -> int:
    print("Agent Eyes — 离线 保留真实工具调用+拦截伪工具文本 验收测试 (不调用任何真实 API)")
    print()
    for fn in [
        test_scenario_1_zcode_executes_command,
        test_scenario_1b_stream_tool_calls_passthrough,
        test_scenario_2_zcode_reads_files,
        test_scenario_3_fake_tool_text_blocked,
        test_scenario_4_image_analysis,
        test_scenario_5_old_image_cache,
        test_scenario_6_plain_text,
        test_tool_mode_defaults_and_disabled,
        test_passthrough_mode_no_text_block,
    ]:
        fn()
        print()
    p = Path(__file__).resolve().parent / "_offline_preserve_usage.jsonl"
    if p.exists():
        p.unlink()
    return R.summary()


if __name__ == "__main__":
    sys.exit(main())
