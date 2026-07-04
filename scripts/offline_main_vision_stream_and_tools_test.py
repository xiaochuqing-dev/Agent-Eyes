"""Offline regression tests for the main-vision stream + tool-call fixes.

This is the verification suite for the two root-cause bugs fixed in this commit:

  Bug 1 (main-vision 截断): ``guard_stream`` emitted ``finish_reason`` BEFORE
    the buffered content when the answer was shorter than the 512-char inspect
    window. Clients that close the stream on ``finish_reason`` dropped the
    trailing content -> "stuck at 正在交给主模型分析" with no final answer.
    Fix: flush buffered content before any lifecycle (finish/usage) delta.

  Bug 2 (工具调用文本化): ``BaseProvider._build_payload`` dropped the
    ``tools`` / ``tool_choice`` / ``parallel_tool_calls`` / ``functions`` /
    ``function_call`` / ``web_search_options`` fields, so the main model never
    received tool fields and could only emit fake tool-call TEXT instead of
    structured ``tool_calls``. Fix: forward those fields in the payload.

Runs WITHOUT any network / real model / gateway, using FAKE providers that
record what was called. Verifies the seven minimal-acceptance scenarios from
the task brief.

Run:
    python scripts/offline_main_vision_stream_and_tools_test.py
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
from agent_eyes.core.cost import CostTracker  # noqa: E402
from agent_eyes.core.tool_guard import guard_stream  # noqa: E402
from agent_eyes.logs.usage_logger import UsageLogger  # noqa: E402
from agent_eyes.providers import main_provider as mp_mod  # noqa: E402
from agent_eyes.providers import vision_provider as vp_mod  # noqa: E402
from agent_eyes.providers.base import (  # noqa: E402
    BaseProvider, ProviderCallResult, ProviderError,
)
import agent_eyes.core.router as router_mod  # noqa: E402
import agent_eyes.core.vision_pipeline as pipeline_mod  # noqa: E402


# ---------------------------------------------------------------------------
# Reporter (same minimal harness as the other offline tests).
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

    def generate_context(self, system_prompt, user_text, images, binding):
        self.called += 1
        return ProviderCallResult(
            content=self.response_text, reasoning=None,
            usage={"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
            finish_reason="stop",
        )


class RecordingMain(mp_mod.MainProvider):
    """Main provider that streams its answer token-by-token (realistic).

    Records the kwargs so we can assert tool fields were forwarded, and the
    messages so we can assert visual context was injected.
    """

    def __init__(self, prov_cfg, *, response_text="main answer",
                 tool_calls=None, finish_reason="stop"):
        super().__init__(prov_cfg)
        self.response_text = response_text
        self.streamed_tool_calls = tool_calls
        self.streamed_finish_reason = finish_reason
        self.called = 0
        self.last_messages = None
        self.last_kwargs = None

    def forward(self, messages, **kw):
        self.called += 1
        self.last_messages = messages
        self.last_kwargs = kw
        return ProviderCallResult(
            content=self.response_text, reasoning="rt",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            finish_reason=self.streamed_finish_reason,
            tool_calls=self.streamed_tool_calls,
        )

    def forward_stream(self, messages, **kw):
        self.called += 1
        self.last_messages = messages
        self.last_kwargs = kw
        # Stream the answer as single-char deltas so the guard's buffering path
        # is exercised (total < 512 -> stays buffered until a lifecycle signal).
        for ch in self.response_text:
            yield {"content": ch}
        if self.streamed_tool_calls:
            yield {"tool_calls": self.streamed_tool_calls}
        yield {
            "finish_reason": self.streamed_finish_reason,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }


class FailingMain(mp_mod.MainProvider):
    """Main provider that always raises a ProviderError (scenario 3)."""

    def __init__(self, prov_cfg):
        super().__init__(prov_cfg)
        self.called = 0

    def forward(self, messages, **kw):
        self.called += 1
        raise ProviderError("主模型模拟失败", status=502, kind="provider_error")

    def forward_stream(self, messages, **kw):
        self.called += 1
        raise ProviderError("主模型模拟失败", status=502, kind="provider_error")
        yield  # never reached (makes this a generator)


def _make_router(*, vision_text="{}", main_text="main answer",
                 tool_calls=None, finish_reason="stop", failing=False):
    """Build a Router wired with recording fakes."""
    s = Settings()
    s.vision = ProviderConfig(provider="minimax", api_key="k",
                              base_url="https://x/v1", model="MiniMax-M3",
                              net_mode=NET_DIRECT)
    s.main = ProviderConfig(provider="deepseek", api_key="k", base_url="https://x",
                            model="deepseek-chat", net_mode=NET_DIRECT)
    s.vision_level = "standard"
    s.log_mode = "debug"

    vh: dict = {}
    mh: dict = {}

    def mkv(p):
        if "p" not in vh:
            vh["p"] = RecordingVision(p, response_text=vision_text)
        return vh["p"]

    def mkm(p):
        if "p" not in mh:
            if failing:
                mh["p"] = FailingMain(p)
            else:
                mh["p"] = RecordingMain(
                    p, response_text=main_text,
                    tool_calls=tool_calls, finish_reason=finish_reason,
                )
        return mh["p"]

    router_mod.make_vision_provider = mkv
    pipeline_mod.make_vision_provider = mkv
    router_mod.make_main_provider = mkm

    logger = UsageLogger(s, path=Path(__file__).resolve().parent / "_offline_mvsat_usage.jsonl")
    cost = CostTracker(s)
    router = Router(s, cost, logger)
    return router, vh, mh


# A tiny valid PNG (1x1) used as a test image.
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M8AAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


def _png_data_url() -> str:
    return "data:image/png;base64," + base64.b64encode(_PNG).decode()


def _user_text_msg(text: str) -> dict:
    return {"role": "user", "content": text}


def _user_image_msg(text: str) -> dict:
    return {"role": "user", "content": [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": _png_data_url()}},
    ]}


def _valid_packet() -> str:
    return json.dumps({
        "visual_summary": "一张截图",
        "visible_evidence": ["启动按钮"],
        "readable_text": ["启动"],
        "spatial_or_structural_context": [],
        "task_relevant_observations": [],
        "uncertain_parts": [],
        "handoff_to_main_model": [],
    }, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Scenario 1: pure-text "你好，只回复 ok" stream -> content before finish.
# ---------------------------------------------------------------------------
def test_scenario_1_pure_text_stream():
    print("[场景1] 纯文本流式：content 在 finish 之前、不截断")
    router, vh, mh = _make_router(main_text="ok")
    req = {"model": "agent-eyes-main-vision",
           "messages": [_user_text_msg("你好，只回复 ok")], "stream": True}
    deltas = list(router.handle_stream(req))

    content_parts = [d.get("content") for d in deltas if d.get("content")]
    finish_idxs = [i for i, d in enumerate(deltas) if d.get("finish_reason")]
    content_idx = next((i for i, d in enumerate(deltas) if d.get("content")), None)
    errors = [d.get("error") for d in deltas if "error" in d]

    R.check("main被调用", mh["p"].called == 1)
    R.check("vision不被调用", not vh.get("p") or vh["p"].called == 0)
    R.check("无错误", not errors, str(errors))
    R.check("content到达", "".join(content_parts) == "ok", repr("".join(content_parts)))
    R.check("有finish_reason", len(finish_idxs) == 1, str(finish_idxs))
    R.check("content在finish之前", content_idx is not None and finish_idxs and content_idx < finish_idxs[0],
            f"content_idx={content_idx} finish_idx={finish_idxs}")


# ---------------------------------------------------------------------------
# Scenario 2: image + "这是什么" stream -> vision + main + final content,
#             content before finish (the core main-vision acceptance case).
# ---------------------------------------------------------------------------
def test_scenario_2_image_main_vision_stream():
    print("[场景2] 图文主链路流式：vision + main + 最终回答，content 先于 finish")
    router, vh, mh = _make_router(vision_text=_valid_packet(),
                                  main_text="这是一张包含启动按钮的截图。")
    req = {"model": "agent-eyes-main-vision",
           "messages": [_user_image_msg("这是什么？")], "stream": True}
    deltas = list(router.handle_stream(req))

    progress = [d.get("progress") for d in deltas if "progress" in d]
    content_parts = [d.get("content") for d in deltas if d.get("content")]
    content_idx = next((i for i, d in enumerate(deltas) if d.get("content")), None)
    finish_idxs = [i for i, d in enumerate(deltas) if d.get("finish_reason")]
    errors = [d.get("error") for d in deltas if "error" in d]
    full = "".join(content_parts)

    R.check("vision被调用", vh["p"].called == 1)
    R.check("main被调用", mh["p"].called == 1)
    R.check("无错误", not errors, str(errors))
    R.check("有进度提示(检测到新图片)", any("检测到新图片" in p for p in progress), str(progress))
    R.check("有进度提示(视觉上下文已生成)", any("视觉上下文已生成" in p for p in progress), str(progress))
    R.check("最终回答完整", "启动按钮" in full, repr(full))
    R.check("content在finish之前", content_idx is not None and finish_idxs and content_idx < finish_idxs[0],
            f"content_idx={content_idx} finish_idx={finish_idxs}")
    R.check("未停在'正在交给主模型分析'", bool(full), "content为空")


# ---------------------------------------------------------------------------
# Scenario 3: main provider failure -> explicit error, no silent hang.
# ---------------------------------------------------------------------------
def test_scenario_3_main_provider_failure():
    print("[场景3] 主模型失败兜底：返回明确错误，不吞异常")
    router, vh, mh = _make_router(vision_text=_valid_packet(), failing=True)
    req = {"model": "agent-eyes-main-vision",
           "messages": [_user_image_msg("这是什么？")], "stream": True}
    deltas = list(router.handle_stream(req))

    errors = [d.get("error") for d in deltas if "error" in d]
    error_kinds = [d.get("error_kind") for d in deltas if "error_kind" in d]
    content_parts = [d.get("content") for d in deltas if d.get("content")]

    R.check("main被调用(并失败)", mh["p"].called == 1)
    R.check("返回了错误", bool(errors), "无错误返回")
    R.check("错误信息明确", errors and "主模型模拟失败" in str(errors[0]), str(errors))
    R.check("错误kind为provider_error", "provider_error" in error_kinds, str(error_kinds))
    R.check("没有假装有内容", not any("启动按钮" in c for c in content_parts))


# ---------------------------------------------------------------------------
# Scenario 4: request carries tools/tool_choice -> _build_payload forwards them.
# ---------------------------------------------------------------------------
def test_scenario_4_payload_forwards_tool_fields():
    print("[场景4] 请求带 tools/tool_choice：_build_payload 真正转发工具字段")
    prov = ProviderConfig(provider="deepseek", api_key="k", base_url="https://x",
                          model="m", net_mode=NET_DIRECT)
    p = BaseProvider(prov)
    kw = {
        "temperature": 0.5,
        "tools": [{"type": "function", "function": {"name": "ls", "parameters": {}}}],
        "tool_choice": "auto",
        "parallel_tool_calls": True,
        "functions": [{"name": "f"}],
        "function_call": "auto",
        "web_search_options": {},
        "max_tokens": 100,
    }
    payload = p._build_payload([{"role": "user", "content": "hi"}], stream=True, **kw)
    R.check("payload含tools", "tools" in payload, str(sorted(payload.keys())))
    R.check("payload含tool_choice", "tool_choice" in payload)
    R.check("payload含parallel_tool_calls", "parallel_tool_calls" in payload)
    R.check("payload含functions", "functions" in payload)
    R.check("payload含function_call", "function_call" in payload)
    R.check("payload含web_search_options", "web_search_options" in payload)
    R.check("payload含stream", payload.get("stream") is True)

    # And the router-level forwarding still works end to end (default mode).
    router, vh, mh = _make_router(main_text="纯文本回答。")
    body = {
        "model": "agent-eyes-main-vision",
        "messages": [_user_text_msg("你好")],
        "tools": [{"type": "function", "function": {"name": "WebSearch", "parameters": {}}}],
        "tool_choice": "auto",
        "parallel_tool_calls": True,
    }
    router.handle(body)
    kw2 = mh["p"].last_kwargs or {}
    R.check("router转发tools到forward", "tools" in kw2, str(kw2.keys()))
    R.check("router转发tool_choice到forward", "tool_choice" in kw2)


# ---------------------------------------------------------------------------
# Scenario 5: streaming delta.tool_calls -> guard does not drop/flatten them,
#             finish_reason=tool_calls preserved.
# ---------------------------------------------------------------------------
def test_scenario_5_stream_structured_tool_calls():
    print("[场景5] 流式结构化 tool_calls：不丢失、不压平、finish_reason=tool_calls 保留")
    tc = [{"id": "call_1", "type": "function",
           "function": {"name": "ls", "arguments": '{"path": "."}'}}]
    router, vh, mh = _make_router(
        main_text="", tool_calls=tc, finish_reason="tool_calls",
    )
    req = {"model": "agent-eyes-main-vision",
           "messages": [_user_text_msg("列出当前目录文件")], "stream": True,
           "tools": [{"type": "function", "function": {"name": "ls", "parameters": {}}}],
           "tool_choice": "auto"}
    deltas = list(router.handle_stream(req))

    tool_call_deltas = [d.get("tool_calls") for d in deltas if d.get("tool_calls")]
    finish_reasons = [d.get("finish_reason") for d in deltas if d.get("finish_reason")]
    content_parts = [d.get("content") for d in deltas if d.get("content")]

    R.check("main被调用", mh["p"].called == 1)
    R.check("tool_calls未被丢弃", len(tool_call_deltas) == 1, str(tool_call_deltas))
    R.check("tool_calls结构保留(name=ls)",
            tool_call_deltas and tool_call_deltas[0][0]["function"]["name"] == "ls",
            str(tool_call_deltas))
    R.check("tool_calls未被压平成content",
            not any("ls" in (c or "") and "Arguments" in (c or "") for c in content_parts),
            str(content_parts))
    R.check("finish_reason=tool_calls保留", "tool_calls" in finish_reasons, str(finish_reasons))


# ---------------------------------------------------------------------------
# Scenario 6: fake tool-call TEXT still blocked; structured tool_calls not.
# ---------------------------------------------------------------------------
def test_scenario_6_fake_text_blocked_structured_not():
    print("[场景6] 伪工具文本仍拦截；结构化 tool_calls 不拦截")
    # 6a: fake tool-call text in content -> blocked.
    fake_text = '<tool_call name="ls"><parameter name="path">.</parameter></tool_call>'
    out = list(guard_stream(iter([{"content": fake_text}, {"finish_reason": "stop"}]),
                            tool_mode="block_fake_text_only"))
    joined = "".join(d.get("content", "") for d in out if d.get("content"))
    R.check("伪工具文本被拦截", "已拦截" in joined or "tool_call" not in joined, joined[:80])

    # 6b: structured tool_calls -> forwarded untouched (not blocked).
    tc = [{"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]
    out2 = list(guard_stream(iter([
        {"tool_calls": tc}, {"finish_reason": "tool_calls"},
    ]), tool_mode="block_fake_text_only"))
    tc_out = [d.get("tool_calls") for d in out2 if d.get("tool_calls")]
    R.check("结构化tool_calls未被拦截", len(tc_out) == 1, str(tc_out))
    R.check("结构化tool_calls字段完整", tc_out and tc_out[0] == tc, str(tc_out))

    # 6c: clean natural-language answer -> not blocked.
    out3 = list(guard_stream(iter([
        {"content": "这是 Windows 桌面截图，可以看见任务栏。"},
        {"finish_reason": "stop"},
    ]), tool_mode="block_fake_text_only"))
    joined3 = "".join(d.get("content", "") for d in out3 if d.get("content"))
    R.check("正常自然语言未被拦截", "Windows 桌面截图" in joined3, joined3[:80])


# ---------------------------------------------------------------------------
# Scenario 7: SSE-level ordering assertion — content chunk index < finish index.
# ---------------------------------------------------------------------------
def test_scenario_7_sse_order_content_before_finish():
    print("[场景7] SSE 顺序断言：content chunk 索引 < finish_reason chunk 索引")
    from agent_eyes.gateway.stream import sse_stream

    class _FakeRouter:
        def handle_stream(self, req):
            # Short answer (< 512) that exercises the buffering path.
            yield from guard_stream(iter([
                {"content": "短回答。"},
                {"finish_reason": "stop",
                 "usage": {"prompt_tokens": 1, "completion_tokens": 4, "total_tokens": 5}},
            ]), tool_mode="block_fake_text_only")

    chunks = list(sse_stream(_FakeRouter(), {"stream": True}, "agent-eyes-main-vision"))
    content_idx = None
    finish_idx = None
    for i, c in enumerate(chunks):
        if c.startswith("data: ") and c.strip() != "data: [DONE]":
            obj = json.loads(c[len("data: "):].strip())
            choice = (obj.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content_idx = i
            if choice.get("finish_reason"):
                finish_idx = i
    R.check("SSE有content chunk", content_idx is not None)
    R.check("SSE有finish chunk", finish_idx is not None)
    R.check("content在finish之前", content_idx is not None and finish_idx is not None
            and content_idx < finish_idx,
            f"content_idx={content_idx} finish_idx={finish_idx}")
    R.check("SSE以[DONE]结尾", chunks and chunks[-1].strip() == "data: [DONE]")


def main() -> int:
    print("Agent Eyes — 离线 图文主链路流式 + 工具调用 回归测试 (不调用任何真实 API)")
    print()
    test_scenario_1_pure_text_stream()
    print()
    test_scenario_2_image_main_vision_stream()
    print()
    test_scenario_3_main_provider_failure()
    print()
    test_scenario_4_payload_forwards_tool_fields()
    print()
    test_scenario_5_stream_structured_tool_calls()
    print()
    test_scenario_6_fake_text_blocked_structured_not()
    print()
    test_scenario_7_sse_order_content_before_finish()
    print()
    return R.summary()


if __name__ == "__main__":
    sys.exit(main())
