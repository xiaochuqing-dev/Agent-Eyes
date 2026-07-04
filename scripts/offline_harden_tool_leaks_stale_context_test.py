"""Offline phase-1 hardening regression tests: tool leaks + stale context.

Runs WITHOUT any network / real model / gateway. Verifies the second round of
phase-1 stability fixes (see agent_eyes_harden_zcode_tool_leaks_stale_context.txt):

  Problem 1 (pseudo tool-call leak):
    1. mid-stream <tool_call> (after clean prose fills the buffer) -> BLOCKED
    2. mid-stream split across deltas: "<tool_" + "_call>" -> BLOCKED, no leak
    3. no-tools constraint injected as a leading system message
    4. history with old pseudo tool-call text -> constraint still injected
    5. name="List" / name="Read" attribute fragments -> BLOCKED

  Problem 2 (history context pollution):
    6. old [Agent Eyes] progress hints scrubbed from history
    7. old injected visual-context system blocks dropped from history
    8. current-turn visual-context block PRESERVED (not stripped)
    9. old pseudo tool-call text in assistant turn -> scrubbed, turn kept
   10. tool/function role messages dropped from history
   11. plain-text follow-up with old context in history -> no old ctx injected

  Problem 3 (first-turn responsiveness):
   12. plain-text stream emits an EARLY route/text stage hint
   13. image stream emits an EARLY hint before the vision call

  Vision-direct guard coverage:
   14. vision-direct non-stream: <tool_call> -> blocked
   15. vision-direct stream: <tool_call> -> blocked, no leak

Run:
    python scripts/offline_harden_tool_leaks_stale_context_test.py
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
    def __init__(self, prov_cfg, *, response_text='{"visual_summary":"v","visible_evidence":[],"readable_text":[],"spatial_or_structural_context":[],"task_relevant_observations":[],"uncertain_parts":[],"handoff_to_main_model":[]}'):
        super().__init__(prov_cfg)
        self.called = 0
        self.response_text = response_text
        self.last_messages = None

    def generate_context(self, system_prompt, user_text, images, binding):
        self.called += 1
        return ProviderCallResult(
            content=self.response_text,
            reasoning=None,
            usage={"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
            finish_reason="stop",
        )

    def stream(self, messages, **kw):
        self.called += 1
        self.last_messages = messages
        yield {"content": self.response_text}
        yield {"finish_reason": "stop", "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}}

    # direct route uses build_vision_messages from the base class; ensure it exists.
    def build_vision_messages(self, system_prompt, user_text, images, binding):
        return super().build_vision_messages(system_prompt, user_text, images, binding)


class ChunkedMain(mp_mod.MainProvider):
    """Main provider that streams a LIST of content chunks (for mid-stream tests)."""
    def __init__(self, prov_cfg, *, chunks, response_text="main"):
        super().__init__(prov_cfg)
        self.chunks = chunks
        self.response_text = response_text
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
            finish_reason="stop",
        )

    def forward_stream(self, messages, **kw):
        self.called += 1
        self.last_messages = messages
        self.last_kwargs = kw
        for c in self.chunks:
            yield {"content": c}
        yield {"finish_reason": "stop", "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def _make_router(*, main_chunks=None, main_text="main", vision_text=None):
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
            vh["p"] = RecordingVision(p, response_text=vision_text or '{"visual_summary":"v","visible_evidence":[],"readable_text":[],"spatial_or_structural_context":[],"task_relevant_observations":[],"uncertain_parts":[],"handoff_to_main_model":[]}')
        return vh["p"]
    def mkm(p):
        if "p" not in mh:
            if main_chunks is not None:
                mh["p"] = ChunkedMain(p, chunks=main_chunks, response_text=main_text)
            else:
                mh["p"] = ChunkedMain(p, chunks=[main_text], response_text=main_text)
        return mh["p"]
    router_mod.make_vision_provider = mkv
    pipeline_mod.make_vision_provider = mkv
    router_mod.make_main_provider = mkm

    logger = UsageLogger(s, path=Path(__file__).resolve().parent / "_offline_harden_usage.jsonl")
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


# ---------------------------------------------------------------------------
# Problem 1: pseudo tool-call leak (mid-stream + constraint injection)
# ---------------------------------------------------------------------------
def test_1_midstream_tool_call_blocked():
    print("[测试1] 流式：干净长文之后出现 <tool_call> -> 仍被熔断（持续扫描）")
    # First chunk is >512 chars of clean prose (fills the leading buffer and gets
    # FLUSHED as clean), then a tool-call appears. The old leading-window-only
    # guard would leak this tool-call; the continuous scan must catch it.
    clean = "这是一段正常的分析文字，用于填满缓冲区。" * 40  # well over 512 chars
    bad = '<tool_call name="List">\n{"path":"C:\\\\x"}\n</tool_call>'
    router, vh, mh = _make_router(main_chunks=[clean, bad])
    chunks = list(router.handle_stream(
        {"model": "agent-eyes-main-vision", "stream": True, "messages": [_user_text("列出文件")]}))
    joined = "".join(c.get("content", "") for c in chunks if "content" in c)
    R.check("未泄漏name=List", 'name="List"' not in joined, joined[-200:])
    R.check("未泄漏</tool_call>", "</tool_call>" not in joined, joined[-200:])
    R.check("含熔断说明", "检测到模型试图" in joined, joined[-200:])
    # The clean prose was flushed BEFORE the tool-call arrived, so it stays.
    R.check("干净文字保留", "正常" in joined)


def test_2_split_tag_across_deltas():
    print("[测试2] 流式：<tool_call 标签跨两个 delta -> 仍被熔断")
    router, vh, mh = _make_router(main_chunks=["好的，我来执行。\n<tool_", '_call name="WebSearch">q</tool_call>'])
    chunks = list(router.handle_stream(
        {"model": "agent-eyes-main-vision", "stream": True, "messages": [_user_text("搜索")]}))
    joined = "".join(c.get("content", "") for c in chunks if "content" in c)
    R.check("未泄漏</tool_call>", "</tool_call>" not in joined, joined[-200:])
    R.check("未泄漏WebSearch", 'name="WebSearch"' not in joined, joined[-200:])
    R.check("含熔断说明", "检测到模型试图" in joined, joined[-200:])


def test_3_no_tools_constraint_only_in_disabled():
    print("[测试3] 默认(block_fake_text_only)不注入 no-tools 约束；disabled 才注入")
    # Default mode: NO no-tools constraint (real tool capability preserved).
    router, vh, mh = _make_router(main_text="纯文本回答。")
    router.handle({"model": "agent-eyes-main-vision", "messages": [_user_text("你好")]})
    msgs = mh["p"].last_messages
    first = msgs[0] if msgs else {}
    R.check("默认首条非no-tools约束", "不支持工具调用" not in str(first.get("content", "")),
            str(first)[:80])
    # Disabled mode: constraint IS injected as a leading system message.
    router2, vh2, mh2 = _make_router(main_text="纯文本回答。")
    router2.settings.tool_mode = "disabled"
    router2.handle({"model": "agent-eyes-main-vision", "messages": [_user_text("你好")]})
    msgs2 = mh2["p"].last_messages
    first2 = msgs2[0] if msgs2 else {}
    R.check("disabled首条是system", first2.get("role") == "system", str(first2)[:80])
    R.check("disabled约束含不支持工具调用", "不支持工具调用" in str(first2.get("content", "")), str(first2)[:80])
    R.check("disabled约束含禁止invoke", "invoke" in str(first2.get("content", "")))


def test_4_history_tool_protocol_no_constraint_by_default():
    print("[测试4] 历史含旧伪工具调用文本 -> 默认模式不注入约束(disabled才注入)")
    router, vh, mh = _make_router(main_text="继续。")
    history = [
        _user_text("列出文件"),
        _assistant('我来执行 <tool_call name="List">x</tool_call>'),
        _user_text("继续"),
    ]
    router.handle({"model": "agent-eyes-main-vision", "messages": history})
    msgs = mh["p"].last_messages
    # Default mode: must NOT inject the no-tools constraint.
    has_constraint = any(
        "不支持工具调用" in str(m.get("content", ""))
        for m in msgs if m.get("role") == "system"
    )
    R.check("默认模式未注入约束", not has_constraint, "默认模式不应注入 no-tools 约束")


def test_5_attribute_name_fragments_blocked():
    print("[测试5] name=\"List\" / name=\"Read\" 属性片段 -> 被熔断")
    from agent_eyes.core.tool_guard import detect_pseudo_tool_call
    for frag in ['name="List"', 'name="Read"', 'name="Edit"', 'name="WebSearch"', 'name="Bash"']:
        v = detect_pseudo_tool_call(frag)
        R.check(f'熔断 {frag}', v.blocked, f"未拦截: {frag}")


# ---------------------------------------------------------------------------
# Problem 2: history context pollution (cleaning)
# ---------------------------------------------------------------------------
def test_6_old_agent_eyes_hints_scrubbed():
    print("[测试6] 旧 [Agent Eyes] 进度提示从历史中清除")
    from agent_eyes.core.history_clean import clean_history_for_main_model
    msgs = [
        {"role": "system", "content": "[Agent Eyes] 已检测到新图片，正在生成视觉上下文……"},
        _user_text("描述图"),
        _assistant("[Agent Eyes] 视觉上下文已生成，正在交给主模型分析……\n这是一张截图。"),
        _user_text("继续"),
    ]
    cleaned = clean_history_for_main_model(msgs)
    blob = json.dumps(cleaned, ensure_ascii=False)
    R.check("已检测到图片提示被清除", "已检测到新图片" not in blob)
    R.check("视觉上下文已生成提示被清除", "视觉上下文已生成，正在交给" not in blob)


def test_7_old_visual_context_blocks_dropped():
    print("[测试7] 旧的注入视觉上下文 system 块被丢弃")
    from agent_eyes.core.history_clean import clean_history_for_main_model, _VISUAL_CONTEXT_HEADER
    old_ctx = _VISUAL_CONTEXT_HEADER + "\n\n```json\n{...}\n```"
    msgs = [
        {"role": "system", "content": old_ctx},
        _user_text("第一张图"),
        _assistant("分析完毕。"),
        _user_text("下一步"),
    ]
    cleaned = clean_history_for_main_model(msgs)
    # The old context block must be gone, but the last user turn kept.
    has_old = any(
        isinstance(m, dict) and m.get("role") == "system"
        and isinstance(m.get("content"), str)
        and m["content"].strip().startswith(_VISUAL_CONTEXT_HEADER)
        for m in cleaned
    )
    R.check("旧视觉上下文块被丢弃", not has_old)
    R.check("最后用户消息保留", any(m.get("role") == "user" and "下一步" in str(m.get("content")) for m in cleaned))


def test_8_current_turn_context_preserved():
    print("[测试8] 当前轮注入的视觉上下文块被保留")
    from agent_eyes.core.history_clean import clean_history_for_main_model, _VISUAL_CONTEXT_HEADER
    fresh_ctx = _VISUAL_CONTEXT_HEADER + "\n\n```json\n{fresh}\n```"
    # The fresh context is injected right before the last user message.
    msgs = [
        _user_text("第一张图"),
        _assistant("分析完毕。"),
        {"role": "system", "content": fresh_ctx},  # fresh, current-turn
        _user_text("这是什么"),
    ]
    cleaned = clean_history_for_main_model(msgs)
    has_fresh = any(
        isinstance(m, dict) and m.get("role") == "system"
        and isinstance(m.get("content"), str)
        and "{fresh}" in m["content"]
        for m in cleaned
    )
    R.check("当前轮视觉上下文保留", has_fresh)


def test_9_old_pseudo_toolcall_scrubbed():
    print("[测试9] 历史 assistant 中的旧伪工具调用文本被清理，轮次保留")
    from agent_eyes.core.history_clean import clean_history_for_main_model
    msgs = [
        _user_text("列出文件"),
        _assistant('好的 <tool_call name="List">x</tool_call> 完成'),
        _user_text("继续"),
    ]
    cleaned = clean_history_for_main_model(msgs)
    blob = json.dumps(cleaned, ensure_ascii=False)
    R.check("旧tool_call被清除", "<tool_call" not in blob)
    R.check("assistant轮次保留(角色)", any(m.get("role") == "assistant" for m in cleaned))


def test_10_tool_function_messages_dropped_in_disabled():
    print("[测试10] disabled 模式：tool/function 角色消息被丢弃，assistant tool_calls 被剥离")
    from agent_eyes.core.history_clean import clean_history_for_main_model
    msgs = [
        _user_text("x"),
        {"role": "assistant", "content": "ok", "tool_calls": [{"id": "1", "function": {"name": "f"}}]},
        {"role": "tool", "content": "result"},
        {"role": "function", "content": "r2"},
        _user_text("继续"),
    ]
    cleaned = clean_history_for_main_model(msgs, tool_mode="disabled")
    roles = [m.get("role") for m in cleaned if isinstance(m, dict)]
    R.check("disabled无tool角色", "tool" not in roles, str(roles))
    R.check("disabled无function角色", "function" not in roles, str(roles))
    asst = [m for m in cleaned if m.get("role") == "assistant"]
    R.check("disabled的assistant的tool_calls字段被剥离", all("tool_calls" not in m for m in asst))

    # Default (block_fake_text_only) mode: tool history is PRESERVED.
    cleaned_def = clean_history_for_main_model(msgs, tool_mode="block_fake_text_only")
    roles_def = [m.get("role") for m in cleaned_def if isinstance(m, dict)]
    R.check("默认保留tool角色", "tool" in roles_def, str(roles_def))
    R.check("默认保留function角色", "function" in roles_def, str(roles_def))
    asst_def = [m for m in cleaned_def if m.get("role") == "assistant"]
    R.check("默认保留assistant的tool_calls字段", all("tool_calls" in m for m in asst_def), str(asst_def))


def test_11_plain_text_no_old_context_injected():
    print("[测试11] 纯文本追问：历史含旧上下文，本轮不注入旧视觉上下文")
    router, vh, mh = _make_router(main_text="回答。")
    # Turn 1 with an image so a context exists.
    router.handle({"model": "agent-eyes-main-vision", "messages": [_user_img("描述这张图", _img_url(_PNG_A))]})
    v1 = vh["p"].called
    # Turn 2: plain text, no image reference.
    msgs2 = [
        _user_img("描述这张图", _img_url(_PNG_A)),
        _assistant("回答。"),
        _user_text("你能帮我做什么"),
    ]
    resp = router.handle({"model": "agent-eyes-main-vision", "messages": msgs2})
    R.check("vision未再调用", vh["p"].called == v1, f"v1={v1} now={vh['p'].called}")
    R.check("无错误", resp.error is None, str(resp.error))
    # Default mode injects NO visual context block (the no-tools constraint is
    # also not injected in block_fake_text_only mode).
    ctx_msgs = [m for m in mh["p"].last_messages if m.get("role") == "system"
                and "以下是 Agent Eyes 视觉模型" in str(m.get("content", ""))]
    R.check("未注入旧视觉上下文块", len(ctx_msgs) == 0, f"出现 {len(ctx_msgs)} 块")


# ---------------------------------------------------------------------------
# Problem 3: first-turn responsiveness (early progress hints)
# ---------------------------------------------------------------------------
def test_12_plain_text_progress_policy():
    print("[测试12] compact纯文本静默；verbose保留路由进度")
    router, vh, mh = _make_router(main_text="回答。")
    chunks = list(router.handle_stream(
        {"model": "agent-eyes-main-vision", "stream": True, "messages": [_user_text("你好")]}))
    progress = [c for c in chunks if "progress" in c]
    R.check("compact纯文本无进度", len(progress) == 0, str(progress))
    R.check("compact仍有内容输出", any("content" in c for c in chunks))

    router.settings.progress_mode = "verbose"
    verbose_chunks = list(router.handle_stream(
        {"model": "agent-eyes-main-vision", "stream": True, "messages": [_user_text("你好")]}))
    verbose_progress = [c for c in verbose_chunks if "progress" in c]
    R.check("verbose有路由进度", len(verbose_progress) >= 1, str(verbose_progress))


def test_13_image_early_hint():
    print("[测试13] 图片流式：视觉调用前有早期提示")
    router, vh, mh = _make_router(main_text="分析图。")
    chunks = list(router.handle_stream(
        {"model": "agent-eyes-main-vision", "stream": True,
         "messages": [_user_img("这是什么", _img_url(_PNG_A))]}))
    progress = [c for c in chunks if "progress" in c]
    R.check("compact无通用路由进度",
            not any("已收到请求" in c.get("progress", "") for c in progress),
            [c.get("progress") for c in progress])
    R.check("有视觉阶段提示", any("已检测到新图片" in c.get("progress", "") for c in progress),
            [c.get("progress") for c in progress])


# ---------------------------------------------------------------------------
# Vision-direct guard coverage
# ---------------------------------------------------------------------------
def test_14_vision_direct_nonstream_blocked():
    print("[测试14] vision-direct 非流式：<tool_call> 被熔断")
    bad = '<tool_call name="List">x</tool_call>'
    router, vh, mh = _make_router(vision_text=bad)
    resp = router.handle({"model": "agent-eyes-vision-direct",
                          "messages": [_user_img("看图", _img_url(_PNG_A))]})
    R.check("无错误", resp.error is None, str(resp.error))
    R.check("未泄漏name=List", 'name="List"' not in (resp.content or ""), resp.content or "")
    R.check("未泄漏</tool_call>", "</tool_call>" not in (resp.content or ""), resp.content or "")
    R.check("含熔断说明", "检测到模型试图" in (resp.content or ""), resp.content or "")


def test_15_vision_direct_stream_blocked():
    print("[测试15] vision-direct 流式：<tool_call> 被熔断，无泄漏")
    bad = '<tool_call name="WebSearch">q</tool_call>'
    router, vh, mh = _make_router(vision_text=bad)
    chunks = list(router.handle_stream(
        {"model": "agent-eyes-vision-direct", "stream": True,
         "messages": [_user_img("看图", _img_url(_PNG_A))]}))
    joined = "".join(c.get("content", "") for c in chunks if "content" in c)
    R.check("未泄漏WebSearch", 'name="WebSearch"' not in joined, joined[:200])
    R.check("未泄漏</tool_call>", "</tool_call>" not in joined, joined[:200])
    R.check("含熔断说明", "检测到模型试图" in joined, joined[:200])


def test_16_tool_result_turn_compact_is_quiet():
    print("[测试16] compact工具结果续跑：无Agent Eyes进度")
    router, vh, mh = _make_router(main_text="继续。")
    messages = [
        _user_text("列出文件"),
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "list_files", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "README.md"},
    ]
    chunks = list(router.handle_stream({
        "model": "agent-eyes-main-vision", "stream": True, "messages": messages,
    }))
    progress = [c for c in chunks if "progress" in c]
    R.check("工具续跑无进度", len(progress) == 0, str(progress))
    R.check("工具续跑仍有内容", any("content" in c for c in chunks))


def test_17_tool_result_does_not_reuse_prior_user_image():
    print("[测试17] 图片任务的工具结果续跑：历史图片不算当前轮附件")
    router, vh, mh = _make_router(main_text="继续。")
    image_message = _user_img("描述这张图", _img_url(_PNG_A))
    router.handle({"model": "agent-eyes-main-vision", "messages": [image_message]})
    vision_calls = vh["p"].called

    messages = [
        image_message,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_2",
                "type": "function",
                "function": {"name": "inspect", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "call_2", "content": "ok"},
    ]
    chunks = list(router.handle_stream({
        "model": "agent-eyes-main-vision", "stream": True, "messages": messages,
    }))
    progress = [c for c in chunks if "progress" in c]
    R.check("历史图片未触发视觉调用", vh["p"].called == vision_calls)
    R.check("历史图片未触发缓存复用提示", len(progress) == 0, str(progress))
    context_messages = [
        item for item in (mh["p"].last_messages or [])
        if item.get("role") == "system" and "视觉上下文" in str(item.get("content", ""))
    ]
    R.check("工具结果续跑未注入旧视觉上下文", len(context_messages) == 0)


def test_18_silent_and_legacy_off_suppress_visual_progress():
    print("[测试18] silent与旧off别名：正常视觉状态静默")
    for mode in ("silent", "off"):
        router, vh, mh = _make_router(main_text="分析。")
        router.settings.progress_mode = mode
        chunks = list(router.handle_stream({
            "model": "agent-eyes-main-vision",
            "stream": True,
            "messages": [_user_img("这是什么", _img_url(_PNG_A))],
        }))
        R.check(f"{mode}无正常进度", not any("progress" in c for c in chunks))
        R.check(f"{mode}仍完成视觉调用", vh["p"].called == 1)

    from agent_eyes.config.settings import Settings
    loaded = Settings.from_dict({"behavior": {"progress_mode": "off"}})
    R.check("配置off归一化为silent", loaded.progress_mode == "silent", loaded.progress_mode)


def main() -> int:
    print("Agent Eyes — 离线 伪工具调用泄漏 + 历史污染清理 测试 (不调用任何真实 API)")
    print()
    for fn in [
        test_1_midstream_tool_call_blocked,
        test_2_split_tag_across_deltas,
        test_3_no_tools_constraint_only_in_disabled,
        test_4_history_tool_protocol_no_constraint_by_default,
        test_5_attribute_name_fragments_blocked,
        test_6_old_agent_eyes_hints_scrubbed,
        test_7_old_visual_context_blocks_dropped,
        test_8_current_turn_context_preserved,
        test_9_old_pseudo_toolcall_scrubbed,
        test_10_tool_function_messages_dropped_in_disabled,
        test_11_plain_text_no_old_context_injected,
        test_12_plain_text_progress_policy,
        test_13_image_early_hint,
        test_14_vision_direct_nonstream_blocked,
        test_15_vision_direct_stream_blocked,
        test_16_tool_result_turn_compact_is_quiet,
        test_17_tool_result_does_not_reuse_prior_user_image,
        test_18_silent_and_legacy_off_suppress_visual_progress,
    ]:
        fn()
        print()
    p = Path(__file__).resolve().parent / "_offline_harden_usage.jsonl"
    if p.exists():
        p.unlink()
    return R.summary()


if __name__ == "__main__":
    sys.exit(main())
