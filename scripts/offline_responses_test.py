"""Offline tests for the /v1/responses (Codex) compatibility layer.

Runs WITHOUT any network / real model. Uses fake recording providers to verify
the Responses-API route converts requests correctly, routes by model name, and
shapes responses in a Codex-readable form — without breaking chat/completions.

Run:
    python scripts/offline_responses_test.py
or via scripts/run-offline-vision-tests.bat (runs all offline suites).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fastapi.testclient import TestClient  # noqa: E402

from agent_eyes.config.settings import Settings, ProviderConfig, NET_DIRECT  # noqa: E402
from agent_eyes.core.router import Router  # noqa: E402
from agent_eyes.logs.usage_logger import UsageLogger  # noqa: E402
from agent_eyes.core.cost import CostTracker  # noqa: E402
from agent_eyes.providers.base import ProviderCallResult, ProviderError  # noqa: E402
from agent_eyes.gateway.openai_gateway import create_app  # noqa: E402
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


class RecVision:
    """Records calls; returns a plain-text answer (direct) or JSON (context)."""
    def __init__(self, prov_cfg, *, response_text="direct answer"):
        self.response_text = response_text
        self.called = 0
        self.last_messages = None
    timeout = 5
    def generate_context(self, system_prompt, user_text, images, binding):
        self.called += 1
        return ProviderCallResult(content=self.response_text, usage={"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}, finish_reason="stop")
    def build_vision_messages(self, system_prompt, user_text, images, binding):
        return [{"role":"system","content":system_prompt},{"role":"user","content":user_text}]
    def stream(self, messages, **kw):
        self.called += 1
        yield {"content": self.response_text}
        yield {"finish_reason": "stop", "usage": {"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}}


class RecMain:
    def __init__(self, prov_cfg, *, response_text="main answer"):
        self.response_text = response_text
        self.called = 0
    timeout = 5
    def forward(self, messages, **kw):
        self.called += 1
        return ProviderCallResult(content=self.response_text, reasoning="rt", usage={"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}, finish_reason="stop")
    def forward_stream(self, messages, **kw):
        self.called += 1
        yield {"content": self.response_text}
        yield {"finish_reason": "stop", "usage": {"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}


def _make_app(vision_text="direct answer", main_text="main answer"):
    s = Settings()
    s.vision = ProviderConfig(provider="minimax", api_key="k", base_url="https://x/v1", model="MiniMax-M3", net_mode=NET_DIRECT)
    s.main = ProviderConfig(provider="deepseek", api_key="k", base_url="https://x", model="deepseek-chat", net_mode=NET_DIRECT)
    s.vision_level = "standard"
    s.log_mode = "debug"
    vh, mh = {}, {}
    def mkv(p): vh["p"] = RecVision(p, response_text=vision_text); return vh["p"]
    def mkm(p): mh["p"] = RecMain(p, response_text=main_text); return mh["p"]
    router_mod.make_vision_provider = mkv
    pipeline_mod.make_vision_provider = mkv
    router_mod.make_main_provider = mkm
    logger = UsageLogger(s, path=Path(__file__).resolve().parent / "_offline_resp_usage.jsonl")
    cost = CostTracker(s)
    router = Router(s, cost, logger)
    # wire the router into the gateway's app context
    import agent_eyes.gateway.openai_gateway as gw
    gw._ctx = type("Ctx", (), {"router": router, "cost": cost, "logger": logger, "settings": s})()
    app = create_app()
    return app, vh, mh


def _vcall(vh):
    p = vh.get("p")
    return p.called if p else 0


def _mcall(mh):
    p = mh.get("p")
    return p.called if p else 0


# ---------------------------------------------------------------------------
def test_responses_not_404():
    print("[1] /v1/responses 存在，不返回 404")
    app, vh, mh = _make_app()
    c = TestClient(app)
    r = c.post("/v1/responses", json={"model": "agent-eyes-main-vision", "input": "hi"})
    R.check("非404", r.status_code != 404, str(r.status_code))
    R.check("返回200", r.status_code == 200, str(r.status_code))


def test_responses_text_nonstream():
    print("[2] 纯文本非流式可用")
    app, vh, mh = _make_app(main_text="hello from main")
    c = TestClient(app)
    r = c.post("/v1/responses", json={"model": "agent-eyes-main-vision", "input": "say hi"})
    j = r.json()
    R.check("status=completed", j.get("status") == "completed")
    R.check("有output", bool(j.get("output")))
    text = j["output"][0]["content"][0]["text"] if j.get("output") else ""
    R.check("返回主模型文本", "main" in text, text)
    R.check("usage有值", j.get("usage", {}).get("total_tokens", 0) > 0)


def test_responses_main_route():
    print("[3] agent-eyes-main-vision 进入 main 路由")
    app, vh, mh = _make_app(main_text="main-route")
    c = TestClient(app)
    c.post("/v1/responses", json={"model": "agent-eyes-main-vision", "input": "q"})
    R.check("主模型被调用", _mcall(mh) >= 1)


def test_responses_direct_route():
    print("[4] agent-eyes-vision-direct 进入 direct 路由")
    app, vh, mh = _make_app(vision_text="direct-route")
    c = TestClient(app)
    c.post("/v1/responses", json={"model": "agent-eyes-vision-direct", "input": "q"})
    R.check("视觉模型被调用", _vcall(vh) >= 1)
    R.check("主模型不被调用", _mcall(mh) == 0)


def test_responses_instructions():
    print("[5] instructions / system prompt 被处理")
    app, vh, mh = _make_app(main_text="ok")
    c = TestClient(app)
    r = c.post("/v1/responses", json={"model": "agent-eyes-main-vision", "input": "hi", "instructions": "be brief"})
    R.check("instructions不报错", r.status_code == 200, str(r.status_code))


def test_responses_array_input():
    print("[6] 数组 input 文本能被处理")
    app, vh, mh = _make_app(main_text="array-ok")
    c = TestClient(app)
    body = {"model": "agent-eyes-main-vision",
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "array hello"}]}]}
    r = c.post("/v1/responses", json=body)
    R.check("数组input可用", r.status_code == 200, str(r.status_code))


def test_responses_tool_conversion():
    print("[6b] Responses 扁平函数工具转换为 Chat Completions 结构")
    from agent_eyes.gateway.responses import responses_request_to_chat
    converted = responses_request_to_chat({
        "model": "agent-eyes-main-vision",
        "input": "hi",
        "tools": [
            {
                "type": "function",
                "name": "shell_command",
                "description": "Run a command",
                "strict": False,
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
            {"type": "namespace", "name": "multi_agent_v1", "tools": []},
            {"type": "web_search", "external_web_access": True},
        ],
        "tool_choice": {"type": "function", "name": "shell_command"},
        "parallel_tool_calls": False,
    })
    tools = converted.get("tools", [])
    R.check("只保留兼容函数工具", len(tools) == 1, str(tools))
    R.check("函数定义已嵌套", tools[0].get("function", {}).get("name") == "shell_command")
    R.check("参数结构保留", tools[0]["function"]["parameters"].get("required") == ["command"])
    R.check("命名tool_choice已转换", converted.get("tool_choice") == {
        "type": "function", "function": {"name": "shell_command"}
    })
    R.check("parallel_tool_calls保留", converted.get("parallel_tool_calls") is False)


def test_responses_tool_result_conversion():
    print("[6c] function_call 与 function_call_output 可往返")
    from agent_eyes.gateway.responses import responses_request_to_chat
    converted = responses_request_to_chat({
        "input": [
            {
                "type": "function_call",
                "call_id": "call_read_1",
                "name": "read_file",
                "arguments": "{\"path\":\"README.md\"}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_read_1",
                "output": "file body",
            },
        ]
    })
    messages = converted["messages"]
    R.check("函数调用转为assistant工具消息", messages[0]["role"] == "assistant")
    R.check("调用编号保留", messages[0]["tool_calls"][0]["id"] == "call_read_1")
    R.check("工具结果转为tool消息", messages[1]["role"] == "tool")
    R.check("结果调用编号对应", messages[1]["tool_call_id"] == "call_read_1")
    R.check("结果正文保留", messages[1]["content"] == "file body")

    parallel = responses_request_to_chat({
        "input": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "plan"}]},
            {"type": "function_call", "call_id": "call_a", "name": "read_file", "arguments": "{}"},
            {"type": "function_call", "call_id": "call_b", "name": "run_test", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_a", "output": "ok"},
            {"type": "function_call_output", "call_id": "call_b", "output": "failed"},
        ]
    })["messages"]
    R.check("并行调用合并为一条assistant消息", len(parallel[0]["tool_calls"]) == 2)
    R.check("推理内容绑定并行调用", parallel[0]["reasoning_content"] == "plan")
    R.check("并行结果紧随调用消息", [m["tool_call_id"] for m in parallel[1:]] == ["call_a", "call_b"])


def test_responses_tool_output_nonstream():
    print("[6d] 非流式结构化工具调用不降级为文本")
    from agent_eyes.gateway.responses import shape_responses_non_stream
    resp = SimpleNamespace(
        content="",
        reasoning=None,
        usage={},
        tool_calls=[{
            "id": "call_shell_1",
            "type": "function",
            "function": {"name": "shell_command", "arguments": "{\"command\":\"pwd\"}"},
        }],
        function_call=None,
    )
    shaped = shape_responses_non_stream(resp, "agent-eyes-main-vision")
    item = shaped["output"][0]
    R.check("输出类型为function_call", item["type"] == "function_call")
    R.check("输出调用编号正确", item["call_id"] == "call_shell_1")
    R.check("输出函数名称正确", item["name"] == "shell_command")
    R.check("未伪装普通文本", not any(x.get("type") == "message" for x in shaped["output"]))


def test_responses_tool_output_stream():
    print("[6e] 流式参数分片合并并正常完成")
    from agent_eyes.gateway.responses import responses_sse_stream

    class ToolRouter:
        def resolve_route(self, request):
            return "vision_to_main"

        def handle_stream(self, request):
            yield {"tool_calls": [{
                "index": 0,
                "id": "call_write_1",
                "type": "function",
                "function": {"name": "write_", "arguments": "{\"path\":"},
            }]}
            yield {"tool_calls": [{
                "index": 0,
                "function": {"name": "file", "arguments": "\"a.txt\"}"},
            }]}
            yield {"finish_reason": "tool_calls", "usage": {}}

    raw = "".join(responses_sse_stream(
        ToolRouter(), {"messages": [{"role": "user", "content": "write"}]}, "model"
    ))
    blocks = [block for block in raw.split("\n\n") if "data: {" in block]
    events = [json.loads(block.split("data: ", 1)[1]) for block in blocks]
    completed = next(event for event in events if event["type"] == "response.completed")
    item = completed["response"]["output"][0]
    R.check("流式输出类型为function_call", item["type"] == "function_call")
    R.check("流式函数名称已合并", item["name"] == "write_file")
    R.check("流式参数已合并", item["arguments"] == "{\"path\":\"a.txt\"}")
    R.check("流式调用编号保留", item["call_id"] == "call_write_1")
    R.check("有参数完成事件", "response.function_call_arguments.done" in raw)
    R.check("有最终完成事件", "response.completed" in raw)
    R.check("完成事件先于DONE", raw.index("response.completed") < raw.index("data: [DONE]"))


def test_responses_error():
    print("[7] 错误请求返回清晰错误")
    app, vh, mh = _make_app()
    c = TestClient(app)
    r = c.post("/v1/responses", data="not json", headers={"content-type": "application/json"})
    R.check("坏JSON返回400", r.status_code == 400, str(r.status_code))
    R.check("结构化错误", "error" in r.json(), str(r.json()))


def test_chat_still_works():
    print("[8] /v1/chat/completions 旧接口仍通过")
    app, vh, mh = _make_app(main_text="chat-ok")
    c = TestClient(app)
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    R.check("chat可用", r.status_code == 200, str(r.status_code))


def test_models_still_works():
    print("[9] /v1/models 仍返回现有模型")
    app, vh, mh = _make_app()
    c = TestClient(app)
    r = c.get("/v1/models")
    ids = [m["id"] for m in r.json()["data"]]
    R.check("含main-vision", "agent-eyes-main-vision" in ids)
    R.check("含vision-direct", "agent-eyes-vision-direct" in ids)


def test_health_still_works():
    print("[10] /v1/health 仍正常")
    app, vh, mh = _make_app()
    c = TestClient(app)
    r = c.get("/v1/health")
    R.check("health 200", r.status_code == 200, str(r.status_code))


def test_responses_stream():
    print("[11] stream=true 返回完整 Responses SSE 生命周期 (原始格式)")
    app, vh, mh = _make_app(main_text="stream-text-here")
    c = TestClient(app)
    r = c.post("/v1/responses", json={"model": "agent-eyes-main-vision", "input": "go", "stream": True})
    R.check("stream 200", r.status_code == 200, str(r.status_code))
    R.check("content-type=text/event-stream", "text/event-stream" in r.headers.get("content-type", ""), r.headers.get("content-type"))
    # Parse raw SSE into blocks (separated by blank lines).
    raw = r.text
    blocks = [b for b in raw.split("\n\n") if b.strip()]
    # Every event block must have BOTH an event: line and a data: line.
    # The final "data: [DONE]" block is data-only (no event:) by design.
    # Heartbeat comment blocks (": keepalive") are also event-less by design.
    for i, b in enumerate(blocks):
        is_done = "[DONE]" in b
        is_heartbeat = b.startswith(":")
        if is_done:
            R.check(f"block{i}是data-only DONE块", b.startswith("data: "), f"block {i}: {b[:40]!r}")
        elif is_heartbeat:
            R.check(f"block{i}是heartbeat注释块", b.startswith(": keepalive"), f"block {i}: {b[:40]!r}")
        else:
            R.check(f"block{i}有event行", b.startswith("event: "), f"block {i}: {b[:40]!r}")
            R.check(f"block{i}有data行", "\ndata: " in b, f"block {i}")
    events = [b.split("\n")[0][7:] for b in blocks if b.startswith("event: ")]
    R.check("有event: response.created", "response.created" in events)
    R.check("有event: response.output_text.delta", "response.output_text.delta" in events)
    R.check("有event: response.completed", "response.completed" in events)
    # [DONE] is a data-only block (no event: line) — verify it exists as raw.
    R.check("有data: [DONE]", "data: [DONE]" in raw)
    # completed must appear BEFORE [DONE] in the raw byte stream.
    R.check("completed在DONE前(原始)", raw.index("response.completed") < raw.index("data: [DONE]"))
    # completed is the last event: block (the [DONE] block has no event: line).
    event_blocks = [b for b in blocks if b.startswith("event: ")]
    R.check("completed是最后event块", event_blocks[-1].startswith("event: response.completed"), event_blocks[-1][:40])
    # Answer text present in the stream.
    R.check("回答文本在流中", "stream-text-here" in raw)
    # delta events must carry the "type" field (Codex requirement).
    for b in blocks:
        if b.startswith("event: response.output_text.delta"):
            import json as _j
            d = _j.loads(b.split("data: ", 1)[1])
            R.check("delta有type字段", "type" in d, str(sorted(d.keys())))
            break
    # response.completed: data must have type, sequence_number, response (nested).
    for b in blocks:
        if b.startswith("event: response.completed"):
            import json as _j
            d = _j.loads(b.split("data: ", 1)[1])
            R.check("completed有type=response.completed", d.get("type") == "response.completed", str(d.get("type")))
            R.check("completed有sequence_number", "sequence_number" in d and isinstance(d["sequence_number"], int))
            R.check("completed有response字段", "response" in d)
            resp_obj = d.get("response", {})
            R.check("completed.response有output_text", resp_obj.get("output_text") == "stream-text-here", str(resp_obj.get("output_text")))
            R.check("completed.response.status=completed", resp_obj.get("status") == "completed")
            R.check("completed.response.output[0].status=completed", resp_obj.get("output", [{}])[0].get("status") == "completed")
            break


def test_responses_stream_error():
    print("[12] stream=true 失败时不突然断开，发 response.failed + [DONE]")
    s = Settings()
    s.vision = ProviderConfig(provider="minimax", api_key="k", base_url="https://x/v1", model="MiniMax-M3", net_mode=NET_DIRECT)
    s.main = ProviderConfig(provider="deepseek", api_key="sk-secret-key-1234", base_url="https://x", model="deepseek-chat", net_mode=NET_DIRECT)
    s.vision_level = "standard"
    s.log_mode = "debug"
    class FailMain:
        def __init__(self, *a, **k): pass
        timeout = 5
        def forward(self, messages, **kw):
            raise ProviderError("连接失败: provider down", status=502, kind="provider_error")
        def forward_stream(self, messages, **kw):
            raise ProviderError("连接失败: provider down", status=502, kind="provider_error")
            yield  # pragma: no cover - keep this a generator
    router_mod.make_main_provider = lambda p: FailMain()
    pipeline_mod.make_vision_provider = lambda p: FailMain()
    import agent_eyes.gateway.openai_gateway as gw
    logger = UsageLogger(s, path=Path(__file__).resolve().parent / "_offline_resp_err.jsonl")
    cost = CostTracker(s)
    router = Router(s, cost, logger)
    gw._ctx = type("Ctx", (), {"router": router, "cost": cost, "logger": logger, "settings": s})()
    app = create_app()
    c = TestClient(app)
    r = c.post("/v1/responses", json={"model": "agent-eyes-main-vision", "input": "go", "stream": True})
    events = [line[7:] for line in r.text.split("\n") if line.startswith("event: ")]
    R.check("有response.failed", "response.failed" in events, str(events))
    R.check("有DONE", "[DONE]" in r.text)
    R.check("failed在DONE前", r.text.index("response.failed") < r.text.index("[DONE]") if "response.failed" in r.text else False)
    R.check("无Key泄漏", "sk-secret" not in r.text)
    p = Path(__file__).resolve().parent / "_offline_resp_err.jsonl"
    if p.exists(): p.unlink()


def test_responses_fake_ok():
    print("[13] AGENT_EYES_RESPONSES_FAKE_OK 模式：不调 provider，返回 ok，完整生命周期")
    import os
    os.environ["AGENT_EYES_RESPONSES_FAKE_OK"] = "1"
    # reload so the env var takes effect
    import importlib
    import agent_eyes.gateway.responses as resp_mod
    importlib.reload(resp_mod)
    app, vh, mh = _make_app()
    c = TestClient(app)
    r = c.post("/v1/responses", json={"model": "agent-eyes-main-vision", "input": "hi", "stream": True})
    R.check("fake_ok 200", r.status_code == 200, str(r.status_code))
    events = [b.split("\n")[0][7:] for b in r.text.split("\n\n") if b.startswith("event: ")]
    R.check("fake_ok有created", "response.created" in events)
    R.check("fake_ok有delta", "response.output_text.delta" in events)
    R.check("fake_ok有completed", "response.completed" in events)
    R.check("fake_ok有DONE", "data: [DONE]" in r.text)
    R.check("fake_ok文本是ok", '"ok"' in r.text)
    # providers NOT called in fake_ok mode
    R.check("fake_ok未调vision", _vcall(vh) == 0)
    R.check("fake_ok未调main", _mcall(mh) == 0)
    del os.environ["AGENT_EYES_RESPONSES_FAKE_OK"]
    importlib.reload(resp_mod)


def test_responses_heartbeat():
    print("[14] 慢 provider 期间发送 heartbeat 保活，completed 仍在 DONE 前")
    import time, os
    os.environ.pop("AGENT_EYES_RESPONSES_FAKE_OK", None)
    import importlib
    import agent_eyes.gateway.responses as resp_mod
    importlib.reload(resp_mod)
    s = Settings()
    s.vision = ProviderConfig(provider="minimax", api_key="k", base_url="https://x/v1", model="MiniMax-M3", net_mode=NET_DIRECT)
    s.main = ProviderConfig(provider="deepseek", api_key="k", base_url="https://x", model="deepseek-chat", net_mode=NET_DIRECT)
    s.vision_level = "standard"
    s.log_mode = "debug"
    class SlowMain:
        def __init__(self, *a, **k): pass
        timeout = 60
        def forward(self, messages, **kw):
            time.sleep(2.5)
            return ProviderCallResult(content="slow-ok", usage={"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}, finish_reason="stop")
        def forward_stream(self, messages, **kw):
            time.sleep(2.5)
            yield {"content": "slow-ok"}
            yield {"finish_reason": "stop", "usage": {"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}
    router_mod.make_main_provider = lambda p: SlowMain()
    pipeline_mod.make_vision_provider = lambda p: SlowMain()
    import agent_eyes.gateway.openai_gateway as gw
    logger = UsageLogger(s, path=Path(__file__).resolve().parent / "_offline_hb.jsonl")
    cost = CostTracker(s)
    router = Router(s, cost, logger)
    gw._ctx = type("Ctx", (), {"router": router, "cost": cost, "logger": logger, "settings": s})()
    app = create_app()
    c = TestClient(app)
    r = c.post("/v1/responses", json={"model": "agent-eyes-main-vision", "input": "hi", "stream": True})
    R.check("heartbeat 200", r.status_code == 200, str(r.status_code))
    R.check("有heartbeat保活", ": keepalive" in r.text)
    R.check("有created", "event: response.created" in r.text)
    R.check("有completed", "event: response.completed" in r.text)
    R.check("有DONE", "data: [DONE]" in r.text)
    R.check("completed在DONE前", r.text.index("response.completed") < r.text.index("data: [DONE]"))
    R.check("回答文本在流中", "slow-ok" in r.text)
    p = Path(__file__).resolve().parent / "_offline_hb.jsonl"
    if p.exists(): p.unlink()


def test_responses_repeated_requests():
    print("[15] 连续请求保持独立并各自完整结束")
    app, vh, mh = _make_app(main_text="repeat-ok")
    c = TestClient(app)
    response_ids = []
    for i in range(3):
        r = c.post("/v1/responses", json={"model": "agent-eyes-main-vision", "input": f"turn-{i}"})
        j = r.json()
        response_ids.append(j.get("id"))
        R.check(f"第{i + 1}轮200", r.status_code == 200, str(r.status_code))
        R.check(f"第{i + 1}轮completed", j.get("status") == "completed")
        R.check(f"第{i + 1}轮文本独立", j.get("output", [{}])[0].get("content", [{}])[0].get("text") == "repeat-ok")
    R.check("三轮response id不同", len(set(response_ids)) == 3, str(response_ids))


def test_responses_does_not_persist_raw_request():
    print("[16] Responses 默认不持久化完整原始请求")
    import tempfile
    import agent_eyes.config.storage as storage_mod
    original = storage_mod.default_data_dir
    with tempfile.TemporaryDirectory() as td:
        storage_mod.default_data_dir = lambda: Path(td)
        try:
            app, vh, mh = _make_app(main_text="privacy-ok")
            r = TestClient(app).post(
                "/v1/responses",
                json={"model": "agent-eyes-main-vision", "input": "private prompt"},
            )
            R.check("隐私请求返回200", r.status_code == 200, str(r.status_code))
            R.check("未创建codex_raw_request.json", not (Path(td) / "codex_raw_request.json").exists())
        finally:
            storage_mod.default_data_dir = original


def main() -> int:
    print("Agent Eyes — 离线 Responses API 兼容测试 (不调用任何真实 API)")
    print()
    test_responses_not_404()
    print()
    test_responses_text_nonstream()
    print()
    test_responses_main_route()
    print()
    test_responses_direct_route()
    print()
    test_responses_instructions()
    print()
    test_responses_array_input()
    print()
    test_responses_tool_conversion()
    print()
    test_responses_tool_result_conversion()
    print()
    test_responses_tool_output_nonstream()
    print()
    test_responses_tool_output_stream()
    print()
    test_responses_error()
    print()
    test_chat_still_works()
    print()
    test_models_still_works()
    print()
    test_health_still_works()
    print()
    test_responses_stream()
    print()
    test_responses_stream_error()
    print()
    test_responses_fake_ok()
    print()
    test_responses_heartbeat()
    print()
    test_responses_repeated_requests()
    print()
    test_responses_does_not_persist_raw_request()
    p = Path(__file__).resolve().parent / "_offline_resp_usage.jsonl"
    if p.exists():
        p.unlink()
    return R.summary()


if __name__ == "__main__":
    sys.exit(main())
