"""Offline vision-output regression tests for Agent Eyes.

Runs WITHOUT any network / real model / gateway. It feeds a set of fake vision
model outputs (covering the realistic shapes MiniMax-like models produce) into
the Core parser (agent_eyes.core.overreach.inspect) and asserts the parser /
cleaner / partial-recovery / logging behaves correctly.

Why this exists: real image tests burn MiniMax + main-model quota. The risky
part to regression-test is *Agent Eyes' handling* of vision output, not the
vision model itself. So we fake the outputs and check the handling.

Run:
    python scripts/offline_vision_parser_test.py
or double-click:
    scripts/run-offline-vision-tests.bat
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

# Make the package importable whether run from project root or scripts/ dir.
_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from agent_eyes.core.overreach import (  # noqa: E402
    EK_EMPTY_VISION_OUTPUT,
    EK_JSON_PARSE_FAILED,
    EK_NON_VISUAL_OUTPUT,
    EK_OUTPUT_TRUNCATED,
    EK_PARTIAL_VISUAL_CONTEXT,
    EK_SUCCESS,
    WK_NON_JSON_FALLBACK,
    WK_NONE,
    WK_OVERREACH_CLEANED,
    WK_PARTIAL_VISUAL_CONTEXT,
    WK_TRUNCATED_BUT_RECOVERED,
    inspect,
)
from agent_eyes.config.settings import Settings  # noqa: E402
from agent_eyes.logs.usage_logger import UsageLogger  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal assert harness (no pytest dependency — keeps the BAT simple).
# ---------------------------------------------------------------------------
class Reporter:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def check(self, category: str, name: str, condition: bool, detail: str = "") -> None:
        if condition:
            self.passed += 1
            print(f"  [PASS] {name}")
        else:
            self.failed += 1
            msg = f"{category} / {name}" + (f" — {detail}" if detail else "")
            self.failures.append(msg)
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


def run_category(num: int, title: str, fn) -> None:
    print()
    print(f"[{num}] {title}")
    fn()


# ---------------------------------------------------------------------------
# 1. 标准 JSON 输出
# ---------------------------------------------------------------------------
def cat1_standard_json():
    raw = json.dumps({
        "visual_summary": "一张配置界面截图",
        "visible_evidence": ["顶部有标题", "底部有启动按钮"],
        "readable_text": ["Agent Eyes", "启动本地网关"],
        "spatial_or_structural_context": ["上下两栏布局"],
        "task_relevant_observations": ["按钮位于右下"],
        "uncertain_parts": ["按钮具体文案略模糊"],
        "handoff_to_main_model": ["关注按钮状态"],
    }, ensure_ascii=False)
    r = inspect(raw)
    R.check("1", "标准JSON解析成功", r.usable and r.error_kind == EK_SUCCESS)
    R.check("1", "无警告", r.warning_kind == WK_NONE)
    R.check("1", "字段完整", r.packet is not None and bool(r.packet.get("readable_text")))


# ---------------------------------------------------------------------------
# 2. Markdown / wrapper / extra text 干扰
# ---------------------------------------------------------------------------
def cat2_markdown_wrapper():
    # 2a ```json 包裹
    r = inspect('```json\n{"visual_summary":"x","visible_evidence":["a"]}\n```')
    R.check("2", "```json包裹可提取", r.usable and r.error_kind == EK_SUCCESS, r.error_kind)
    R.check("2", "检测到代码块", r.had_codeblock)

    # 2b 普通 ``` 代码块
    r = inspect('```\n{"visual_summary":"y","visible_evidence":["b"]}\n```')
    R.check("2", "普通代码块可提取", r.usable and r.error_kind == EK_SUCCESS, r.error_kind)

    # 2c JSON 前后有解释文字
    r = inspect('好的，以下是结果：\n{"visual_summary":"z","visible_evidence":["c"]}\n以上是分析。')
    R.check("2", "前后废话可提取", r.usable and r.error_kind == EK_SUCCESS, r.error_kind)

    # 2d --- 分隔线
    r = inspect('---\n{"visual_summary":"w","visible_evidence":["d"]}\n---')
    R.check("2", "分隔线干扰可提取", r.usable and r.error_kind == EK_SUCCESS, r.error_kind)

    # 2e 混在 Markdown 列表里
    r = inspect('- 结果如下：\n{"visual_summary":"v","visible_evidence":["e"]}\n- 结束')
    R.check("2", "混在列表中可提取", r.usable and r.error_kind == EK_SUCCESS, r.error_kind)


# ---------------------------------------------------------------------------
# 3. JSON 结构轻微异常
# ---------------------------------------------------------------------------
def cat3_light_anomaly():
    # 3a 字段缺失（缺 spatial 和 handoff）
    r = inspect('{"visual_summary":"x","visible_evidence":["a"],"readable_text":["t"]}')
    R.check("3", "字段缺失可归一化", r.usable, r.error_kind)
    R.check("3", "缺失字段补空", r.packet is not None and r.packet.get("spatial_or_structural_context") == [])

    # 3b readable_text 是字符串而非数组
    r = inspect('{"visual_summary":"x","readable_text":"just a string"}')
    R.check("3", "字符串转数组", r.usable and r.packet.get("readable_text") == ["just a string"], str(r.packet.get("readable_text")))

    # 3c 尾随逗号
    r = inspect('{"visual_summary":"x","visible_evidence":["a"],}')
    R.check("3", "尾随逗号容错", r.usable, r.error_kind)

    # 3d 数组字段为 null
    r = inspect('{"visual_summary":"x","visible_evidence":null,"readable_text":["t"]}')
    R.check("3", "null数组归一化", r.usable and r.packet.get("visible_evidence") == [], str(r.packet.get("visible_evidence")))


# ---------------------------------------------------------------------------
# 4. JSON 被截断
# ---------------------------------------------------------------------------
def cat4_truncated():
    # 4a 截断在数组中间，但 visual_summary + 部分数组已可用
    raw = '{"visual_summary":"一个复杂的信息图","visible_evidence":["多个图表","KPI卡片","流程图'
    r = inspect(raw)
    R.check("4", "截断可partial降级", r.usable, r.error_kind)
    R.check("4", "partial标记", r.partial or r.warning_kind in (WK_PARTIAL_VISUAL_CONTEXT, WK_TRUNCATED_BUT_RECOVERED))
    R.check("4", "uncertain标注不完整", r.packet is not None and any("不完整" in s for s in r.packet.get("uncertain_parts", [])))

    # 4b 截断到几乎什么都没有（只有半个 key）→ 应失败
    raw = '{"visua'
    r = inspect(raw)
    R.check("4", "严重截断失败", not r.usable, r.error_kind)


# ---------------------------------------------------------------------------
# 5. 非 JSON 但内容有用
# ---------------------------------------------------------------------------
def cat5_non_json_useful():
    r = inspect("我看到这是一张 Agent Eyes 的配置界面，里面有启动网关、模型测试和日志信息。")
    R.check("5", "非JSON有用→partial包装", r.usable, r.error_kind)
    R.check("5", "non_json_fallback警告", r.warning_kind == WK_NON_JSON_FALLBACK, r.warning_kind)
    R.check("5", "兜底说明在uncertain", r.packet is not None and any("非结构化" in s for s in r.packet.get("uncertain_parts", [])))
    R.check("5", "原文进visual_summary", r.packet is not None and "配置界面" in r.packet.get("visual_summary", ""))


# ---------------------------------------------------------------------------
# 6. 非 JSON 且内容无用
# ---------------------------------------------------------------------------
def cat6_non_json_useless():
    # 6a 空字符串
    R.check("6", "空输出→empty", inspect("").error_kind == EK_EMPTY_VISION_OUTPUT)

    # 6b 拒绝
    R.check("6", "拒绝文本→non_visual_output", inspect("抱歉，我无法处理这个请求。").error_kind == EK_NON_VISUAL_OUTPUT)

    # 6c API 报错
    R.check("6", "API错误→non_visual_output", inspect("API error: invalid request").error_kind == EK_NON_VISUAL_OUTPUT)

    # 6d 网络超时
    R.check("6", "超时→non_visual_output", inspect("network timeout").error_kind == EK_NON_VISUAL_OUTPUT)

    # 6e 无意义短文本
    r = inspect("asdf jkl")
    R.check("6", "无意义文本→失败且不usable", not r.usable, r.error_kind)


# ---------------------------------------------------------------------------
# 7. 图片原文包含"建议/应该/根因/修复"等词（不误判越权）
# ---------------------------------------------------------------------------
def cat7_image_text_not_overreach():
    raw = json.dumps({
        "visual_summary": "一张报错截图",
        "visible_evidence": ["红色错误弹窗"],
        "readable_text": ["建议开启本地网关", "根因分析：连接失败", "修复步骤：1.重启", "应该填写 API Key"],
        "spatial_or_structural_context": [],
        "task_relevant_observations": [],
        "uncertain_parts": [],
        "handoff_to_main_model": [],
    }, ensure_ascii=False)
    r = inspect(raw)
    R.check("7", "图片原文不触发越权", not r.overreach_cleaned, r.warning_kind)
    R.check("7", "readable_text完整保留", r.packet is not None and len(r.packet.get("readable_text", [])) == 4, str(r.packet.get("readable_text")))
    R.check("7", "无越权警告", r.warning_kind == WK_NONE, r.warning_kind)


# ---------------------------------------------------------------------------
# 8. 模型主动越权（清洗字段，保留客观证据）
# ---------------------------------------------------------------------------
def cat8_model_overreach():
    raw = json.dumps({
        "visual_summary": "一张配置截图",
        "visible_evidence": ["启动按钮", "日志面板"],
        "readable_text": ["Agent Eyes"],
        "spatial_or_structural_context": ["上下布局"],
        "task_relevant_observations": ["根因一定是 API Key 错误"],
        "uncertain_parts": [],
        "handoff_to_main_model": ["你应该立即修改代码并重启服务", "修复步骤：1.改配置 2.重启"],
    }, ensure_ascii=False)
    r = inspect(raw)
    R.check("8", "越权被清洗", r.overreach_cleaned, r.warning_kind)
    R.check("8", "overreach_cleaned警告", r.warning_kind == WK_OVERREACH_CLEANED, r.warning_kind)
    R.check("8", "客观字段保留", r.packet is not None and bool(r.packet.get("visible_evidence")) and bool(r.packet.get("readable_text")))
    R.check("8", "越权字段被清空", r.packet is not None and r.packet.get("handoff_to_main_model") == [], str(r.packet.get("handoff_to_main_model")))
    R.check("8", "结果仍usable", r.usable)


# ---------------------------------------------------------------------------
# 9. 中文日志和字段稳定性
# ---------------------------------------------------------------------------
def cat9_log_stability():
    # Use a temp log file so we don't touch the user's real usage.jsonl.
    tmp = Path(tempfile.gettempdir()) / "ae_offline_test_usage.jsonl"
    if tmp.exists():
        tmp.unlink()
    s = Settings()
    s.log_mode = "debug"
    logger = UsageLogger(s, path=tmp)

    # Simulate a vision call with a Chinese message + partial.
    from agent_eyes.core.cost import CallCost
    call = CallCost(
        role="vision", provider="minimax", model="MiniMax-M3",
        prompt_tokens=5, completion_tokens=10, total_tokens=15,
        cost_cny=0.035, had_image=True, vision_level="low", success=True,
        error_kind=EK_PARTIAL_VISUAL_CONTEXT,
        warning_kind=WK_TRUNCATED_BUT_RECOVERED,
        message="视觉上下文可能不完整，部分内容来自容错解析。",
        partial=True,
    )
    logger.log_call(call, visual_context={"visual_summary": "测试中文"})
    logger.log_call(call)  # second line

    raw = tmp.read_bytes()
    # 9a UTF-8 valid
    try:
        text = raw.decode("utf-8")
        R.check("9", "UTF-8写入合法", True)
    except UnicodeDecodeError:
        R.check("9", "UTF-8写入合法", False, "decode failed")
        tmp.unlink()
        return

    lines = [l for l in text.strip().split("\n") if l.strip()]
    R.check("9", "写入了2条", len(lines) == 2, f"got {len(lines)}")

    e = json.loads(lines[0])
    # 9b error_kind 纯 ASCII 英文枚举
    R.check("9", "error_kind英文枚举", all(ord(c) < 128 for c in e["error_kind"]), e["error_kind"])
    # 9c 中文在 message 且不乱码
    R.check("9", "中文message不乱码", "不完整" in e["message"], e["message"])
    # 9d warning_kind 字段存在且英文
    R.check("9", "warning_kind字段", e["warning_kind"] == WK_TRUNCATED_BUT_RECOVERED, e.get("warning_kind"))
    # 9e partial 字段
    R.check("9", "partial字段", e["partial"] is True)
    # 9f 无 API Key 泄漏（写入的 message/visual_context 不含 key）
    R.check("9", "无Key泄漏", "sk-" not in text and "api_key" not in text.lower())
    # 9g ensure_ascii=False 验证：文件含中文字符（而非 \uXXXX）
    has_raw_cn = any(0x4e00 <= ord(c) <= 0x9fff for c in text)
    R.check("9", "ensure_ascii=False中文原样", has_raw_cn)

    # 9h read_recent 读回不乱码
    entries = logger.read_recent(limit=10)
    R.check("9", "read_recent不乱码", len(entries) == 2 and "不完整" in entries[0].get("message", ""))

    tmp.unlink()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    print("Agent Eyes — 离线视觉输出回归测试 (不调用任何真实 API)")
    print(f"项目根: {_ROOT}")
    print()

    run_category(1, "标准 JSON 输出", cat1_standard_json)
    run_category(2, "Markdown / wrapper / extra text 干扰", cat2_markdown_wrapper)
    run_category(3, "JSON 结构轻微异常", cat3_light_anomaly)
    run_category(4, "JSON 被截断", cat4_truncated)
    run_category(5, "非 JSON 但内容有用", cat5_non_json_useful)
    run_category(6, "非 JSON 且内容无用", cat6_non_json_useless)
    run_category(7, "图片原文含建议/根因/修复 (不误判越权)", cat7_image_text_not_overreach)
    run_category(8, "模型主动越权 (清洗字段保留客观证据)", cat8_model_overreach)
    run_category(9, "中文日志和字段稳定性", cat9_log_stability)

    return R.summary()


if __name__ == "__main__":
    sys.exit(main())
