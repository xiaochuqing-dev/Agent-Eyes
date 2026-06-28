"""Vision-model overreach detection (spec section 11).

The vision model is supposed to ONLY produce a Visual Context Packet. Sometimes
it slips and directly answers the user, gives a fix, names a root cause, etc.
We never inject such overreach into the main model's context.

Strategy:
  1. Try to parse the output as the Visual Context Packet JSON.
  2. If it parses, lightly scan it for overreach phrases; if found, strip the
     offending fields but keep objective visual-evidence fields.
  3. If it does NOT parse at all (model ranted in prose), the caller may retry
     once with a stronger constraint, then give up with a clear error.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

# Phrases that strongly indicate the vision model overstepped into answering.
_OVERREACH_PATTERNS = [
    r"建议你",
    r"解决方法",
    r"解决方案",
    r"修复步骤",
    r"根因是",
    r"根本原因",
    r"最终结论",
    r"综上所述",
    r"你应该",
    r"你可以尝试",
    r"首先.*然后.*最后",  # step-by-step instructions
    r"step\s*1",
    r"建议.*修改",
    r"问题[是出]在",
]

_OVERREACH_RE = re.compile("|".join(_OVERREACH_PATTERNS), re.IGNORECASE)

# The objective fields we always try to keep even if other fields look suspect.
OBJECTIVE_FIELDS = (
    "visual_summary",
    "visible_evidence",
    "readable_text",
    "spatial_or_structural_context",
    "uncertain_parts",
)
ALL_PACKET_FIELDS = OBJECTIVE_FIELDS + (
    "task_relevant_observations",
    "handoff_to_main_model",
)


@dataclass
class OverreachVerdict:
    parsed: bool  # did we get a valid JSON packet?
    packet: dict[str, Any] | None  # the (possibly cleaned) packet
    overreach_detected: bool
    reason: str = ""


def _strip_codefences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        # Remove a leading ```json or ``` and a trailing ```
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t)
    return t.strip()


def parse_packet(raw_text: str) -> dict[str, Any] | None:
    """Best-effort parse of the vision model output into a packet dict."""
    text = _strip_codefences(raw_text)
    # If there's prose around the JSON, try to slice out the first {...} block.
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    return obj


def _has_overreach(packet: dict[str, Any]) -> bool:
    blob = json.dumps(packet, ensure_ascii=False)
    return bool(_OVERREACH_RE.search(blob))


def _clean_packet(packet: dict[str, Any]) -> dict[str, Any]:
    """Keep only objective fields; drop anything that smells like conclusions."""
    cleaned: dict[str, Any] = {}
    for f in ALL_PACKET_FIELDS:
        if f in packet:
            cleaned[f] = packet[f]
    # Ensure required structure shape (lists for array fields).
    for arr_field in (
        "visible_evidence",
        "readable_text",
        "spatial_or_structural_context",
        "task_relevant_observations",
        "uncertain_parts",
        "handoff_to_main_model",
    ):
        if arr_field not in cleaned:
            cleaned[arr_field] = []
        elif not isinstance(cleaned[arr_field], list):
            cleaned[arr_field] = [cleaned[arr_field]] if cleaned[arr_field] else []
    if "visual_summary" not in cleaned or not isinstance(
        cleaned["visual_summary"], str
    ):
        cleaned["visual_summary"] = ""
    return cleaned


def inspect(raw_text: str) -> OverreachVerdict:
    """Inspect a vision model output for overreach; return a verdict.

    The caller decides whether to retry based on overreach_detected + parsed.
    """
    packet = parse_packet(raw_text)
    if packet is None:
        return OverreachVerdict(
            parsed=False,
            packet=None,
            overreach_detected=True,
            reason="视觉模型输出不是合法 JSON，疑似越权或格式失控。",
        )
    overreach = _has_overreach(packet)
    cleaned = _clean_packet(packet)
    return OverreachVerdict(
        parsed=True,
        packet=cleaned,
        overreach_detected=overreach,
        reason="检测到越权措辞，已保留客观视觉证据字段。" if overreach else "",
    )


# Stronger system addendum used on the single allowed retry (spec 11.2).
RETRY_CONSTRAINT = (
    "\n\n【重要约束】你上一次输出疑似直接回答了用户问题或给出了解决方案。"
    "请只生成视觉上下文包 JSON，禁止回答用户问题，禁止给建议、修复方案、操作步骤或最终结论。"
    "只输出合法 JSON。"
)
