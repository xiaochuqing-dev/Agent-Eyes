"""Vision-model output parsing + overreach detection (spec fix sections 4/5/6).

Two concerns live here, both hardened in this fix:

1. **JSON parsing tolerance.** Vision models don't always return clean JSON.
   We strip code fences, slice out the first JSON object, and when a truncated
   payload still has usable fields we build a *partial visual context* instead
   of failing outright.

2. **Context-aware overreach detection.** The old approach banned keywords like
   "建议/解决/修复" anywhere — which wrongly flagged *image text quoted into
   readable_text*. The new rule: those words are fine inside objective fields
   (visual_summary / visible_evidence / readable_text / spatial_... /
   uncertain_parts). Overreach is ONLY when the vision model steps outside the
   image and gives its own advice/solution/root-cause/conclusion inside
   ``task_relevant_observations`` or ``handoff_to_main_model``. When that
   happens we *clean* those fields (drop the offending entries) and keep the
   objective evidence, rather than discarding the whole result.

Error reporting uses stable English enum ``error_kind`` values; Chinese
explanation goes in ``message``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Stable English enums for logging (spec fix section 7). Never Chinese long
# sentences in error_kind.
# ---------------------------------------------------------------------------
# error_kind values
EK_SUCCESS = "success"
EK_JSON_PARSE_FAILED = "json_parse_failed"
EK_OUTPUT_TRUNCATED = "output_truncated"
EK_OVERREACH_DETECTED = "overreach_detected"
EK_EMPTY_VISION_OUTPUT = "empty_vision_output"
EK_PROVIDER_ERROR = "provider_error"
EK_PARTIAL_VISUAL_CONTEXT = "partial_visual_context"
EK_UNKNOWN_ERROR = "unknown_error"

# warning_kind values (non-fatal)
WK_NONE = "none"
WK_PARTIAL_VISUAL_CONTEXT = "partial_visual_context"
WK_OVERREACH_CLEANED = "overreach_cleaned"
WK_TRUNCATED_BUT_RECOVERED = "truncated_but_recovered"

# Fields that are pure objective visual evidence — always kept, even if some
# smell like "建议/修复" because they may be quoting image text.
OBJECTIVE_FIELDS = (
    "visual_summary",
    "visible_evidence",
    "readable_text",
    "spatial_or_structural_context",
    "uncertain_parts",
)
# Fields where the vision model is allowed to editorialize toward the main
# model — overreach lives here.
EDITORIAL_FIELDS = (
    "task_relevant_observations",
    "handoff_to_main_model",
)
ALL_PACKET_FIELDS = OBJECTIVE_FIELDS + EDITORIAL_FIELDS

# Phrases that indicate the vision model is *giving its own* advice/solution,
# as opposed to quoting image text. Used ONLY against editorial fields.
_OVERREACH_PATTERNS = [
    r"建议你",
    r"建议.*修改",
    r"建议.*重启",
    r"解决方法",
    r"解决方案",
    r"修复步骤",
    r"操作步骤",
    r"首先.*然后.*最后",
    r"step\s*1",
    r"根因是",
    r"根本原因",
    r"最终结论",
    r"综上所述",
    r"你应该",
    r"你可以尝试",
    r"问题[是出]在",
]
_OVERREACH_RE = re.compile("|".join(_OVERREACH_PATTERNS), re.IGNORECASE)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*", re.IGNORECASE)


@dataclass
class ParseResult:
    """Outcome of parsing + overreach inspection of one vision-model output."""

    packet: dict[str, Any] | None  # cleaned packet, or None if unusable
    error_kind: str  # English enum
    warning_kind: str  # English enum, WK_NONE if no warning
    message: str  # Chinese explanation (safe to log)
    partial: bool = False  # true if built from a partial/truncated payload
    parse_error_detail: str = ""  # debug-only detail
    had_codeblock: bool = False
    overreach_cleaned: bool = False

    @property
    def usable(self) -> bool:
        """A packet is usable if we have at least visual_summary + one array."""
        if not self.packet:
            return False
        if not isinstance(self.packet.get("visual_summary"), str):
            return False
        has_array = any(
            isinstance(self.packet.get(f), list) and self.packet.get(f)
            for f in ALL_PACKET_FIELDS
        )
        return bool(self.packet.get("visual_summary")) or has_array


# ---------------------------------------------------------------------------
# JSON parsing (spec fix section 4)
# ---------------------------------------------------------------------------
def _strip_codefences(text: str) -> tuple[str, bool]:
    """Remove ``` / ```json fences. Returns (cleaned_text, had_codeblock)."""
    t = text.strip()
    had = bool(_CODE_FENCE_RE.search(t))
    if had:
        t = _CODE_FENCE_RE.sub("", t)
        # Remove a trailing ``` if present
        t = re.sub(r"```\s*$", "", t)
    return t.strip(), had


def _find_first_json_object(text: str) -> tuple[str | None, int, int]:
    """Return (json_substr, start, end) of the first balanced {...} block, or
    (None, -1, -1) if none found. Handles nested braces."""
    start = text.find("{")
    if start == -1:
        return None, -1, -1
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1], start, i + 1
    # Unbalanced — return the slice we have (truncated) for partial recovery.
    return text[start:], start, len(text)


def _looks_truncated(raw_text: str, json_substr: str) -> bool:
    """Heuristic: did the output likely hit max_output and get cut off?"""
    if not json_substr:
        return False
    # No closing brace, or ends mid-token.
    if not json_substr.rstrip().endswith("}"):
        return True
    # Trailing comma before the end is a classic truncation/generation artifact.
    stripped = json_substr.rstrip()
    if stripped.endswith(",") or stripped.endswith(',"'):
        return True
    return False


def _coerce_packet(obj: Any) -> dict[str, Any] | None:
    """Normalize a parsed JSON value into a packet dict shape."""
    if not isinstance(obj, dict):
        return None
    packet: dict[str, Any] = {}
    for f in ALL_PACKET_FIELDS:
        v = obj.get(f)
        if f == "visual_summary":
            packet[f] = v if isinstance(v, str) else ""
        else:
            if v is None:
                packet[f] = []
            elif isinstance(v, list):
                packet[f] = [str(x) for x in v if x is not None and str(x).strip()]
            elif isinstance(v, str):
                packet[f] = [v] if v.strip() else []
            else:
                packet[f] = [str(v)]
    return packet


def _partial_from_truncated(json_substr: str) -> dict[str, Any] | None:
    """Try to recover a partial packet from a truncated JSON string.

    Strategy: walk key-by-key extracting ``"key": value`` pairs we can read,
    tolerating missing closing brackets. Falls back to regex field scraping.
    """
    recovered: dict[str, Any] = {f: ([] if f != "visual_summary" else "") for f in ALL_PACKET_FIELDS}
    found_any = False

    # Try a best-effort regex scan for string-array fields and the summary.
    # visual_summary: "..."
    m = re.search(r'"visual_summary"\s*:\s*"((?:[^"\\]|\\.)*)"', json_substr)
    if m:
        recovered["visual_summary"] = m.group(1).encode("utf-8", "ignore").decode("unicode_escape", "ignore")
        found_any = True

    for f in ALL_PACKET_FIELDS:
        if f == "visual_summary":
            continue
        # Match "field": [ ... ] even if the closing ] is missing — grab until
        # the next field key or end.
        m = re.search(rf'"{re.escape(f)}"\s*:\s*\[(.*?)(?:,?\s*"\w+"\s*:|$)', json_substr, re.DOTALL)
        if m:
            inner = m.group(1)
            # Extract quoted strings from the inner text.
            items = re.findall(r'"((?:[^"\\]|\\.)*)"', inner)
            items = [s for s in items if s.strip()]
            if items:
                recovered[f] = items[:8]
                found_any = True

    return recovered if found_any else None


# ---------------------------------------------------------------------------
# Overreach inspection (spec fix section 5)
# ---------------------------------------------------------------------------
def _field_overreach(value: Any) -> bool:
    """True if an editorial field's text contains the model giving its own advice."""
    if isinstance(value, list):
        return any(_OVERREACH_RE.search(str(x)) for x in value)
    if isinstance(value, str):
        return bool(_OVERREACH_RE.search(value))
    return False


def _clean_editorial(packet: dict[str, Any]) -> int:
    """Drop overreach entries from editorial fields; return count removed."""
    removed = 0
    for f in EDITORIAL_FIELDS:
        vals = packet.get(f)
        if not isinstance(vals, list):
            continue
        kept = []
        for v in vals:
            if _field_overreach(v):
                removed += 1
            else:
                kept.append(v)
        packet[f] = kept
    return removed


def _has_required_shape(packet: dict[str, Any]) -> bool:
    """Spec fix 6.1: need visual_summary + at least one non-empty array field."""
    has_summary = bool(packet.get("visual_summary"))
    has_array = any(
        isinstance(packet.get(f), list) and packet.get(f)
        for f in ALL_PACKET_FIELDS
    )
    return has_summary or has_array


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def inspect(raw_text: str) -> ParseResult:
    """Parse + inspect a vision-model output. Never raises.

    Returns a :class:`ParseResult` describing whether the output is usable,
    whether it was partial, whether overreach was cleaned, and stable enums.
    """
    if not raw_text or not raw_text.strip():
        return ParseResult(
            packet=None,
            error_kind=EK_EMPTY_VISION_OUTPUT,
            warning_kind=WK_NONE,
            message="视觉模型输出为空。",
            parse_error_detail="empty output",
        )

    cleaned_text, had_codeblock = _strip_codefences(raw_text)
    json_substr, _start, _end = _find_first_json_object(cleaned_text)

    if json_substr is None:
        return ParseResult(
            packet=None,
            error_kind=EK_JSON_PARSE_FAILED,
            warning_kind=WK_NONE,
            message="视觉模型输出中未找到 JSON 对象。",
            parse_error_detail="no_json_object_found",
            had_codeblock=had_codeblock,
        )

    truncated = _looks_truncated(cleaned_text, json_substr)

    # Try a full JSON parse first.
    packet = None
    parse_detail = ""
    try:
        obj = json.loads(json_substr)
        packet = _coerce_packet(obj)
    except json.JSONDecodeError as exc:
        parse_detail = f"json_decode_error: {exc.msg} at pos {exc.pos}"

    # Full parse succeeded.
    if packet is not None:
        # Overreach check on editorial fields only (spec 5.3).
        removed = _clean_editorial(packet)
        overreach_cleaned = removed > 0
        if not _has_required_shape(packet):
            return ParseResult(
                packet=None,
                error_kind=EK_JSON_PARSE_FAILED,
                warning_kind=WK_NONE,
                message="视觉模型输出缺少必要字段（visual_summary 或数组字段）。",
                parse_error_detail="missing_required_fields",
                had_codeblock=had_codeblock,
            )
        warning = WK_OVERREACH_CLEANED if overreach_cleaned else WK_NONE
        msg = "部分视觉上下文字段因疑似越权已被清洗。" if overreach_cleaned else "视觉上下文解析成功。"
        return ParseResult(
            packet=packet,
            error_kind=EK_SUCCESS,
            warning_kind=warning,
            message=msg,
            overreach_cleaned=overreach_cleaned,
            had_codeblock=had_codeblock,
        )

    # Full parse failed — attempt partial recovery from a truncated payload
    # (spec fix section 4.5 / 6).
    partial_packet = _partial_from_truncated(json_substr)
    if partial_packet is not None and _has_required_shape(partial_packet):
        _clean_editorial(partial_packet)
        uncertain = partial_packet.get("uncertain_parts", [])
        if not isinstance(uncertain, list):
            uncertain = []
        uncertain.append("视觉上下文可能不完整，部分内容来自容错解析。")
        partial_packet["uncertain_parts"] = uncertain
        wk = WK_TRUNCATED_BUT_RECOVERED if truncated else WK_PARTIAL_VISUAL_CONTEXT
        return ParseResult(
            packet=partial_packet,
            error_kind=EK_PARTIAL_VISUAL_CONTEXT,
            warning_kind=wk,
            message="视觉上下文可能不完整，部分内容来自容错解析。",
            partial=True,
            parse_error_detail=parse_detail or "truncated_json",
            had_codeblock=had_codeblock,
        )

    # Completely unusable.
    if truncated:
        return ParseResult(
            packet=None,
            error_kind=EK_OUTPUT_TRUNCATED,
            warning_kind=WK_NONE,
            message="视觉模型输出被截断，无法解析。",
            parse_error_detail=parse_detail or "truncated_json",
            had_codeblock=had_codeblock,
        )
    return ParseResult(
        packet=None,
        error_kind=EK_JSON_PARSE_FAILED,
        warning_kind=WK_NONE,
        message="视觉模型输出无法解析为 JSON。",
        parse_error_detail=parse_detail or "json_decode_error",
        had_codeblock=had_codeblock,
    )


# Backwards-compatible alias used by older call sites.
def parse_packet(raw_text: str) -> dict[str, Any] | None:
    res = inspect(raw_text)
    return res.packet


# Stronger system addendum used on the single allowed retry (spec 11.2).
# Kept short so it doesn't blow up token budget on retry.
RETRY_CONSTRAINT = (
    "\n\n【重要】你上次输出疑似无法解析或越权。请只输出一个合法 JSON 对象，"
    "不要输出 Markdown，不要输出代码块，不要给建议或修复步骤。"
)
