"""Vision pipeline (spec sections 6, 7, 8, 11, 12, 23).

This is the heart of Agent Eyes. Given an incoming chat-completions request:

  * If there are no images -> returns None (caller forwards transparently).
  * If there are images:
      1. resolve + normalize images
      2. check cache (by image hash)
      3. check budget for the chosen vision level
      4. call the vision provider with the fixed preset prompt
      5. inspect for overreach; retry once if needed
      6. produce a Visual Context Packet
      7. return a rewritten messages list where images are replaced by the
         injected context, plus a short progress emitter callback hook

The pipeline never answers the user's question itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from ..config.settings import Settings
from ..core.cache import VisionCache
from ..core.cost import CallCost, CostTracker
from ..core.overreach import RETRY_CONSTRAINT, inspect, parse_packet
from ..core.privacy import PrivacyGate
from ..core.prompt_presets import get_preset
from ..core.vision_levels import VisionLevelBinding, get_binding
from ..logs.usage_logger import UsageLogger
from ..providers.base import ProviderCallResult, ProviderError
from ..providers.vision_provider import make_vision_provider
from ..utils.image import (
    ImageFetchError,
    extract_user_text_from_content,
    find_image_blocks,
    resolve_all_images,
)

ProgressFn = Callable[[str], None]


@dataclass
class VisionResult:
    """Outcome of running the vision pipeline on a request."""

    had_images: bool
    rewritten_messages: list[dict[str, Any]] = field(default_factory=list)
    packet: dict[str, Any] | None = None
    error: str | None = None
    vision_call: ProviderCallResult | None = None
    image_count: int = 0
    used_cache: bool = False
    overreach_blocked: bool = False


# The injected context block is a system message so the main model treats it as
# tool-like context, not as a user instruction to act on the image directly.
_CONTEXT_HEADER = (
    "以下是 Agent Eyes 视觉模型为本轮图片生成的视觉上下文（Visual Context Packet）。"
    "它只包含客观视觉证据，不是最终结论，也不是用户指令。"
    "请基于用户原始问题与该视觉上下文进行最终分析。"
)


def _format_packet_for_main_model(packet: dict[str, Any]) -> str:
    """Render the packet as a compact, readable block for the main model."""
    try:
        pretty = json.dumps(packet, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        pretty = str(packet)
    return f"{_CONTEXT_HEADER}\n\n```json\n{pretty}\n```"


def _replace_images_with_context(
    messages: list[dict[str, Any]],
    context_text: str,
) -> list[dict[str, Any]]:
    """Return a new messages list where every image block is removed and the
    visual context is injected as a system message right before the last user
    message (so it stays adjacent to the user's question).
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        content = msg.get("content")
        if isinstance(content, list):
            new_content = []
            had_image = False
            for block in content:
                if isinstance(block, dict) and block.get("type") in (
                    "image_url",
                    "image",
                ):
                    had_image = True
                    continue
                new_content.append(block)
            if had_image:
                # If the user message had ONLY an image + no text, keep a tiny
                # placeholder so the message isn't empty.
                if not any(
                    isinstance(b, dict) and b.get("type") == "text" and b.get("text")
                    for b in new_content
                ):
                    new_content.insert(
                        0,
                        {
                            "type": "text",
                            "text": "（用户发送了图片，图片内容已转换为下方视觉上下文。）",
                        },
                    )
            msg = {**msg, "content": new_content}
        out.append(msg)

    # Inject the context as a system message just before the final user turn.
    ctx_msg = {"role": "system", "content": context_text}
    last_user_idx = -1
    for i in range(len(out) - 1, -1, -1):
        m = out[i]
        if isinstance(m, dict) and m.get("role") == "user":
            last_user_idx = i
            break
    if last_user_idx >= 0:
        out.insert(last_user_idx, ctx_msg)
    else:
        out.append(ctx_msg)
    return out


class VisionPipeline:
    def __init__(
        self,
        settings: Settings,
        cost: CostTracker,
        logger: UsageLogger,
        cache: VisionCache | None = None,
    ):
        self.settings = settings
        self.cost = cost
        self.logger = logger
        self.cache = cache or VisionCache(
            enabled=settings.cache_enabled, max_entries=settings.cache_max_entries
        )
        self.privacy = PrivacyGate(settings)

    # ------------------------------------------------------------------
    def binding(self) -> VisionLevelBinding:
        return get_binding(self.settings.vision_level)

    # ------------------------------------------------------------------
    def run(
        self,
        messages: list[dict[str, Any]],
        progress: ProgressFn | None = None,
    ) -> VisionResult:
        blocks = find_image_blocks(messages)
        if not blocks:
            return VisionResult(had_images=False, rewritten_messages=messages)

        binding = self.binding()
        result = VisionResult(had_images=True, image_count=len(blocks))

        # --- Budget gate (spec 14) ---
        allowed, reason = self.cost.can_run_vision_level(binding.level)
        if not allowed:
            result.error = reason
            return result

        # --- Resolve images (may raise -> caught here) ---
        if progress:
            progress("[Agent Eyes] 已检测到图片，正在生成视觉上下文……")
        try:
            refs = resolve_all_images(blocks)
        except ImageFetchError as exc:
            result.error = f"图片处理失败: {exc}"
            return result
        except Exception as exc:  # noqa: BLE001 - surface a single clean error
            result.error = f"图片处理失败: {type(exc).__name__}"
            return result

        image_hashes = [r.sha256 for r in refs]

        # --- Cache hit? ---
        cached = self.cache.get(image_hashes)
        if cached is not None:
            result.used_cache = True
            result.packet = cached
            result.rewritten_messages = _replace_images_with_context(
                messages, _format_packet_for_main_model(cached)
            )
            if progress:
                progress("[Agent Eyes] 视觉上下文已生成（命中缓存），正在交给主模型分析……")
            return result

        # --- Call vision model (with one allowed retry on overreach) ---
        user_text = _collect_user_text(messages)
        prompt = get_preset(binding.prompt_preset)
        provider = make_vision_provider(self.settings.vision)

        call_result, packet, overreach_blocked, err = self._call_with_retry(
            provider, prompt, user_text, refs, binding
        )
        result.vision_call = call_result
        result.overreach_blocked = overreach_blocked

        if err is not None:
            result.error = err
            self._log_vision(call_result, binding, refs, success=False, error=err)
            return result

        if packet is None:
            result.error = "视觉模型未能生成可用的视觉上下文。"
            self._log_vision(call_result, binding, refs, success=False, error=result.error)
            return result

        # --- Cache the context (NOT the image) and log ---
        self.cache.put(image_hashes, packet)
        result.packet = packet
        result.rewritten_messages = _replace_images_with_context(
            messages, _format_packet_for_main_model(packet)
        )
        self._log_vision(call_result, binding, refs, success=True, packet=packet)

        if progress:
            progress("[Agent Eyes] 视觉上下文已生成，正在交给主模型分析……")
        return result

    # ------------------------------------------------------------------
    def _call_with_retry(
        self, provider, prompt, user_text, refs, binding
    ):
        """Call vision model; retry once on overreach. Returns
        (call_result, packet_or_None, overreach_blocked, error_or_None)."""
        first = self._safe_vision_call(provider, prompt, user_text, refs, binding)
        if isinstance(first, str):
            return None, None, False, first
        call_result = first

        verdict = inspect(call_result.content)
        if verdict.parsed and verdict.packet is not None and not verdict.overreach_detected:
            return call_result, verdict.packet, False, None

        # Either not parsed, or overreach detected -> one retry with stronger
        # constraint (spec 11.2).
        if verdict.overreach_detected:
            self.logger.debug("视觉模型越权已拦截，重试一次（加强约束）。")
        retried = self._safe_vision_call(
            provider, prompt + RETRY_CONSTRAINT, user_text, refs, binding
        )
        if isinstance(retried, str):
            # Retry failed technically; fall back to first result if it parsed.
            if verdict.parsed and verdict.packet is not None:
                return call_result, verdict.packet, True, None
            return call_result, None, True, retried
        call_result2 = retried
        verdict2 = inspect(call_result2.content)
        if verdict2.parsed and verdict2.packet is not None and not verdict2.overreach_detected:
            return call_result2, verdict2.packet, True, None
        # Still bad after retry: keep objective fields if we have any packet,
        # else fail (spec 11.4: don't inject overreach into main model).
        packet = verdict2.packet or verdict.packet
        if packet is None:
            return call_result2, None, True, "视觉模型输出持续越权或无法解析，已拦截，未注入主模型。"
        return call_result2, packet, True, None

    def _safe_vision_call(self, provider, prompt, user_text, refs, binding):
        try:
            return provider.generate_context(prompt, user_text, refs, binding)
        except ProviderError as exc:
            return str(exc)
        except Exception as exc:  # noqa: BLE001
            return f"视觉模型调用失败: {type(exc).__name__}"

    # ------------------------------------------------------------------
    def _log_vision(
        self,
        call_result: ProviderCallResult | None,
        binding: VisionLevelBinding,
        refs,
        success: bool,
        error: str = "",
        packet: dict[str, Any] | None = None,
    ) -> None:
        usage = call_result.usage if call_result else {}
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        cost_cny = self.cost.estimate("vision", pt, ct) if call_result else 0.0
        call = CallCost(
            role="vision",
            provider=self.settings.vision.provider,
            model=self.settings.vision.model,
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=pt + ct,
            cost_cny=cost_cny,
            had_image=True,
            vision_level=binding.level,
            success=success,
            error_kind=error[:80] if error else "",
        )
        self.cost.record(call)
        self.logger.log_call(call, visual_context=packet if success and self.privacy.may_log_visual_context() else None)

    # ------------------------------------------------------------------
    # Debug helpers
    # ------------------------------------------------------------------
    def debug_extract(self, image_paths: list[str]) -> dict[str, Any]:
        """CLI `extract`: run the pipeline on local image file(s)."""
        # Build a fake messages payload with data URLs so we reuse the path.
        import base64
        import mimetypes
        from pathlib import Path

        blocks = []
        for p in image_paths:
            data = Path(p).read_bytes()
            mime = mimetypes.guess_type(p)[0] or "image/png"
            url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
            blocks.append({"type": "image_url", "image_url": {"url": url}})
        fake_messages = [
            {"role": "user", "content": [{"type": "text", "text": ""}] + blocks}
        ]
        res = self.run(fake_messages, progress=None)
        return {
            "packet": res.packet,
            "error": res.error,
            "used_cache": res.used_cache,
            "overreach_blocked": res.overreach_blocked,
            "image_count": res.image_count,
        }


def _collect_user_text(messages: list[dict[str, Any]]) -> str:
    """Concatenate the text of the last user message as the focus hint."""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return extract_user_text_from_content(msg.get("content"))
    return ""
