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
from ..core.overreach import (
    EK_PROVIDER_ERROR,
    EK_SUCCESS,
    EK_UNKNOWN_ERROR,
    RETRY_CONSTRAINT,
    ParseResult,
    inspect,
)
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
    # Spec fix section 6/7: track partial recovery + stable warning enum.
    partial: bool = False
    warning_kind: str = "none"
    error_kind: str = "success"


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

    return _inject_context_before_last_user(out, context_text)


def _inject_context_before_last_user(
    messages: list[dict[str, Any]],
    context_text: str,
) -> list[dict[str, Any]]:
    """Insert ``context_text`` as a system message just before the final user
    turn. Returns a new list; does not mutate the input. Used both by the fresh
    vision path (after stripping images) and by the multi-turn reuse path
    (where the current turn has no images to strip).
    """
    out = list(messages)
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
        # Remember the hashes of the most-recently-produced visual context so a
        # later no-image turn that explicitly references "this image" can reuse
        # the cached context WITHOUT re-calling the vision model (spec fix:
        # multi-turn stale image routing).
        self.last_image_hashes: list[str] = []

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
            progress("[Agent Eyes] 已检测到本轮新图片，正在生成视觉上下文……")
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
            self.last_image_hashes = list(image_hashes)
            result.rewritten_messages = _replace_images_with_context(
                messages, _format_packet_for_main_model(cached)
            )
            if progress:
                progress("[Agent Eyes] 视觉上下文已生成（命中缓存），正在交给主模型分析……")
            return result

        # --- Call vision model (with one allowed retry on hard failure) ---
        user_text = _collect_user_text(messages)
        prompt = get_preset(binding.prompt_preset)
        provider = make_vision_provider(self.settings.vision)

        call_result, parse_res = self._call_with_retry(
            provider, prompt, user_text, refs, binding
        )
        result.vision_call = call_result

        if call_result is None:
            # Technical failure to even reach the provider.
            result.error = parse_res.message if parse_res else "视觉模型调用失败。"
            result.error_kind = parse_res.error_kind if parse_res else EK_PROVIDER_ERROR
            self._log_vision(None, binding, refs, parse_res)
            return result

        # Usable packet (full success OR partial recovery OR overreach-cleaned).
        if parse_res.usable and parse_res.packet is not None:
            packet = parse_res.packet
            result.packet = packet
            result.partial = parse_res.partial
            result.warning_kind = parse_res.warning_kind
            result.error_kind = EK_SUCCESS if not parse_res.partial else parse_res.error_kind
            result.overreach_blocked = parse_res.overreach_cleaned
            self.cache.put(image_hashes, packet)
            self.last_image_hashes = list(image_hashes)
            result.rewritten_messages = _replace_images_with_context(
                messages, _format_packet_for_main_model(packet)
            )
            self._log_vision(call_result, binding, refs, parse_res)
            if progress:
                tag = "（部分容错）" if parse_res.partial else ("（已清洗越权）" if parse_res.overreach_cleaned else "")
                progress(f"[Agent Eyes] 视觉上下文已生成{tag}，正在交给主模型分析……")
            return result

        # Not usable at all — surface the stable error_kind + message.
        result.error = parse_res.message
        result.error_kind = parse_res.error_kind
        self._log_vision(call_result, binding, refs, parse_res)
        return result

    # ------------------------------------------------------------------
    def _call_with_retry(
        self, provider, prompt, user_text, refs, binding
    ) -> tuple[ProviderCallResult | None, ParseResult]:
        """Call the vision model; on a *hard* parse failure, retry once.

        Per spec fix section 5/6: we do NOT retry just because of overreach —
        overreach is cleaned in place and the objective fields are kept. We only
        retry when the output is completely unparseable, and only once.
        Returns (call_result_or_None, parse_result).
        """
        first = self._safe_vision_call(provider, prompt, user_text, refs, binding)
        if isinstance(first, str):
            pr = ParseResult(
                packet=None,
                error_kind=EK_PROVIDER_ERROR,
                warning_kind="none",
                message=first,
                parse_error_detail=first[:200],
            )
            return None, pr
        call_result = first
        verdict = inspect(call_result.content)
        if verdict.usable:
            return call_result, verdict

        # Hard failure — one retry with a stronger constraint (spec 11.2).
        self.logger.debug("视觉模型输出无法直接解析，重试一次（加强约束）。")
        retried = self._safe_vision_call(
            provider, prompt + RETRY_CONSTRAINT, user_text, refs, binding
        )
        if isinstance(retried, str):
            # Retry itself failed technically; keep the first verdict.
            return call_result, verdict
        call_result2 = retried
        verdict2 = inspect(call_result2.content)
        if verdict2.usable:
            return call_result2, verdict2
        # Still unusable after retry — return the better of the two verdicts.
        return call_result2, (verdict2 if verdict2.packet else verdict)

    def _safe_vision_call(self, provider, prompt, user_text, refs, binding):
        try:
            return provider.generate_context(prompt, user_text, refs, binding)
        except ProviderError as exc:
            return str(exc)
        except Exception as exc:  # noqa: BLE001
            return f"视觉模型调用失败: {type(exc).__name__}: {exc}"

    # ------------------------------------------------------------------
    # Multi-turn reuse: when the current turn has NO new image but the user
    # explicitly references the previous image, reuse the last visual context
    # as plain text for the main model. This NEVER calls the vision model.
    # ------------------------------------------------------------------
    def reuse_last_context(self) -> str | None:
        """Return the formatted last visual context if it is still cached.

        Returns None when there is no remembered image hash or the cache no
        longer holds it (e.g. cache disabled / evicted). Reusing the context
        does NOT call the vision model — it only reads the cached packet.
        """
        if not self.last_image_hashes:
            return None
        packet = self.cache.get(list(self.last_image_hashes))
        if packet is None:
            return None
        return _format_packet_for_main_model(packet)

    def inject_reused_context(
        self, messages: list[dict[str, Any]], context_text: str
    ) -> list[dict[str, Any]]:
        """Inject a reused visual-context block before the last user message.

        Unlike :func:`_replace_images_with_context` this does NOT strip image
        blocks — the current turn has none by construction. It only inserts the
        context as a system message adjacent to the user's question so the main
        model can ground its answer on the earlier image's evidence.
        """
        return _inject_context_before_last_user(messages, context_text)

    # ------------------------------------------------------------------
    def _log_vision(
        self,
        call_result: ProviderCallResult | None,
        binding: VisionLevelBinding,
        refs,
        parse_res: ParseResult,
    ) -> None:
        usage = call_result.usage if call_result else {}
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        cost_cny = self.cost.estimate("vision", pt, ct) if call_result else 0.0

        # success=true when we produced a usable (full or partial) packet.
        success = parse_res.usable and parse_res.packet is not None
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
            # Stable English enum — never a Chinese long sentence (spec fix 7.6).
            error_kind=parse_res.error_kind,
        )
        # Attach the new structured fields the logger understands (spec fix 7).
        call.warning_kind = parse_res.warning_kind
        call.message = parse_res.message
        call.partial = parse_res.partial
        self.cost.record(call)

        # What may be logged alongside: visual context only in debug/full and
        # only on success; never the raw image; never an API key.
        visual_context = (
            parse_res.packet
            if success and self.privacy.may_log_visual_context()
            else None
        )
        # Debug-only detail (spec fix 9): parse_error_detail, codeblock flag,
        # a short raw-output preview — no keys, no full base64 image.
        debug_detail = None
        if self.settings.log_mode in ("debug", "full") and call_result is not None:
            raw_preview = (call_result.content or "")[:500]
            debug_detail = {
                "warning_kind": parse_res.warning_kind,
                "parse_error_detail": parse_res.parse_error_detail,
                "had_codeblock": parse_res.had_codeblock,
                "partial_recovery": parse_res.partial,
                "overreach_cleaned": parse_res.overreach_cleaned,
                "raw_output_preview": raw_preview,
            }
        self.logger.log_call(
            call,
            visual_context=visual_context,
            debug_detail=debug_detail,
        )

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
