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
import hashlib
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
    is_image_attachment_block,
    resolve_all_images,
)

ProgressFn = Callable[[str], None]


# ---------------------------------------------------------------------------
# Visual-context / image-hash strong binding (phase 1 context-safety fix).
#
# Every visual context we inject into the main model MUST be traceable to a
# concrete image hash. We keep:
#   * ``context_by_hash``  — map image_hash -> formatted context text, so a
#     follow-up that references "this image" can only reuse the context that
#     was actually produced FOR that image (never a different image's context).
#   * ``last_binding``     — the binding for the most recently processed image
#     set, used by the no-new-image reuse path. Unlike the old
#     ``last_visual_context`` it carries the hashes it belongs to, so the
#     router can refuse cross-image reuse.
# ---------------------------------------------------------------------------
@dataclass
class VisualContextBinding:
    """A formatted visual-context block plus the image hashes it belongs to.

    ``image_hashes`` is the *authoritative* set this context was generated
    from. The router compares it against the current request's image hashes
    before injecting — a mismatch means the context does NOT belong to this
    turn's image and must not be used (cross-image pollution guard).
    """

    image_hashes: list[str]
    context_text: str
    # Whether this came from a fresh vision call (True) or a cache hit (False).
    fresh: bool = True


@dataclass
class CurrentTurnImage:
    """Ordered processing state for one image in the current user turn."""

    image_index: int
    block: dict[str, Any]
    source_type: str = "image_url"
    image_hash: str | None = None
    image_ref: Any = None
    cache_status: str = "pending"
    visual_context: dict[str, Any] | None = None
    error: str | None = None
    whether_called_vision: bool = False


@dataclass
class VisionReceipt:
    """Metadata-only proof of one current-turn image's evidence lifecycle."""

    request_id: str
    image_index: int
    image_hash: str | None
    image_source_type: str
    is_current_turn_image: bool = True
    cache_hit: bool = False
    vision_provider: str = ""
    vision_called: bool = False
    vision_http_status: int | None = None
    vision_raw_received: bool = False
    vision_raw_size: int = 0
    raw_text_length: int = 0
    vision_parse_success: bool = False
    visual_evidence_exists: bool = False
    evidence_hash: str | None = None
    evidence_injected_to_main: bool = False
    main_payload_contains_this_hash: bool = False
    error_type: str | None = None
    error_message_safe: str | None = None
    retry_count: int = 0
    final_status: str = "pending"


@dataclass
class ImageClassification:
    """How the current turn's images classify against processed hashes.

    ``last_user_blocks`` are the raw image_url blocks found in the LAST user
    message only (ZCode re-attaches stale images there, so scanning the whole
    history would mis-classify them as new). After resolving + hashing:

      * ``new_hashes``         — hashes never seen before (drive a vision call)
      * ``known_hashes``       — hashes already processed in an earlier turn
      * ``new_refs``           — resolved ImageRefs for new_hashes only
      * ``all_last_user_hashes`` — every resolved hash from the last user
                                    message, preserving attachment order
      * ``current_turn_images``  — per-image state, including indexed failures
      * ``any_new``            — len(new_hashes) > 0
    """

    new_hashes: list[str] = field(default_factory=list)
    known_hashes: list[str] = field(default_factory=list)
    new_refs: list = field(default_factory=list)
    all_last_user_hashes: list[str] = field(default_factory=list)
    fetch_error: str | None = None
    current_turn_images: list[CurrentTurnImage] = field(default_factory=list)
    failed_current_images: list[CurrentTurnImage] = field(default_factory=list)

    @property
    def any_new(self) -> bool:
        return len(self.new_hashes) > 0

    @property
    def current_turn_images_count(self) -> int:
        return len(self.current_turn_images)

    @property
    def current_turn_image_hashes(self) -> list[str]:
        return [
            item.image_hash
            for item in self.current_turn_images
            if item.image_hash is not None
        ]

    @property
    def new_image_hashes(self) -> list[str]:
        return list(self.new_hashes)

    @property
    def cached_current_image_hashes(self) -> list[str]:
        return list(self.known_hashes)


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
    per_image_results: list[CurrentTurnImage] = field(default_factory=list)
    failed_current_images: list[CurrentTurnImage] = field(default_factory=list)
    multi_image_visual_context: dict[str, Any] | None = None
    vision_receipts: list[VisionReceipt] = field(default_factory=list)

    @property
    def per_image_visual_contexts(self) -> list[dict[str, Any] | None]:
        return [item.visual_context for item in self.per_image_results]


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


def _valid_packet(packet: Any) -> bool:
    """Return whether a cached value is a usable single-image packet."""
    if not isinstance(packet, dict):
        return False
    summary = packet.get("visual_summary")
    if isinstance(summary, str) and summary.strip():
        return True
    for key in (
        "visible_evidence",
        "readable_text",
        "spatial_or_structural_context",
        "task_relevant_observations",
    ):
        value = packet.get(key)
        if isinstance(value, list) and value:
            return True
    return False


def _evidence_hash(packet: dict[str, Any]) -> str:
    canonical = json.dumps(packet, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _current_turn_evidence_packet(
    items: list[CurrentTurnImage], receipts: list[VisionReceipt], policy: str
) -> dict[str, Any]:
    receipt_by_index = {receipt.image_index: receipt for receipt in receipts}
    return {
        "type": "current_turn_visual_evidence",
        "evidence_source": "current_turn_images",
        "failure_policy": policy,
        "total_images": len(items),
        "current_turn_image_hashes": [item.image_hash for item in items if item.image_hash],
        "evidence_hashes": [
            receipt.evidence_hash
            for receipt in receipts
            if receipt.visual_evidence_exists and receipt.evidence_hash
        ],
        "images": [
            {
                "image_index": item.image_index,
                "image_hash": item.image_hash,
                "source_type": item.source_type,
                "cache_hit": receipt_by_index[item.image_index].cache_hit,
                "evidence_hash": receipt_by_index[item.image_index].evidence_hash,
                "final_status": receipt_by_index[item.image_index].final_status,
                "visual_context": item.visual_context,
                "error_type": receipt_by_index[item.image_index].error_type,
                "error": (
                    receipt_by_index[item.image_index].error_type
                    if receipt_by_index[item.image_index].final_status == "failed"
                    else None
                ),
            }
            for item in items
        ],
        "constraints": [
            "Use only visual_context entries whose final_status is success or cached.",
            "Do not infer content for failed images from history or other images.",
        ],
    }


def _multi_image_packet(items: list[CurrentTurnImage]) -> dict[str, Any]:
    """Build the ordered evidence package injected into the main model."""
    successful = sum(item.visual_context is not None for item in items)
    failed = len(items) - successful
    return {
        "type": "multi_image_visual_context",
        "total_images": len(items),
        "successful_images": successful,
        "failed_images": failed,
        "images": [
            {
                "image_index": item.image_index,
                "image_hash": item.image_hash,
                "source_type": item.source_type,
                "cache_status": item.cache_status,
                "whether_called_vision": item.whether_called_vision,
                "visual_context": item.visual_context,
                "error": item.error,
            }
            for item in items
        ],
        "cross_image_notes": [
            "Keep each image's evidence separate and refer to images by image_index.",
            "Compare images only when the user's question asks for comparison.",
            "Do not infer content for failed images from earlier image context.",
        ],
    }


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
                if is_image_attachment_block(block):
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
                            "text": (
                                "用户本轮只上传了图片，没有额外文字。请基于当前轮视觉证据"
                                "简要说明图片内容，并询问是否需要进一步分析。"
                            ),
                        },
                    )
            msg = {**msg, "content": new_content}
        if "attachments" in msg:
            attachments = msg.get("attachments")
            if isinstance(attachments, list):
                msg = {
                    **msg,
                    "attachments": [
                        item for item in attachments
                        if not is_image_attachment_block(item)
                    ],
                }
            elif is_image_attachment_block(attachments):
                msg = {k: v for k, v in msg.items() if k != "attachments"}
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


def _strip_images_from_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return a new messages list with every image block removed (no context
    injected). Used when a turn's images are all already-processed: we drop the
    stale image blocks so the main model isn't fed raw base64, and inject NO
    visual context (the user didn't reference the image).
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        content = msg.get("content")
        if isinstance(content, list):
            new_content = [
                b for b in content
                if not is_image_attachment_block(b)
            ]
            msg = {**msg, "content": new_content}
        if "attachments" in msg:
            attachments = msg.get("attachments")
            if isinstance(attachments, list):
                msg = {
                    **msg,
                    "attachments": [
                        item for item in attachments
                        if not is_image_attachment_block(item)
                    ],
                }
            elif is_image_attachment_block(attachments):
                msg = {k: v for k, v in msg.items() if k != "attachments"}
        out.append(msg)
    return out


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    """Return items with duplicates removed, preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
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
        # Hash-based dedupe (spec fix: image-hash dedupe routing). A vision call
        # happens ONLY when the current turn introduces a hash we have never
        # processed. Stale images that ZCode re-attaches to the latest user
        # message are recognized as known and never re-burn vision tokens.
        self.processed_image_hashes: set[str] = set()
        self.last_image_hashes: list[str] = []
        # Last reusable visual context, kept as the formatted text block so it
        # survives even if the cache evicts the entry (bounded LRU). The router
        # injects this when the user explicitly references the previous image.
        self.last_visual_context: str | None = None
        # Phase 1 context-safety: image_hash -> formatted context text, so a
        # reuse path can ONLY pull context that was generated for the exact
        # image(s) the user is referencing. Prevents cross-image pollution
        # (e.g. landscape image answered with a prior Windows-screenshot
        # context). ``last_binding`` carries the hashes the current
        # ``last_visual_context`` belongs to.
        self.context_by_hash: dict[str, str] = {}
        self.packet_by_hash: dict[str, dict[str, Any]] = {}
        self.last_binding: VisualContextBinding | None = None

    # ------------------------------------------------------------------
    def binding(self) -> VisionLevelBinding:
        return get_binding(self.settings.vision_level)

    def _register_binding(
        self, image_hashes: list[str], context_text: str, *, fresh: bool
    ) -> None:
        """Record a visual_context -> image_hash binding (phase 1 safety).

        Every hash in ``image_hashes`` becomes a key in ``context_by_hash`` so a
        later reuse path can only retrieve this context by naming the exact
        image it was generated from. Also updates ``last_binding`` so the
        no-image-but-references-previous path points at the right context.
        """
        if not image_hashes or not context_text:
            return
        for h in image_hashes:
            self.context_by_hash[h] = context_text
        self.last_binding = VisualContextBinding(
            image_hashes=list(image_hashes),
            context_text=context_text,
            fresh=fresh,
        )

    # ------------------------------------------------------------------
    def last_user_has_new_image(self, last_user_blocks: list[dict]) -> bool:
        """Cheap classify: does the current turn's last-user-message contain at
        least one image hash we have NOT processed before?

        Resolves + hashes the blocks but does NOT call the vision model. The
        router uses this to pick the reuse path vs the fresh-vision path when
        ZCode re-attaches stale images. Returns False on resolve failure (the
        full ``run()`` will surface the error).
        """
        if not last_user_blocks:
            return False
        try:
            refs = resolve_all_images(last_user_blocks)
        except Exception:  # noqa: BLE001 - let run() report a clean error
            return False
        return any(r.sha256 not in self.processed_image_hashes for r in refs)

    # ------------------------------------------------------------------
    # Phase 1 context-safety: explicit classification with fail-closed.
    # ------------------------------------------------------------------
    def classify_last_user_images(
        self, last_user_blocks: list[dict]
    ) -> ImageClassification:
        """Resolve and classify each current-turn image independently.

        Failures remain attached to their image index so a multi-image request
        can continue with the usable images. If every image fails, ``run``
        returns a fail-closed error and never substitutes historical context.
        """
        cls = ImageClassification()
        if not last_user_blocks:
            return cls
        for image_index, block in enumerate(last_user_blocks, start=1):
            item = CurrentTurnImage(
                image_index=image_index,
                block=block,
                source_type=str(block.get("type") or "image_url"),
            )
            cls.current_turn_images.append(item)
            try:
                refs = resolve_all_images([block])
                ref = refs[0]
            except ImageFetchError as exc:
                item.cache_status = "failed"
                item.error = f"图片处理失败: {exc}"
                cls.failed_current_images.append(item)
                continue
            except Exception as exc:  # noqa: BLE001 - isolate one image failure
                item.cache_status = "failed"
                item.error = f"图片处理失败: {type(exc).__name__}"
                cls.failed_current_images.append(item)
                continue

            item.image_ref = ref
            item.image_hash = ref.sha256
            cls.all_last_user_hashes.append(ref.sha256)
            if (
                ref.sha256 in self.processed_image_hashes
                and ref.sha256 not in self.context_by_hash
            ):
                item.cache_status = "failed"
                item.error = "缓存视觉上下文缺失"
                cls.failed_current_images.append(item)
                continue
            cached = self.packet_by_hash.get(ref.sha256) or self.cache.get([ref.sha256])
            if _valid_packet(cached):
                item.cache_status = "cached"
                item.visual_context = cached
                if ref.sha256 not in cls.known_hashes:
                    cls.known_hashes.append(ref.sha256)
            else:
                item.cache_status = "new"
                if ref.sha256 not in cls.new_hashes:
                    cls.new_hashes.append(ref.sha256)
                    cls.new_refs.append(ref)

        if cls.failed_current_images and not cls.all_last_user_hashes:
            cls.fetch_error = cls.failed_current_images[0].error
        return cls

    def reuse_context_for_hashes(
        self, image_hashes: list[str]
    ) -> str | None:
        """Reuse visual context ONLY if it is bound to ``image_hashes``.

        This is the phase 1 cross-image pollution guard. When the current turn
        re-attaches a previously-processed image (ZCode does this) and the user
        references "this image", we look up the context by the EXACT hashes in
        the current request — never by a fuzzy "last context". If the requested
        hashes have no bound context, we return ``None`` and the router must
        NOT inject anything (fail-closed reuse miss), rather than substituting
        a different image's context.

        ``image_hashes`` may be empty (a plain-text reference with no image
        re-attached); in that case we fall back to the last binding, since the
        user is clearly pointing back at the previous turn's image and there is
        no current image to mismatch against.
        """
        if image_hashes:
            ordered_hashes = list(_dedupe_preserve_order(image_hashes))
            if (
                self.last_binding is not None
                and self.last_binding.image_hashes == ordered_hashes
            ):
                return self.last_binding.context_text
            packets = [
                self.packet_by_hash.get(h) or self.cache.get([h])
                for h in ordered_hashes
            ]
            if not all(_valid_packet(packet) for packet in packets):
                return None
            if len(ordered_hashes) == 1:
                return _format_packet_for_main_model(packets[0])
            items = [
                CurrentTurnImage(
                    image_index=index,
                    block={},
                    source_type="image_hash",
                    image_hash=image_hash,
                    cache_status="cached",
                    visual_context=packet,
                )
                for index, (image_hash, packet) in enumerate(
                    zip(ordered_hashes, packets), start=1
                )
            ]
            return _format_packet_for_main_model(_multi_image_packet(items))
        # No image in the current turn but the user references the previous one.
        if self.last_binding is not None:
            return self.last_binding.context_text
        if self.last_visual_context is not None:
            return self.last_visual_context
        if not self.last_image_hashes:
            return None
        packet = self.cache.get(list(self.last_image_hashes))
        if packet is None:
            return None
        return _format_packet_for_main_model(packet)

    def run(
        self,
        messages: list[dict[str, Any]],
        progress: ProgressFn | None = None,
        last_user_blocks: list[dict] | None = None,
        classification: ImageClassification | None = None,
        request_id: str = "",
    ) -> VisionResult:
        """Run the vision pipeline for the CURRENT turn.

        ``last_user_blocks`` are the image_url blocks found in the LAST user
        message only. Per the hash-dedupe fix we resolve ONLY those (ZCode
        re-attaches stale images to the latest user message on plain-text
        follow-ups, so scanning the whole history would both mis-classify them
        as new AND pollute the cache key with duplicates). A vision call is made
        only for hashes not already in ``processed_image_hashes``.
        """
        blocks = last_user_blocks if last_user_blocks is not None else find_image_blocks(messages)
        if not blocks:
            return VisionResult(had_images=False, rewritten_messages=messages)

        binding = self.binding()
        cls = classification or self.classify_last_user_images(blocks)
        items = cls.current_turn_images
        result = VisionResult(
            had_images=True,
            image_count=len(items),
            per_image_results=items,
            failed_current_images=cls.failed_current_images,
        )
        receipts = [
            VisionReceipt(
                request_id=request_id,
                image_index=item.image_index,
                image_hash=item.image_hash,
                image_source_type=item.source_type,
                vision_provider=self.settings.vision.provider,
            )
            for item in items
        ]
        result.vision_receipts = receipts
        receipt_by_index = {receipt.image_index: receipt for receipt in receipts}
        for item in items:
            receipt = receipt_by_index[item.image_index]
            if item.error:
                receipt.error_type = "image_error"
                receipt.error_message_safe = "图片读取或解析失败"
                receipt.final_status = "failed"

        cached_count = sum(item.cache_status == "cached" for item in items)
        new_count = sum(item.cache_status == "new" for item in items)
        if progress:
            if len(items) == 1 and new_count == 1:
                progress("[Agent Eyes] 已检测到新图片，正在生成视觉上下文……")
            elif len(items) == 1 and cached_count == 1:
                progress("[Agent Eyes] 已复用当前图片的缓存视觉上下文。")
            elif new_count and cached_count:
                progress(
                    f"[Agent Eyes] 检测到 {len(items)} 张图片，{cached_count} 张复用缓存，"
                    f"{new_count} 张正在识别……"
                )
            elif new_count:
                progress(
                    f"[Agent Eyes] 检测到 {len(items)} 张图片，正在生成视觉上下文……"
                )
            elif cached_count:
                progress(
                    f"[Agent Eyes] 已复用 {cached_count} 张图片的缓存视觉上下文。"
                )

        user_text = _collect_user_text(messages)
        prompt = get_preset(binding.prompt_preset)
        provider = None
        last_call_result: ProviderCallResult | None = None
        last_warning_kind = "none"
        last_error_kind = EK_SUCCESS
        any_parser_partial = False
        any_overreach_cleaned = False

        for item in items:
            if item.error or item.image_hash is None or item.image_ref is None:
                continue

            cached = item.visual_context or self.packet_by_hash.get(item.image_hash)
            if not _valid_packet(cached):
                cached = self.cache.get([item.image_hash])
            if _valid_packet(cached):
                item.cache_status = "cached"
                item.visual_context = cached
                result.used_cache = True
                self.packet_by_hash[item.image_hash] = cached
                self.processed_image_hashes.add(item.image_hash)
                self.context_by_hash[item.image_hash] = _format_packet_for_main_model(cached)
                receipt = receipt_by_index[item.image_index]
                receipt.cache_hit = True
                receipt.visual_evidence_exists = True
                receipt.vision_parse_success = True
                receipt.evidence_hash = _evidence_hash(cached)
                receipt.final_status = "cached"
                continue

            allowed, reason = self.cost.can_run_vision_level(binding.level)
            if not allowed:
                item.cache_status = "failed"
                item.error = reason
                receipt = receipt_by_index[item.image_index]
                receipt.error_type = "budget_error"
                receipt.error_message_safe = "视觉预算限制"
                receipt.final_status = "failed"
                result.failed_current_images.append(item)
                continue

            if provider is None:
                provider = make_vision_provider(self.settings.vision)
            item.whether_called_vision = True
            call_result, parse_res, retry_count = self._call_with_retry(
                provider, prompt, user_text, [item.image_ref], binding
            )
            receipt = receipt_by_index[item.image_index]
            receipt.vision_called = True
            receipt.retry_count = retry_count
            receipt.vision_http_status = 200 if call_result is not None else None
            receipt.vision_raw_received = call_result is not None
            if call_result is not None:
                receipt.raw_text_length = len(call_result.content or "")
                try:
                    receipt.vision_raw_size = len(
                        json.dumps(call_result.raw, ensure_ascii=False, separators=(",", ":"))
                    )
                except (TypeError, ValueError):
                    receipt.vision_raw_size = receipt.raw_text_length
            last_call_result = call_result
            result.vision_call = call_result
            self._log_vision(call_result, binding, [item.image_ref], parse_res)

            if call_result is not None and parse_res.usable and parse_res.packet is not None:
                packet = parse_res.packet
                item.cache_status = "new"
                item.visual_context = packet
                receipt.vision_parse_success = True
                receipt.visual_evidence_exists = True
                receipt.evidence_hash = _evidence_hash(packet)
                receipt.final_status = "success"
                self.cache.put([item.image_hash], packet)
                self.packet_by_hash[item.image_hash] = packet
                self.processed_image_hashes.add(item.image_hash)
                self.context_by_hash[item.image_hash] = _format_packet_for_main_model(packet)
                any_parser_partial = any_parser_partial or parse_res.partial
                any_overreach_cleaned = any_overreach_cleaned or parse_res.overreach_cleaned
                if parse_res.warning_kind != "none":
                    last_warning_kind = parse_res.warning_kind
                if parse_res.error_kind != EK_SUCCESS:
                    last_error_kind = parse_res.error_kind
                continue

            item.cache_status = "failed"
            item.error = parse_res.message or "视觉模型未返回可用上下文。"
            receipt.vision_parse_success = False
            receipt.error_type = parse_res.error_kind or EK_PROVIDER_ERROR
            receipt.error_message_safe = "视觉模型未返回可用上下文"
            receipt.final_status = "failed"
            result.failed_current_images.append(item)
            last_error_kind = parse_res.error_kind or EK_PROVIDER_ERROR

        successful_items = [item for item in items if item.visual_context is not None]
        for receipt in receipts:
            if receipt.final_status == "pending":
                receipt.final_status = "failed"
                receipt.error_type = receipt.error_type or "image_error"
        if not successful_items:
            indexed_errors = "；".join(
                f"第 {item.image_index} 张图片：{item.error or '处理失败'}"
                for item in items
            )
            if all(item.image_hash is None for item in items):
                result.error = (
                    "检测到图片，但无法安全读取本轮图片，因此不会使用历史图片上下文替代。"
                    f"（{indexed_errors}）"
                )
                result.error_kind = "image_error"
            elif any(item.error == "缓存视觉上下文缺失" for item in items):
                result.error = "检测到当前轮图片，但对应的缓存视觉上下文缺失。"
                result.error_kind = "image_error"
            else:
                result.error = f"本轮图片均无法识别。{indexed_errors}"
                result.error_kind = (
                    last_error_kind if last_error_kind != EK_SUCCESS else "image_error"
                )
            result.rewritten_messages = _strip_images_from_messages(messages)
            return result

        if result.failed_current_images and self.settings.vision_failure_policy == "strict":
            indexed_errors = "；".join(
                f"第 {item.image_index} 张图片：{item.error or '处理失败'}"
                for item in result.failed_current_images
            )
            result.error = f"当前为 strict 模式，图片识别未全部成功。{indexed_errors}"
            result.error_kind = "image_error"
            result.rewritten_messages = _strip_images_from_messages(messages)
            return result

        result.partial = len(successful_items) != len(items) or any_parser_partial
        result.warning_kind = (
            "partial_image_failure"
            if result.partial and last_warning_kind == "none"
            else last_warning_kind
        )
        if not result.partial:
            result.error_kind = EK_SUCCESS
        elif last_error_kind != EK_SUCCESS:
            result.error_kind = last_error_kind
        else:
            result.error_kind = "partial_image_failure"
        result.overreach_blocked = any_overreach_cleaned
        result.vision_call = last_call_result
        ordered_hashes = [
            item.image_hash for item in successful_items if item.image_hash is not None
        ]
        self.last_image_hashes = list(_dedupe_preserve_order(ordered_hashes))

        final_packet = _current_turn_evidence_packet(
            items, receipts, self.settings.vision_failure_policy
        )
        if len(items) > 1 or result.partial:
            result.multi_image_visual_context = final_packet
        context_text = _format_packet_for_main_model(final_packet)

        result.packet = final_packet
        self.last_visual_context = context_text
        self.last_binding = VisualContextBinding(
            image_hashes=list(self.last_image_hashes),
            context_text=context_text,
            fresh=any(item.whether_called_vision for item in items),
        )
        result.rewritten_messages = _replace_images_with_context(messages, context_text)
        if progress:
            if result.failed_current_images:
                progress(
                    f"[Agent Eyes] {len(items)} 张图片中 "
                    f"{len(result.failed_current_images)} 张识别失败，已基于可用图片继续分析。"
                )
            else:
                progress("[Agent Eyes] 视觉上下文已生成，正在交给主模型分析……")
        return result

    # ------------------------------------------------------------------
    def _call_with_retry(
        self, provider, prompt, user_text, refs, binding
    ) -> tuple[ProviderCallResult | None, ParseResult, int]:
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
            return None, pr, 0
        call_result = first
        verdict = inspect(call_result.content)
        if verdict.usable:
            return call_result, verdict, 0

        # Hard failure — one retry with a stronger constraint (spec 11.2).
        self.logger.debug("视觉模型输出无法直接解析，重试一次（加强约束）。")
        retried = self._safe_vision_call(
            provider, prompt + RETRY_CONSTRAINT, user_text, refs, binding
        )
        if isinstance(retried, str):
            # Retry itself failed technically; keep the first verdict.
            return call_result, verdict, 1
        call_result2 = retried
        verdict2 = inspect(call_result2.content)
        if verdict2.usable:
            return call_result2, verdict2, 1
        # Still unusable after retry — return the better of the two verdicts.
        return call_result2, (verdict2 if verdict2.packet else verdict), 1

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
        """Return the formatted last visual context if one is still available.

        Prefers the in-memory ``last_visual_context`` (survives cache eviction);
        falls back to the cache keyed by ``last_image_hashes``. Reusing the
        context does NOT call the vision model — it only reads cached output.
        Returns None when no prior image was ever processed.
        """
        if self.last_visual_context is not None:
            return self.last_visual_context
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

    def has_processed_any_image(self) -> bool:
        """True iff at least one image has been processed (or reused from cache)
        in this session. The router uses this to decide whether a no-new-image
        turn that references the previous image can reuse context.
        """
        return self.last_visual_context is not None or bool(self.last_image_hashes)

    def strip_images(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop every image block from messages (no context injected).

        Used by the router for stale-image turns where the user does NOT
        reference the previous image: the re-attached image blocks must not be
        forwarded to the main model as raw base64, but no visual context is
        injected either.
        """
        return _strip_images_from_messages(messages)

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
