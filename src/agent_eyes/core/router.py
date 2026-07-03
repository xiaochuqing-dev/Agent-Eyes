"""Request router (spec section 6, 12, 13).

The router is the single Core entry point shared by the gateway, CLI and GUI's
"test full link" button. It decides:

  * pure text -> transparent forward to the main model
  * image     -> run VisionPipeline, then forward the rewritten messages

It exposes both a non-streaming and a streaming interface. In streaming mode
it emits the compact progress hints BEFORE relaying the main model's
reasoning + content deltas, so the user never sees a silent hang.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

from ..config.settings import Settings
from ..core.cost import CallCost, CostTracker
from ..core.privacy import PrivacyGate
from ..core.vision_levels import (
    ROUTE_DIRECT,
    ROUTE_TO_MAIN,
    VisionLevelBinding,
    get_binding,
    preset_name_for,
)
from ..core.vision_pipeline import ProgressFn, VisionPipeline
from ..logs.usage_logger import UsageLogger
from ..providers.base import ProviderCallResult, ProviderError
from ..providers.main_provider import make_main_provider
from ..providers.vision_provider import make_vision_provider
from ..utils.image import (
    extract_user_text_from_content,
    find_image_blocks_in_last_user_message,
    resolve_all_images,
)


@dataclass
class RoutedResponse:
    """Non-streaming response ready to serialize to OpenAI format."""

    content: str
    reasoning: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str | None = None
    model: str = ""
    error: str | None = None
    error_kind: str = ""
    had_images: bool = False
    vision_used: bool = False
    response_mode: str = "vision_to_main"  # vision_direct | vision_to_main


class Router:
    def __init__(
        self,
        settings: Settings,
        cost: CostTracker,
        logger: UsageLogger,
        pipeline: VisionPipeline | None = None,
    ):
        self.settings = settings
        self.cost = cost
        self.logger = logger
        self.pipeline = pipeline or VisionPipeline(settings, cost, logger)
        self.privacy = PrivacyGate(settings)

    # ------------------------------------------------------------------
    def _main_provider(self, timeout: float | None = None):
        to = timeout if timeout is not None else self.settings.main_timeout
        # Inject the timeout into the provider config copy.
        from ..config.settings import ProviderConfig

        prov = ProviderConfig(
            provider=self.settings.main.provider,
            api_key=self.settings.main.api_key,
            base_url=self.settings.main.base_url,
            model=self.settings.main.model,
            enable_reasoning=self.settings.main.enable_reasoning,
            net_mode=self.settings.main.net_mode,
            manual_proxy=self.settings.main.manual_proxy,
        )
        # The provider reads timeout from its constructor, not the config.
        p = make_main_provider(prov)
        p.timeout = to
        return p

    def _main_kwargs(self, request: dict[str, Any]) -> dict[str, Any]:
        """Pick the OpenAI params we forward from the inbound request."""
        kw: dict[str, Any] = {}
        for k in ("temperature", "top_p", "stop"):
            if k in request and request[k] is not None:
                kw[k] = request[k]
        # Prefer max_completion_tokens, fall back to max_tokens.
        if request.get("max_completion_tokens") is not None:
            kw["max_tokens"] = request["max_completion_tokens"]
        elif request.get("max_tokens") is not None:
            kw["max_tokens"] = request["max_tokens"]
        return kw

    # ------------------------------------------------------------------
    # Explicit routing (dual-route spec section 2).
    # ------------------------------------------------------------------
    def resolve_route(self, request: dict[str, Any]) -> str:
        """Decide the route from the request BEFORE calling any model.

        Priority: request body ``model`` field hard-routes.
          - model == agent-eyes-vision-direct -> vision_direct
          - model == agent-eyes-main-vision   -> vision_to_main
          - anything else / unspecified       -> vision_to_main (legacy default)

        No auto/keyword/model-judger guessing. Deterministic by config/name.
        """
        from .. import LOCAL_DEFAULT_MODEL, LOCAL_VISION_DIRECT_MODEL

        model = str(request.get("model") or LOCAL_DEFAULT_MODEL)
        if model == LOCAL_VISION_DIRECT_MODEL:
            return ROUTE_DIRECT
        return ROUTE_TO_MAIN

    def _vision_provider(self, timeout: float | None = None):
        from ..config.settings import ProviderConfig

        to = timeout if timeout is not None else self.settings.vision_timeout
        prov = ProviderConfig(
            provider=self.settings.vision.provider,
            api_key=self.settings.vision.api_key,
            base_url=self.settings.vision.base_url,
            model=self.settings.vision.model,
            enable_reasoning=self.settings.vision.enable_reasoning,
            net_mode=self.settings.vision.net_mode,
            manual_proxy=self.settings.vision.manual_proxy,
        )
        p = make_vision_provider(prov)
        p.timeout = to
        return p

    def _binding(self) -> VisionLevelBinding:
        return get_binding(self.settings.vision_level)

    # ------------------------------------------------------------------
    # DIRECT route: vision model answers the user directly. No JSON, no main.
    # NEVER calls the main model (spec section 2 hard requirement).
    # ------------------------------------------------------------------
    def run_direct(self, request: dict[str, Any]) -> RoutedResponse:
        from ..core.prompt_presets import get_preset

        messages = request.get("messages") or []
        binding = self._binding()
        preset_name = preset_name_for(ROUTE_DIRECT, binding.level)
        system_prompt = get_preset(preset_name)
        user_text = _collect_user_text(messages)
        # Direct route: only resolve images from the CURRENT turn so stale
        # history images are not re-fetched on every follow-up. The vision
        # model is still called either way (direct's defined behavior).
        had_images = bool(find_image_blocks_in_last_user_message(messages))

        # Resolve images if present (direct mode still passes them to vision).
        images = []
        if had_images:
            try:
                images = resolve_all_images(find_image_blocks_in_last_user_message(messages))
            except Exception as exc:  # noqa: BLE001
                self._log_vision_direct(0, 0, had_images, binding, success=False,
                                        error=str(exc), kind="image_error")
                return RoutedResponse(content="", model=str(request.get("model") or ""),
                                      error=f"图片处理失败: {type(exc).__name__}",
                                      error_kind="image_error", had_images=True, vision_used=False,
                                      response_mode=ROUTE_DIRECT)

        provider = self._vision_provider()
        try:
            res = provider.generate_context(system_prompt, user_text, images, binding)
        except ProviderError as exc:
            self._log_vision_direct(0, 0, had_images, binding, success=False,
                                    error=str(exc), kind=exc.kind)
            return RoutedResponse(content="", model=str(request.get("model") or ""),
                                  error=str(exc), error_kind=exc.kind,
                                  had_images=had_images, vision_used=True, response_mode=ROUTE_DIRECT)

        # Direct mode: NO JSON parsing, NO partial, NO overreach. The vision
        # output is the user-facing answer as-is. Only log + wrap.
        self._log_vision_direct(res.prompt_tokens, res.completion_tokens, had_images,
                                binding, success=True)
        return RoutedResponse(
            content=res.content,
            reasoning=None,  # direct mode does not surface reasoning
            usage=res.usage,
            finish_reason=res.finish_reason,
            model=str(request.get("model") or ""),
            had_images=had_images,
            vision_used=True,
            response_mode=ROUTE_DIRECT,
        )

    def run_direct_stream(self, request: dict[str, Any]) -> Iterator[dict[str, Any]]:
        from ..core.prompt_presets import get_preset

        messages = request.get("messages") or []
        binding = self._binding()
        preset_name = preset_name_for(ROUTE_DIRECT, binding.level)
        system_prompt = get_preset(preset_name)
        user_text = _collect_user_text(messages)
        had_images = bool(find_image_blocks_in_last_user_message(messages))
        images = []
        if had_images:
            try:
                images = resolve_all_images(find_image_blocks_in_last_user_message(messages))
            except Exception as exc:  # noqa: BLE001
                yield {"error": f"图片处理失败: {type(exc).__name__}", "error_kind": "image_error"}
                return

        progress_on = self.settings.progress_mode != "off"
        if progress_on and had_images:
            yield {"progress": "[Agent Eyes] 直返模式：视觉模型直接回答中……"}

        provider = self._vision_provider()
        pt = ct = 0
        try:
            for delta in provider.stream(
                provider.build_vision_messages(system_prompt, user_text, images, binding),
                max_tokens=binding.max_vision_output,
                temperature=binding.temperature,
            ):
                if "usage" in delta:
                    u = delta["usage"]
                    pt = int(u.get("prompt_tokens", 0))
                    ct = int(u.get("completion_tokens", 0))
                yield delta
        except ProviderError as exc:
            self._log_vision_direct(pt, ct, had_images, binding, success=False,
                                    error=str(exc), kind=exc.kind)
            yield {"error": str(exc), "error_kind": exc.kind}
            return
        self._log_vision_direct(pt, ct, had_images, binding, success=True)

    def _log_vision_direct(self, pt, ct, had_images, binding, success, error="", kind=""):
        cost_cny = self.cost.estimate("vision", pt, ct)
        call = CallCost(
            role="vision_direct",
            provider=self.settings.vision.provider,
            model=self.settings.vision.model,
            prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct,
            cost_cny=cost_cny, had_image=had_images, vision_level=binding.level,
            success=success, error_kind=kind or ("success" if success else "provider_error"),
            message=error[:200] if not success else "",
        )
        self.cost.record(call)
        self.logger.log_call(call)

    # ------------------------------------------------------------------
    # Non-streaming
    # ------------------------------------------------------------------
    def handle(self, request: dict[str, Any]) -> RoutedResponse:
        # Explicit routing FIRST, before any model call (spec section 2).
        route = self.resolve_route(request)
        if route == ROUTE_DIRECT:
            return self.run_direct(request)
        return self._handle_to_main(request)

    def _handle_to_main(self, request: dict[str, Any]) -> RoutedResponse:
        messages = request.get("messages") or []
        model = str(request.get("model") or self.settings.local_model)
        last_user_blocks = find_image_blocks_in_last_user_message(messages)
        # Hash-dedupe routing: only a genuinely NEW image hash drives a vision
        # call. ZCode re-attaches stale images to the latest user message on
        # plain-text follow-ups; those are recognized as already-processed and
        # routed as a no-new-image turn (reuse if referenced, else plain text).
        has_new_image = (
            bool(last_user_blocks)
            and self.pipeline.last_user_has_new_image(last_user_blocks)
        )

        if has_new_image:
            vres = self.pipeline.run(messages, progress=None, last_user_blocks=last_user_blocks)
            if vres.error:
                return RoutedResponse(
                    content="",
                    model=model,
                    error=vres.error,
                    error_kind=vres.error_kind or "provider_error",
                    had_images=True,
                    vision_used=False,
                    response_mode=ROUTE_TO_MAIN,
                )
            had_images = vres.packet is not None
            forward_messages = vres.rewritten_messages
            vision_used = had_images
        elif _user_references_previous_image(_collect_user_text(messages)) and \
                self.pipeline.has_processed_any_image():
            # No NEW image this turn, but the user explicitly points back at the
            # previous image AND we have processed one before: reuse the cached
            # visual context as text for the main model. No vision model call.
            # This also covers ZCode re-attaching a stale image while the user
            # references it — reuse, never re-burn.
            reused = _reuse_rewritten_messages(self.pipeline, messages)
            if reused is not None:
                forward_messages = reused
            else:
                forward_messages = self.pipeline.strip_images(messages)
            had_images = False
            vision_used = False
        else:
            # Plain text (or stale re-attached image with no reference): strip
            # any re-attached image blocks so the main model isn't fed raw
            # base64, and forward as plain text. No vision call, no injection.
            forward_messages = (
                self.pipeline.strip_images(messages)
                if last_user_blocks else messages
            )
            had_images = False
            vision_used = False

        provider = self._main_provider()
        try:
            res = provider.forward(forward_messages, **self._main_kwargs(request))
        except ProviderError as exc:
            self._log_main(0, 0, had_images, success=False, error=str(exc), kind=exc.kind)
            return RoutedResponse(
                content="",
                model=model,
                error=str(exc),
                error_kind=exc.kind,
                had_images=had_images,
                vision_used=vision_used,
                response_mode=ROUTE_TO_MAIN,
            )

        self._log_main(
            res.prompt_tokens,
            res.completion_tokens,
            had_images,
            success=True,
        )
        return RoutedResponse(
            content=res.content,
            reasoning=res.reasoning if self.settings.main.enable_reasoning else None,
            usage=res.usage,
            finish_reason=res.finish_reason,
            model=model,
            had_images=had_images,
            vision_used=vision_used,
            response_mode=ROUTE_TO_MAIN,
        )

    # ------------------------------------------------------------------
    # Streaming: yields normalized delta dicts.
    # Delta keys: progress | reasoning | content | usage | finish_reason | error
    # ------------------------------------------------------------------
    def handle_stream(
        self, request: dict[str, Any]
    ) -> Iterator[dict[str, Any]]:
        # Explicit routing FIRST, before any model call (spec section 2).
        route = self.resolve_route(request)
        if route == ROUTE_DIRECT:
            yield from self.run_direct_stream(request)
            return
        yield from self._handle_to_main_stream(request)

    def _handle_to_main_stream(
        self, request: dict[str, Any]
    ) -> Iterator[dict[str, Any]]:
        messages = request.get("messages") or []
        last_user_blocks = find_image_blocks_in_last_user_message(messages)
        progress_on = self.settings.progress_mode != "off"
        had_images = False
        # Hash-dedupe routing: only a genuinely NEW image hash drives a vision
        # call. Stale images ZCode re-attaches are routed as a no-new-image
        # turn (reuse if referenced, else plain text with images stripped).
        has_new_image = (
            bool(last_user_blocks)
            and self.pipeline.last_user_has_new_image(last_user_blocks)
        )

        if has_new_image:
            collected: list[str] = []

            def collect(msg: str):
                collected.append(msg)

            vres = self.pipeline.run(
                messages, progress=collect, last_user_blocks=last_user_blocks
            )
            for p in collected:
                if progress_on:
                    yield {"progress": p}
            if vres.error:
                yield {"error": vres.error, "error_kind": vres.error_kind or "provider_error"}
                return
            had_images = vres.packet is not None
            forward_messages = vres.rewritten_messages
        elif _user_references_previous_image(_collect_user_text(messages)) and \
                self.pipeline.has_processed_any_image():
            # No NEW image this turn, but the user references the previous one
            # AND we have processed one before: reuse the cached visual context
            # as text. No vision model call, no re-resolve.
            reused = _reuse_rewritten_messages(self.pipeline, messages)
            if reused is not None:
                if progress_on:
                    yield {"progress": "[Agent Eyes] 本轮未检测到新图片，正在复用上一张图片的视觉上下文……"}
                forward_messages = reused
            else:
                forward_messages = self.pipeline.strip_images(messages)
        else:
            # Plain text (or stale re-attached image with no reference): strip
            # any re-attached image blocks and forward as plain text.
            forward_messages = (
                self.pipeline.strip_images(messages)
                if last_user_blocks else messages
            )

        provider = self._main_provider()
        pt = ct = 0
        try:
            for delta in provider.forward_stream(
                forward_messages, **self._main_kwargs(request)
            ):
                if "usage" in delta:
                    u = delta["usage"]
                    pt = int(u.get("prompt_tokens", 0))
                    ct = int(u.get("completion_tokens", 0))
                # Only forward reasoning if the user enabled passthrough.
                if "reasoning" in delta and not self.settings.main.enable_reasoning:
                    delta = {k: v for k, v in delta.items() if k != "reasoning"}
                yield delta
        except ProviderError as exc:
            self._log_main(pt, ct, had_images, success=False, error=str(exc), kind=exc.kind)
            yield {"error": str(exc), "error_kind": exc.kind}
            return
        except Exception as exc:  # noqa: BLE001
            self._log_main(pt, ct, had_images, success=False, error=str(exc), kind="stream_error")
            yield {"error": f"流式处理失败: {type(exc).__name__}", "error_kind": "stream_error"}
            return

        self._log_main(pt, ct, had_images, success=True)

    # ------------------------------------------------------------------
    def _log_main(
        self,
        pt: int,
        ct: int,
        had_images: bool,
        success: bool,
        error: str = "",
        kind: str = "",
    ) -> None:
        cost_cny = self.cost.estimate("main", pt, ct)
        # error_kind must be a stable English enum (spec fix 7.6); Chinese
        # explanation goes into message, not error_kind.
        ek = ""
        msg = ""
        if not success:
            ek = kind or "provider_error"
            msg = error or ""
        call = CallCost(
            role="main",
            provider=self.settings.main.provider,
            model=self.settings.main.model,
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=pt + ct,
            cost_cny=cost_cny,
            had_image=had_images,
            vision_level=self.settings.vision_level,
            success=success,
            error_kind=ek,
            message=msg,
        )
        self.cost.record(call)
        self.logger.log_call(call)


def _collect_user_text(messages: list[dict[str, Any]]) -> str:
    """Concatenate the text of the last user message as the focus hint."""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return extract_user_text_from_content(msg.get("content"))
    return ""


# Phrases that signal the user is explicitly pointing back at the previous
# image. Used ONLY to decide whether to reuse the cached visual context for a
# no-new-image turn — never to trigger a fresh vision call.
_IMAGE_REFERENCE_HINTS = (
    "这张图", "这张图片", "这一张图", "这个图", "这图",
    "上一张", "上一张图", "上一张图片", "上一图",
    "刚才那张", "刚才那张图", "刚才的图", "刚才那张图片",
    "之前那张", "之前那张图", "之前的图",
    "前一张", "前一张图",
    "上图", "此图", "该图",
    "图片里", "图片中", "图里", "图中",
    "图里的", "图中的", "图片里的", "图片中的",
)


def _user_references_previous_image(user_text: str) -> bool:
    """True iff the latest user text explicitly points at the previous image."""
    if not user_text:
        return False
    return any(hint in user_text for hint in _IMAGE_REFERENCE_HINTS)


def _reuse_rewritten_messages(
    pipeline: VisionPipeline, messages: list[dict[str, Any]]
) -> list[dict[str, Any]] | None:
    """If a reusable cached visual context exists, inject it before the last
    user turn and return the rewritten messages. Returns None when no reusable
    context is available (cache miss / never produced one)."""
    context_text = pipeline.reuse_last_context()
    if context_text is None:
        return None
    return pipeline.inject_reused_context(messages, context_text)


# ---------------------------------------------------------------------------
# Shared app context: a single Router + CostTracker + Logger per process.
# The gateway, CLI and GUI all reach for this.
# ---------------------------------------------------------------------------
@dataclass
class AppContext:
    settings: Settings
    cost: CostTracker
    logger: UsageLogger
    router: Router


def build_context(settings: Settings | None = None) -> AppContext:
    from ..config.settings import get_settings

    s = settings or get_settings(reload=True)
    logger = UsageLogger(s)
    cost = CostTracker(s)
    router = Router(s, cost, logger)
    return AppContext(settings=s, cost=cost, logger=logger, router=router)
