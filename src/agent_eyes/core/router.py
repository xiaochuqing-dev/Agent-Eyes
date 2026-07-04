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
from ..core.history_clean import clean_history_for_main_model
from ..core.tool_guard import (
    _NO_TOOLS_CONSTRAINT,
    DEFAULT_TOOL_MODE,
    TOOL_MODE_DISABLED,
    guard_content,
    guard_stream,
    normalize_tool_mode,
    should_inject_no_tools_constraint,
    should_strip_tool_fields,
    strip_tool_fields,
)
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
    # Real structured tool calls (agent client protocol). Forwarded verbatim;
    # never routed through the text guard.
    tool_calls: Any = None
    function_call: Any = None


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
    @property
    def tool_mode(self) -> str:
        """The active tool-handling mode (see tool_guard.ALL_TOOL_MODES)."""
        return normalize_tool_mode(getattr(self.settings, "tool_mode", DEFAULT_TOOL_MODE))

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
        """Pick the OpenAI params we forward from the inbound request.

        Tool-bearing fields (``tools`` / ``tool_choice`` / ``functions`` /
        ``function_call`` / ``parallel_tool_calls`` / ``web_search_options``)
        are FORWARDED to the main model in ``passthrough`` and
        ``block_fake_text_only`` modes, so the agent client keeps its tool
        capability. They are only withheld in ``disabled`` mode (where
        ``strip_tool_fields`` already removed them from the body upstream).
        """
        kw: dict[str, Any] = {}
        for k in ("temperature", "top_p", "stop"):
            if k in request and request[k] is not None:
                kw[k] = request[k]
        # Prefer max_completion_tokens, fall back to max_tokens.
        if request.get("max_completion_tokens") is not None:
            kw["max_tokens"] = request["max_completion_tokens"]
        elif request.get("max_tokens") is not None:
            kw["max_tokens"] = request["max_tokens"]
        # Forward real tool fields so agent clients (ZCode / Codex) keep their
        # tool-calling capability. Skipped in disabled mode (fields already
        # stripped from the body, and we don't want to re-introduce them).
        if self.tool_mode != TOOL_MODE_DISABLED:
            for k in (
                "tools",
                "tool_choice",
                "parallel_tool_calls",
                "functions",
                "function_call",
                "web_search_options",
            ):
                if k in request and request[k] is not None:
                    kw[k] = request[k]
        return kw

    def _prepare_main_messages(
        self,
        forward_messages: list[dict[str, Any]],
        original_messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Finalize the messages list sent to the main model.

        Two steps:

          1. **History cleaning**: strip old ``[Agent Eyes]`` progress hints,
             OLD injected visual-context blocks, and (in
             ``block_fake_text_only`` / ``disabled`` modes) old pseudo tool-call
             text. In ``passthrough`` / ``block_fake_text_only`` the agent
             client's real tool history (tool/function role messages and
             assistant ``tool_calls`` / ``function_call`` fields) is PRESERVED;
             it is only stripped in ``disabled`` mode. The fresh visual-context
             block for the CURRENT turn is preserved — the cleaner only drops
             OLD context blocks, and the fresh one is inserted AFTER cleaning
             in the pipeline's rewrite path. When the pipeline did a plain-text
             forward (no rewrite), we clean the raw history here.

          2. **No-tools constraint**: ONLY in ``disabled`` mode do we inject a
             short system message telling the main model it cannot call tools.
             In ``passthrough`` / ``block_fake_text_only`` the agent client's
             tool capability is preserved and no such constraint is injected.

        ``original_messages`` is the raw pre-routing message list, retained for
        diagnostics; the constraint decision now depends solely on ``tool_mode``.
        """
        cleaned = clean_history_for_main_model(forward_messages, tool_mode=self.tool_mode)
        if should_inject_no_tools_constraint(self.tool_mode):
            # Prepend the constraint as a LEADING system message, separate from
            # any visual-context system block (which must keep its header intact
            # so the history cleaner can still recognize it next turn). Prepend
            # so it frames the whole conversation and is not drowned by history.
            cleaned = [{"role": "system", "content": _NO_TOOLS_CONSTRAINT}] + cleaned
        return cleaned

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
        # The direct route still passes content through the fake-tool-text guard
        # so a vision model that hallucinates a tool-call *text* protocol never
        # leaks raw. Real structured tool_calls (if any) are forwarded verbatim.
        safe_content, blocked = guard_content(res.content or "", tool_mode=self.tool_mode)
        if blocked:
            self.logger.debug("pseudo_tool_call_blocked route=vision_direct")
        return RoutedResponse(
            content=safe_content,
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
        # Phase 1 problem 3: early stage hint so the direct route is never silent.
        if progress_on:
            yield {"progress": "[Agent Eyes] 直返模式：视觉模型直接回答中……"}

        provider = self._vision_provider()
        pt = ct = 0

        def _raw_deltas() -> Iterator[dict[str, Any]]:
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
            except Exception as exc:  # noqa: BLE001
                self._log_vision_direct(pt, ct, had_images, binding, success=False,
                                        error=str(exc), kind="stream_error")
                yield {"error": f"视觉模型流式失败: {type(exc).__name__}", "error_kind": "stream_error"}
                return
            self._log_vision_direct(pt, ct, had_images, binding, success=True)

        # The direct route still passes content through the fake-tool-text guard
        # so a vision model that hallucinates a tool-call *text* protocol never
        # leaks raw. Real structured tool_calls are forwarded untouched.
        yield from guard_stream(_raw_deltas(), logger=self.logger, tool_mode=self.tool_mode)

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
        # Tool-field handling depends on tool_mode: in ``disabled`` mode we strip
        # tool-bearing fields so they never reach the main model; in the other
        # modes they are preserved so agent clients keep their tool capability.
        request = strip_tool_fields(request, tool_mode=self.tool_mode, logger=self.logger)
        messages = request.get("messages") or []
        model = str(request.get("model") or self.settings.local_model)
        last_user_blocks = find_image_blocks_in_last_user_message(messages)

        # --- Classify the current turn's images (fail-closed on resolve error) ---
        # Unlike the old last_user_has_new_image() (which swallowed resolve
        # failures and could fall through to a reuse path injecting a *different*
        # image's context), classify_last_user_images() records the failure so
        # we can fail closed: return a safety error instead of ever substituting
        # an old image's visual context for an unreadable current one.
        cls = self.pipeline.classify_last_user_images(last_user_blocks)
        if cls.fetch_error:
            return RoutedResponse(
                content="",
                model=model,
                error=(
                    "检测到图片，但无法安全读取本轮图片，因此不会使用历史图片上下文替代。"
                    f"（{cls.fetch_error}）"
                ),
                error_kind="image_error",
                had_images=True,
                vision_used=False,
                response_mode=ROUTE_TO_MAIN,
            )

        user_refs_prev = _user_references_previous_image(_collect_user_text(messages))
        has_new_image = bool(cls.new_hashes)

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
        elif cls.known_hashes and user_refs_prev:
            # No NEW image this turn, but a previously-processed image is
            # re-attached AND the user references it: reuse ONLY the context
            # bound to those exact hashes (cross-image pollution guard). If the
            # bound context is missing, fail closed — strip the image and do
            # NOT inject anything, rather than substituting another image's
            # context.
            reused = _reuse_rewritten_messages_for_hashes(
                self.pipeline, messages, cls.known_hashes
            )
            if reused is not None:
                forward_messages = reused
            else:
                forward_messages = self.pipeline.strip_images(messages)
            had_images = False
            vision_used = False
        elif user_refs_prev and self.pipeline.has_processed_any_image():
            # No image in this turn at all, but the user explicitly points back
            # at the previous image: reuse the last binding's context. No vision
            # call, no re-resolve.
            reused = _reuse_rewritten_messages_for_hashes(self.pipeline, messages, [])
            if reused is not None:
                forward_messages = reused
            else:
                forward_messages = self.pipeline.strip_images(messages) \
                    if last_user_blocks else messages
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
            final_messages = self._prepare_main_messages(forward_messages, messages)
            res = provider.forward(final_messages, **self._main_kwargs(request))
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
        # Block pseudo tool-call *text* before it reaches the client. Real
        # structured tool_calls / function_call fields are forwarded verbatim
        # (they are the agent client's protocol, not prose to text-guard).
        safe_content, blocked = guard_content(res.content or "", tool_mode=self.tool_mode)
        if blocked:
            self.logger.debug("pseudo_tool_call_blocked route=non_stream")
        return RoutedResponse(
            content=safe_content,
            reasoning=res.reasoning if self.settings.main.enable_reasoning else None,
            usage=res.usage,
            finish_reason=res.finish_reason,
            model=model,
            had_images=had_images,
            vision_used=vision_used,
            response_mode=ROUTE_TO_MAIN,
            tool_calls=res.tool_calls,
            function_call=res.function_call,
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
        # Tool-field handling depends on tool_mode (see _handle_to_main).
        request = strip_tool_fields(request, tool_mode=self.tool_mode, logger=self.logger)
        messages = request.get("messages") or []
        last_user_blocks = find_image_blocks_in_last_user_message(messages)
        progress_on = self.settings.progress_mode != "off"
        had_images = False

        # Phase 1 problem 3: emit an EARLY stage hint so the user never stares
        # at a silent screen for tens of seconds while we classify images /
        # build the pipeline. This is the first thing yielded, before any model
        # call, so the client shows activity immediately on the first turn.
        if progress_on:
            yield {"progress": "[Agent Eyes] 已收到请求，正在判断路由……"}

        # Classify with fail-closed semantics (see _handle_to_main).
        cls = self.pipeline.classify_last_user_images(last_user_blocks)
        if cls.fetch_error:
            yield {
                "error": (
                    "检测到图片，但无法安全读取本轮图片，因此不会使用历史图片上下文替代。"
                    f"（{cls.fetch_error}）"
                ),
                "error_kind": "image_error",
            }
            return

        user_refs_prev = _user_references_previous_image(_collect_user_text(messages))
        has_new_image = bool(cls.new_hashes)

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
        elif cls.known_hashes and user_refs_prev:
            # Re-attached known image + user references it: reuse only the
            # context bound to these exact hashes (cross-image pollution guard).
            reused = _reuse_rewritten_messages_for_hashes(
                self.pipeline, messages, cls.known_hashes
            )
            if reused is not None:
                if progress_on:
                    yield {"progress": "[Agent Eyes] 已复用缓存视觉上下文，正在请求主模型……"}
                forward_messages = reused
            else:
                forward_messages = self.pipeline.strip_images(messages)
        elif user_refs_prev and self.pipeline.has_processed_any_image():
            # No image this turn but user references the previous one: reuse
            # the last binding's context. No vision call, no re-resolve.
            reused = _reuse_rewritten_messages_for_hashes(self.pipeline, messages, [])
            if reused is not None:
                if progress_on:
                    yield {"progress": "[Agent Eyes] 已复用缓存视觉上下文，正在请求主模型……"}
                forward_messages = reused
            else:
                forward_messages = (
                    self.pipeline.strip_images(messages)
                    if last_user_blocks else messages
                )
        else:
            # Plain text (or stale re-attached image with no reference): strip
            # any re-attached image blocks and forward as plain text.
            if progress_on:
                yield {"progress": "[Agent Eyes] 已进入纯文本模式，正在请求主模型……"}
            forward_messages = (
                self.pipeline.strip_images(messages)
                if last_user_blocks else messages
            )

        provider = self._main_provider()
        pt = ct = 0

        def _raw_deltas() -> Iterator[dict[str, Any]]:
            nonlocal pt, ct
            try:
                for delta in provider.forward_stream(
                    final_messages, **self._main_kwargs(request)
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

        # Clean the history (tool-mode-aware) + inject the no-tools constraint
        # (disabled mode only) before the main model sees it.
        final_messages = self._prepare_main_messages(forward_messages, messages)

        # Run the main-model delta stream through the fake-tool-text guard.
        # Clean content passes through (possibly after a short leading buffer);
        # a detected pseudo tool-call *text* fragment is replaced with the
        # notice and further content is suppressed while usage/finish_reason and
        # real structured tool_calls still flow through.
        yield from guard_stream(_raw_deltas(), logger=self.logger, tool_mode=self.tool_mode)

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
    context is available (cache miss / never produced one).

    Kept for backwards compatibility; new call sites prefer
    :func:`_reuse_rewritten_messages_for_hashes` which enforces the phase 1
    cross-image pollution guard.
    """
    context_text = pipeline.reuse_last_context()
    if context_text is None:
        return None
    return pipeline.inject_reused_context(messages, context_text)


def _reuse_rewritten_messages_for_hashes(
    pipeline: VisionPipeline,
    messages: list[dict[str, Any]],
    image_hashes: list[str],
) -> list[dict[str, Any]] | None:
    """Reuse visual context ONLY if it is bound to ``image_hashes``.

    Phase 1 cross-image pollution guard: when the current turn re-attaches a
    previously-processed image, we reuse the context bound to those EXACT
    hashes — never a different image's context. Pass an empty list when the
    current turn has no image (a pure-text reference to the previous image);
    in that case the last binding is used. Returns None when no matching bound
    context exists; the caller must then fail closed (strip + no injection)
    rather than substituting another image's context.
    """
    context_text = pipeline.reuse_context_for_hashes(image_hashes)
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
