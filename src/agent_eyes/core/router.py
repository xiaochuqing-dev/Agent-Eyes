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

from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

from ..config.settings import (
    PROGRESS_COMPACT,
    PROGRESS_VERBOSE,
    Settings,
    normalize_progress_mode,
)
from ..core.cost import CallCost, CostTracker
from ..core.privacy import PrivacyGate
from ..core.history_clean import (
    clean_history_for_main_model,
    current_visual_evidence,
    current_visual_evidence_hashes,
    current_visual_evidence_ids,
)
from ..core.request_state import RequestState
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
from ..core.vision_pipeline import ProgressFn, VisionPipeline, VisionReceipt
from ..logs.usage_logger import UsageLogger
from ..providers.base import ProviderCallResult, ProviderError
from ..providers.main_provider import make_main_provider
from ..providers.vision_provider import make_vision_provider
from ..utils.image import (
    extract_user_text_from_content,
    resolve_all_images,
    scan_last_user_image_attachments,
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

    def _progress_verbose(self) -> bool:
        return normalize_progress_mode(self.settings.progress_mode) == PROGRESS_VERBOSE

    def _progress_visual(self) -> bool:
        return normalize_progress_mode(self.settings.progress_mode) in (
            PROGRESS_COMPACT,
            PROGRESS_VERBOSE,
        )

    def _log_route_state(
        self,
        messages: list[dict[str, Any]],
        scan,
        cls,
        *,
        route_decision: str,
        reused_hashes: list[str] | None = None,
        progress_emitted: bool = False,
        status_suppressed: bool = False,
    ) -> None:
        """Write safe route metadata without message, URL, or file-path content."""
        last = messages[-1] if messages and isinstance(messages[-1], dict) else {}
        last_role = str(last.get("role") or "")
        is_tool_result_turn = last_role in ("tool", "function")
        is_internal_continue = is_tool_result_turn or bool(last.get("tool_calls"))
        short = lambda values: ",".join(str(value)[:12] for value in values) or "-"
        self.logger.debug(
            "route_state "
            f"current_turn_images_count="
            f"{len(scan.blocks) + len(scan.reference_hashes) + len(scan.unsupported_types)} "
            f"attachment_types={','.join(scan.source_types) or '-'} "
            f"current_turn_image_hashes={short(cls.all_last_user_hashes)} "
            f"new_image_hashes={short(cls.new_hashes)} "
            f"cached_current_image_hashes={short(cls.known_hashes)} "
            f"reused_visual_context_hashes={short(reused_hashes or [])} "
            f"route_decision={route_decision} "
            f"progress_emitted={str(progress_emitted).lower()} "
            f"is_tool_result_turn={str(is_tool_result_turn).lower()} "
            f"is_internal_agent_continue_turn={str(is_internal_continue).lower()} "
            f"status_suppressed={str(status_suppressed).lower()}"
        )

    def _log_request_lifecycle(self, state: RequestState) -> None:
        """Log request-safe lifecycle metadata without prompts or evidence."""
        self.logger.debug(
            "request_lifecycle "
            f"request_id={state.request_id} "
            f"route={state.route} "
            f"current_turn_has_image={str(state.current_turn_has_image).lower()} "
            f"current_turn_images_count={state.current_turn_images_count} "
            f"explicit_reference_previous_image="
            f"{str(state.explicit_reference_previous_image).lower()} "
            f"visual_evidence_injected={str(state.visual_evidence_injected).lower()} "
            f"main_payload_has_visual_evidence="
            f"{str(state.main_payload_has_visual_evidence).lower()} "
            f"stream_started={str(state.stream_started).lower()} "
            f"first_token_received={str(state.first_token_received).lower()} "
            f"stream_completed={str(state.stream_completed).lower()} "
            f"stream_error_type={state.stream_error or '-'} "
            f"fallback_attempted={str(state.fallback_attempted).lower()} "
            f"fallback_success={str(state.fallback_success).lower()} "
            f"cleanup_done={str(state.cleanup_done).lower()}"
        )
        self.logger.diagnostic(
            "request_lifecycle",
            request_id=state.request_id,
            route=state.route,
            current_turn_has_image=state.current_turn_has_image,
            current_turn_images_count=state.current_turn_images_count,
            current_turn_image_hashes=state.current_turn_image_hashes,
            evidence_hashes=state.evidence_hashes,
            main_payload_evidence_hashes=state.main_payload_evidence_hashes,
            fallback_attempted=state.fallback_attempted,
            fallback_payload_has_visual_evidence=state.fallback_payload_has_visual_evidence,
            fallback_success=state.fallback_success,
            fail_closed_triggered=state.fail_closed_triggered,
            fail_closed_reason=state.fail_closed_reason,
            cleanup_done=state.cleanup_done,
        )

    def _record_vision_receipts(self, state: RequestState) -> None:
        for receipt in state.vision_receipts:
            self.logger.diagnostic("vision_receipt", **receipt)

    def _cached_receipts_for_hashes(
        self,
        state: RequestState,
        image_hashes: list[str],
        prepared_messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        evidence_hashes = current_visual_evidence_ids(prepared_messages)
        receipts: list[dict[str, Any]] = []
        for index, image_hash in enumerate(image_hashes, start=1):
            evidence_hash = evidence_hashes[index - 1] if index <= len(evidence_hashes) else None
            receipts.append(
                asdict(
                    VisionReceipt(
                        request_id=state.request_id,
                        image_index=index,
                        image_hash=image_hash,
                        image_source_type="image_hash",
                        cache_hit=True,
                        vision_provider=self.settings.vision.provider,
                        vision_called=False,
                        vision_parse_success=True,
                        visual_evidence_exists=bool(evidence_hash),
                        evidence_hash=evidence_hash,
                        final_status="cached" if evidence_hash else "failed",
                        error_type=None if evidence_hash else "cache_invalid",
                        error_message_safe=None if evidence_hash else "缓存视觉证据缺失",
                    )
                )
            )
        return receipts

    def _validate_main_visual_evidence(
        self,
        state: RequestState,
        final_messages: list[dict[str, Any]],
    ) -> tuple[bool, str]:
        """Validate current-turn receipts and prepared payload as one hard gate."""
        payload_image_hashes = current_visual_evidence_hashes(final_messages)
        payload_evidence_hashes = current_visual_evidence_ids(final_messages)
        state.main_payload_evidence_hashes = list(payload_evidence_hashes)
        state.main_payload_has_visual_evidence = bool(payload_image_hashes)
        state.visual_evidence_injected = bool(payload_evidence_hashes)

        receipts = state.vision_receipts
        successful_statuses = {"success", "cached"}
        successful = [r for r in receipts if r.get("final_status") in successful_statuses]
        failed = [r for r in receipts if r.get("final_status") not in successful_statuses]
        expected_evidence_hashes = [
            str(r["evidence_hash"])
            for r in successful
            if r.get("evidence_hash")
        ]
        state.evidence_hashes = list(expected_evidence_hashes)

        for receipt in receipts:
            image_hash = receipt.get("image_hash")
            evidence_hash = receipt.get("evidence_hash")
            receipt["main_payload_contains_this_hash"] = bool(
                image_hash and image_hash in payload_image_hashes
            )
            receipt["evidence_injected_to_main"] = bool(
                receipt.get("final_status") in successful_statuses
                and evidence_hash
                and evidence_hash in payload_evidence_hashes
            )

        reason = ""
        if state.current_turn_has_image:
            if len(receipts) != state.current_turn_images_count:
                reason = "vision_receipt_count_mismatch"
            elif state.current_turn_image_hashes != payload_image_hashes:
                reason = "current_turn_image_hash_mismatch"
            elif expected_evidence_hashes != payload_evidence_hashes:
                reason = "evidence_hash_mismatch"
            elif any(
                not (r.get("cache_hit") or r.get("vision_raw_received"))
                or not r.get("visual_evidence_exists")
                or not r.get("evidence_injected_to_main")
                or not r.get("main_payload_contains_this_hash")
                for r in successful
            ):
                reason = "receipt_evidence_incomplete"
            elif self.settings.vision_failure_policy == "strict" and failed:
                reason = "strict_image_failure"
            elif not successful:
                reason = "no_visual_evidence"

        valid = not reason
        state.fail_closed_triggered = not valid
        state.fail_closed_reason = reason
        self.logger.diagnostic(
            "main_visual_evidence_validation",
            request_id=state.request_id,
            route=state.route,
            current_turn_has_image=state.current_turn_has_image,
            current_turn_images_count=state.current_turn_images_count,
            current_turn_image_hashes=state.current_turn_image_hashes,
            vision_receipts_count=len(receipts),
            vision_success_hashes=[r.get("image_hash") for r in successful],
            cache_hit_hashes=[r.get("image_hash") for r in receipts if r.get("cache_hit")],
            failed_image_hashes=[r.get("image_hash") for r in failed],
            current_turn_visual_evidence_exists=current_visual_evidence(final_messages) is not None,
            evidence_hashes=expected_evidence_hashes,
            evidence_image_count=len(successful),
            evidence_injected_to_main=state.visual_evidence_injected,
            main_payload_has_visual_evidence=state.main_payload_has_visual_evidence,
            main_payload_evidence_hashes=payload_evidence_hashes,
            payload_after_history_clean_has_evidence=bool(payload_image_hashes),
            payload_after_truncation_has_evidence=bool(payload_image_hashes),
            fallback_attempted=state.fallback_attempted,
            fallback_payload_has_visual_evidence=state.fallback_payload_has_visual_evidence,
            fail_closed_triggered=state.fail_closed_triggered,
            fail_closed_reason=reason,
        )
        return valid, reason

    def _merge_hash_references(self, scan, cls) -> list[str]:
        """Classify explicit hash-only image references against bound contexts."""
        missing: list[str] = []
        for image_hash in scan.reference_hashes:
            if image_hash not in cls.all_last_user_hashes:
                cls.all_last_user_hashes.append(image_hash)
            if self.pipeline.reuse_context_for_hashes([image_hash]) is None:
                missing.append(image_hash)
            elif image_hash not in cls.known_hashes:
                cls.known_hashes.append(image_hash)
        return missing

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
        scan = scan_last_user_image_attachments(messages)
        if scan.unsupported_types or scan.reference_hashes:
            return RoutedResponse(
                content="",
                model=str(request.get("model") or ""),
                error="检测到图片附件，但当前附件结构缺少可读取的图片来源。",
                error_kind="image_error",
                had_images=True,
                vision_used=False,
                response_mode=ROUTE_DIRECT,
            )
        # Direct route: only resolve images from the CURRENT turn so stale
        # history images are not re-fetched on every follow-up. The vision
        # model is still called either way (direct's defined behavior).
        had_images = bool(scan.blocks)

        # Resolve images if present (direct mode still passes them to vision).
        images = []
        if had_images:
            try:
                images = resolve_all_images(scan.blocks)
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
        scan = scan_last_user_image_attachments(messages)
        if scan.unsupported_types or scan.reference_hashes:
            yield {
                "error": "检测到图片附件，但当前附件结构缺少可读取的图片来源。",
                "error_kind": "image_error",
            }
            return
        had_images = bool(scan.blocks)
        images = []
        if had_images:
            try:
                images = resolve_all_images(scan.blocks)
            except Exception as exc:  # noqa: BLE001
                yield {"error": f"图片处理失败: {type(exc).__name__}", "error_kind": "image_error"}
                return

        if self._progress_verbose() or (had_images and self._progress_visual()):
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
        state = RequestState.create(route=route)
        try:
            if route == ROUTE_DIRECT:
                return self.run_direct(request)
            return self._handle_to_main(request, state)
        finally:
            state.cleanup()
            self._log_request_lifecycle(state)

    def _handle_to_main(
        self,
        request: dict[str, Any],
        state: RequestState,
    ) -> RoutedResponse:
        # Tool-field handling depends on tool_mode: in ``disabled`` mode we strip
        # tool-bearing fields so they never reach the main model; in the other
        # modes they are preserved so agent clients keep their tool capability.
        request = strip_tool_fields(request, tool_mode=self.tool_mode, logger=self.logger)
        messages = request.get("messages") or []
        model = str(request.get("model") or self.settings.local_model)
        scan = scan_last_user_image_attachments(messages)
        last_user_blocks = scan.blocks
        state.current_turn_images_count = (
            len(scan.blocks) + len(scan.reference_hashes) + len(scan.unsupported_types)
        )
        state.current_turn_has_image = state.current_turn_images_count > 0
        if scan.unsupported_types:
            empty_cls = self.pipeline.classify_last_user_images([])
            self._log_route_state(
                messages,
                scan,
                empty_cls,
                route_decision="unsupported_attachment",
                status_suppressed=True,
            )
            return RoutedResponse(
                content="",
                model=model,
                error="检测到图片附件，但当前附件结构缺少可读取的图片来源。",
                error_kind="image_error",
                had_images=True,
                vision_used=False,
                response_mode=ROUTE_TO_MAIN,
            )

        # --- Classify the current turn's images (fail-closed on resolve error) ---
        # Unlike the old last_user_has_new_image() (which swallowed resolve
        # failures and could fall through to a reuse path injecting a *different*
        # image's context), classify_last_user_images() records the failure so
        # we can fail closed: return a safety error instead of ever substituting
        # an old image's visual context for an unreadable current one.
        cls = self.pipeline.classify_last_user_images(last_user_blocks)
        missing_reference_hashes = self._merge_hash_references(scan, cls)
        state.current_turn_image_hashes = list(cls.all_last_user_hashes)
        if missing_reference_hashes:
            self._log_route_state(
                messages,
                scan,
                cls,
                route_decision="current_image_cache_missing",
                status_suppressed=True,
            )
            return RoutedResponse(
                content="",
                model=model,
                error="检测到当前轮图片引用，但对应的缓存视觉上下文缺失。",
                error_kind="image_error",
                had_images=True,
                vision_used=False,
                response_mode=ROUTE_TO_MAIN,
            )
        user_refs_prev = _user_references_previous_image(
            _current_turn_user_text(messages)
        )
        state.explicit_reference_previous_image = user_refs_prev
        has_new_image = bool(cls.new_hashes)

        if last_user_blocks:
            state.should_call_vision = has_new_image
            vres = self.pipeline.run(
                messages,
                progress=None,
                last_user_blocks=last_user_blocks,
                classification=cls,
                request_id=state.request_id,
            )
            state.vision_receipts = [asdict(receipt) for receipt in vres.vision_receipts]
            if vres.error:
                state.fail_closed_triggered = True
                state.fail_closed_reason = vres.error_kind or "image_error"
                self._validate_main_visual_evidence(state, [])
                self._record_vision_receipts(state)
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
            vision_used = any(
                item.whether_called_vision for item in vres.per_image_results
            )
        elif cls.known_hashes:
            state.should_reuse_last_visual_context = True
            # A current-turn attachment remains an image request even when its
            # hash is already known. Wording must not downgrade it to text.
            reused = _reuse_rewritten_messages_for_hashes(
                self.pipeline, messages, cls.known_hashes
            )
            if reused is None:
                self._log_route_state(
                    messages,
                    scan,
                    cls,
                    route_decision="current_image_cache_missing",
                    status_suppressed=True,
                )
                return RoutedResponse(
                    content="",
                    model=model,
                    error="检测到当前轮图片，但对应的缓存视觉上下文缺失。",
                    error_kind="image_error",
                    had_images=True,
                    vision_used=False,
                    response_mode=ROUTE_TO_MAIN,
                )
            forward_messages = reused
            had_images = True
            vision_used = False
            state.vision_receipts = self._cached_receipts_for_hashes(
                state, cls.known_hashes, reused
            )
        elif user_refs_prev and self.pipeline.has_processed_any_image():
            state.should_reuse_last_visual_context = True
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
            state.should_use_pure_text = True

        route_decision = (
            "vision_new" if has_new_image
            else "reuse_current_image" if cls.known_hashes
            else "reuse_previous_image"
            if user_refs_prev and self.pipeline.has_processed_any_image()
            else "pure_text"
        )
        state.route = route_decision
        self._log_route_state(
            messages,
            scan,
            cls,
            route_decision=route_decision,
            reused_hashes=(
                cls.known_hashes
                or (
                    self.pipeline.last_binding.image_hashes
                    if route_decision == "reuse_previous_image"
                    and self.pipeline.last_binding is not None
                    else []
                )
            ),
            status_suppressed=not self._progress_verbose() and not has_new_image,
        )

        try:
            final_messages = self._prepare_main_messages(forward_messages, messages)
            evidence = current_visual_evidence(final_messages)
            state.current_turn_visual_evidence = evidence
            valid_evidence, _reason = self._validate_main_visual_evidence(
                state, final_messages
            )
            if state.vision_receipts:
                self._record_vision_receipts(state)
            if not valid_evidence:
                return RoutedResponse(
                    content="",
                    model=model,
                    error="检测到当前轮图片，但主模型请求缺少视觉证据。",
                    error_kind="image_error",
                    had_images=True,
                    vision_used=vision_used,
                    response_mode=ROUTE_TO_MAIN,
                )
            provider = self._main_provider()
            state.should_call_main = True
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
            reasoning=(
                res.reasoning
                if self.settings.main.enable_reasoning or request.get("_preserve_reasoning")
                else None
            ),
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
        state = RequestState.create(route=route)
        try:
            if route == ROUTE_DIRECT:
                yield from self.run_direct_stream(request)
                return
            yield from self._handle_to_main_stream(request, state)
        finally:
            state.cleanup()
            self._log_request_lifecycle(state)

    def _handle_to_main_stream(
        self,
        request: dict[str, Any],
        state: RequestState,
    ) -> Iterator[dict[str, Any]]:
        # Tool-field handling depends on tool_mode (see _handle_to_main).
        request = strip_tool_fields(request, tool_mode=self.tool_mode, logger=self.logger)
        messages = request.get("messages") or []
        scan = scan_last_user_image_attachments(messages)
        last_user_blocks = scan.blocks
        progress_emitted = False
        had_images = False
        state.current_turn_images_count = (
            len(scan.blocks) + len(scan.reference_hashes) + len(scan.unsupported_types)
        )
        state.current_turn_has_image = state.current_turn_images_count > 0

        if scan.unsupported_types:
            cls = self.pipeline.classify_last_user_images([])
            self._log_route_state(
                messages, scan, cls, route_decision="unsupported_attachment",
                status_suppressed=True,
            )
            yield {
                "error": "检测到图片附件，但当前附件结构缺少可读取的图片来源。",
                "error_kind": "image_error",
            }
            return

        if self._progress_verbose():
            progress_emitted = True
            state.progress_emitted = True
            yield {"progress": "[Agent Eyes] 已收到请求，正在判断路由……"}

        # Classify with fail-closed semantics (see _handle_to_main).
        cls = self.pipeline.classify_last_user_images(last_user_blocks)
        missing_reference_hashes = self._merge_hash_references(scan, cls)
        state.current_turn_image_hashes = list(cls.all_last_user_hashes)
        if missing_reference_hashes:
            self._log_route_state(
                messages,
                scan,
                cls,
                route_decision="current_image_cache_missing",
                progress_emitted=progress_emitted,
                status_suppressed=not progress_emitted,
            )
            yield {
                "error": "检测到当前轮图片引用，但对应的缓存视觉上下文缺失。",
                "error_kind": "image_error",
            }
            return
        user_refs_prev = _user_references_previous_image(
            _current_turn_user_text(messages)
        )
        state.explicit_reference_previous_image = user_refs_prev
        has_new_image = bool(cls.new_hashes)

        if last_user_blocks:
            state.should_call_vision = has_new_image
            collected: list[str] = []

            def collect(msg: str):
                collected.append(msg)

            vres = self.pipeline.run(
                messages,
                progress=collect if self._progress_visual() else None,
                last_user_blocks=last_user_blocks,
                classification=cls,
                request_id=state.request_id,
            )
            state.vision_receipts = [asdict(receipt) for receipt in vres.vision_receipts]
            for p in collected:
                progress_emitted = True
                state.progress_emitted = True
                yield {"progress": p}
            if vres.error:
                state.fail_closed_triggered = True
                state.fail_closed_reason = vres.error_kind or "image_error"
                self._validate_main_visual_evidence(state, [])
                self._record_vision_receipts(state)
                yield {"error": vres.error, "error_kind": vres.error_kind or "provider_error"}
                return
            had_images = vres.packet is not None
            forward_messages = vres.rewritten_messages
            route_decision = (
                "vision_new"
                if any(item.whether_called_vision for item in vres.per_image_results)
                else "reuse_current_image"
            )
        elif cls.known_hashes:
            state.should_reuse_last_visual_context = True
            reused = _reuse_rewritten_messages_for_hashes(
                self.pipeline, messages, cls.known_hashes
            )
            if reused is None:
                self._log_route_state(
                    messages, scan, cls, route_decision="current_image_cache_missing",
                    status_suppressed=not progress_emitted,
                )
                yield {
                    "error": "检测到当前轮图片，但对应的缓存视觉上下文缺失。",
                    "error_kind": "image_error",
                }
                return
            if self._progress_visual():
                progress_emitted = True
                state.progress_emitted = True
                yield {"progress": "[Agent Eyes] 已复用当前图片的缓存视觉上下文。"}
            forward_messages = reused
            had_images = True
            route_decision = "reuse_current_image"
            state.vision_receipts = self._cached_receipts_for_hashes(
                state, cls.known_hashes, reused
            )
        elif user_refs_prev and self.pipeline.has_processed_any_image():
            state.should_reuse_last_visual_context = True
            # No image this turn but user references the previous one: reuse
            # the last binding's context. No vision call, no re-resolve.
            reused = _reuse_rewritten_messages_for_hashes(self.pipeline, messages, [])
            if reused is not None:
                if self._progress_visual():
                    progress_emitted = True
                    state.progress_emitted = True
                    yield {"progress": "[Agent Eyes] 已复用上一张图片的视觉上下文。"}
                forward_messages = reused
            else:
                forward_messages = (
                    self.pipeline.strip_images(messages)
                    if last_user_blocks else messages
                )
            route_decision = "reuse_previous_image"
        else:
            state.should_use_pure_text = True
            if self._progress_verbose():
                progress_emitted = True
                state.progress_emitted = True
                yield {"progress": "[Agent Eyes] 本轮未调用视觉模型，正在请求主模型……"}
            forward_messages = (
                self.pipeline.strip_images(messages)
                if last_user_blocks else messages
            )
            route_decision = "pure_text"

        state.route = route_decision

        self._log_route_state(
            messages,
            scan,
            cls,
            route_decision=route_decision,
            reused_hashes=(
                cls.known_hashes
                or (
                    self.pipeline.last_binding.image_hashes
                    if route_decision == "reuse_previous_image"
                    and self.pipeline.last_binding is not None
                    else []
                )
            ),
            progress_emitted=progress_emitted,
            status_suppressed=not progress_emitted,
        )

        # Prepare the main request once. Streaming and its optional non-stream
        # fallback must use the same messages and keyword arguments.
        final_messages = self._prepare_main_messages(forward_messages, messages)
        main_kwargs = self._main_kwargs(request)
        evidence = current_visual_evidence(final_messages)
        state.current_turn_visual_evidence = evidence
        valid_evidence, _reason = self._validate_main_visual_evidence(
            state, final_messages
        )
        if state.vision_receipts:
            self._record_vision_receipts(state)
        if not valid_evidence:
            yield {
                "error": "检测到当前轮图片，但主模型请求缺少视觉证据。",
                "error_kind": "image_error",
            }
            return

        state.should_call_main = True
        provider = self._main_provider()
        pt = ct = 0

        def _raw_deltas() -> Iterator[dict[str, Any]]:
            nonlocal pt, ct
            provider_stream = None

            def _fallback_deltas(res: ProviderCallResult) -> Iterator[dict[str, Any]]:
                if res.reasoning and self.settings.main.enable_reasoning:
                    state.first_token_received = True
                    yield {"reasoning": res.reasoning}
                if res.content:
                    state.first_token_received = True
                    yield {"content": res.content}
                structured: dict[str, Any] = {}
                if res.tool_calls:
                    structured["tool_calls"] = res.tool_calls
                if res.function_call:
                    structured["function_call"] = res.function_call
                if structured:
                    state.first_token_received = True
                    yield structured
                lifecycle: dict[str, Any] = {
                    "finish_reason": res.finish_reason or "stop",
                }
                if res.usage:
                    lifecycle["usage"] = res.usage
                yield lifecycle

            try:
                state.stream_started = True
                provider_stream = provider.forward_stream(final_messages, **main_kwargs)
                for delta in provider_stream:
                    state.pending_delta = delta
                    if "usage" in delta:
                        u = delta["usage"]
                        pt = int(u.get("prompt_tokens", 0))
                        ct = int(u.get("completion_tokens", 0))
                    if any(
                        key in delta
                        for key in (
                            "content",
                            "reasoning",
                            "tool_calls",
                            "function_call",
                            "finish_reason",
                            "usage",
                        )
                    ):
                        state.first_token_received = True
                    # Only forward reasoning if the user enabled passthrough.
                    if (
                        "reasoning" in delta
                        and not self.settings.main.enable_reasoning
                        and not request.get("_preserve_reasoning")
                    ):
                        delta = {k: v for k, v in delta.items() if k != "reasoning"}
                    yield delta
                    state.pending_delta = None
                state.stream_completed = True
            except ProviderError as exc:
                cause = exc.__cause__ or exc
                state.stream_error = exc.kind
                self.logger.debug(
                    "main_stream_provider_error "
                    f"kind={exc.kind} type={type(cause).__name__}"
                )
                self._log_main(pt, ct, had_images, success=False, error=str(exc), kind=exc.kind)
                if exc.kind == "provider_stream_error" and not state.first_token_received:
                    state.fallback_attempted = True
                    state.fallback_payload_has_visual_evidence = bool(
                        current_visual_evidence_hashes(final_messages)
                    )
                    try:
                        fallback = provider.forward(final_messages, **main_kwargs)
                    except ProviderError as fallback_exc:
                        state.stream_error = fallback_exc.kind
                        self.logger.debug(
                            "main_stream_fallback_error "
                            f"kind={fallback_exc.kind} type={type(fallback_exc).__name__}"
                        )
                        self._log_main(
                            0,
                            0,
                            had_images,
                            success=False,
                            error=str(fallback_exc),
                            kind=fallback_exc.kind,
                        )
                    except Exception as fallback_exc:  # noqa: BLE001
                        state.stream_error = "provider_stream_error"
                        self.logger.debug(
                            "main_stream_fallback_error "
                            f"kind=provider_stream_error type={type(fallback_exc).__name__}"
                        )
                    else:
                        state.fallback_success = True
                        state.stream_completed = True
                        self._log_main(
                            fallback.prompt_tokens,
                            fallback.completion_tokens,
                            had_images,
                            success=True,
                        )
                        yield from _fallback_deltas(fallback)
                        return
                if exc.kind != "provider_stream_error":
                    yield {"error": str(exc), "error_kind": exc.kind}
                    return
                yield {
                    "error": "上游模型响应中断，请稍后重试。",
                    "error_kind": "provider_stream_error",
                }
                return
            except Exception as exc:  # noqa: BLE001
                state.stream_error = "provider_stream_error"
                self.logger.debug(
                    "main_stream_unexpected_error "
                    f"type={type(exc).__name__}"
                )
                self._log_main(
                    pt,
                    ct,
                    had_images,
                    success=False,
                    error="上游模型响应中断，请稍后重试。",
                    kind="provider_stream_error",
                )
                if not state.first_token_received:
                    state.fallback_attempted = True
                    state.fallback_payload_has_visual_evidence = bool(
                        current_visual_evidence_hashes(final_messages)
                    )
                    try:
                        fallback = provider.forward(final_messages, **main_kwargs)
                    except Exception as fallback_exc:  # noqa: BLE001
                        self.logger.debug(
                            "main_stream_fallback_error "
                            f"kind=provider_stream_error type={type(fallback_exc).__name__}"
                        )
                    else:
                        state.fallback_success = True
                        state.stream_completed = True
                        self._log_main(
                            fallback.prompt_tokens,
                            fallback.completion_tokens,
                            had_images,
                            success=True,
                        )
                        yield from _fallback_deltas(fallback)
                        return
                yield {
                    "error": "上游模型响应中断，请稍后重试。",
                    "error_kind": "provider_stream_error",
                }
                return
            finally:
                if provider_stream is not None and hasattr(provider_stream, "close"):
                    provider_stream.close()
            self._log_main(pt, ct, had_images, success=True)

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


def _current_turn_user_text(messages: list[dict[str, Any]]) -> str:
    """Return text only when the request itself ends in a user message."""
    if not messages or not isinstance(messages[-1], dict):
        return ""
    if messages[-1].get("role") != "user":
        return ""
    return extract_user_text_from_content(messages[-1].get("content"))


# Phrases that signal the user is explicitly pointing back at the previous
# image. Used ONLY to decide whether to reuse the cached visual context for a
# no-new-image turn — never to trigger a fresh vision call.
_IMAGE_REFERENCE_HINTS = (
    "这张图", "这张图片", "这一张图", "这个图", "这图",
    "这些图", "这些图片", "这几张图", "这几张图片", "这两张图", "这两张图片",
    "上一张", "上一张图", "上一张图片", "上一图",
    "上面几张图", "上面两张图", "上面的图", "上面的图片",
    "刚才那张", "刚才那张图", "刚才的图", "刚才那张图片",
    "刚才那几张图", "刚才那两张图", "刚才那些图", "刚才那些图片",
    "之前那张", "之前那张图", "之前的图",
    "之前那几张图", "之前那两张图", "之前那些图",
    "前一张", "前一张图",
    "第一张", "第1张", "第二张", "第2张", "两张图", "几张图",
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
    if not image_hashes:
        context_text = context_text.replace(
            '"evidence_source": "current_turn_images"',
            '"evidence_source": "historical_images"',
            1,
        )
    base_messages = pipeline.strip_images(messages) if image_hashes else messages
    return pipeline.inject_reused_context(base_messages, context_text)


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
