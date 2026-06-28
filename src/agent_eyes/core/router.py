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
from ..core.vision_pipeline import ProgressFn, VisionPipeline
from ..logs.usage_logger import UsageLogger
from ..providers.base import ProviderCallResult, ProviderError
from ..providers.main_provider import make_main_provider
from ..utils.image import find_image_blocks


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
    # Non-streaming
    # ------------------------------------------------------------------
    def handle(self, request: dict[str, Any]) -> RoutedResponse:
        messages = request.get("messages") or []
        had_images = bool(find_image_blocks(messages))
        model = self.settings.local_model

        if had_images:
            vres = self.pipeline.run(messages, progress=None)
            if vres.error:
                return RoutedResponse(
                    content="",
                    model=model,
                    error=vres.error,
                    error_kind=vres.error_kind or "provider_error",
                    had_images=True,
                    vision_used=False,
                )
            forward_messages = vres.rewritten_messages
            vision_used = vres.packet is not None
        else:
            forward_messages = messages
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
        )

    # ------------------------------------------------------------------
    # Streaming: yields normalized delta dicts.
    # Delta keys: progress | reasoning | content | usage | finish_reason | error
    # ------------------------------------------------------------------
    def handle_stream(
        self, request: dict[str, Any]
    ) -> Iterator[dict[str, Any]]:
        messages = request.get("messages") or []
        had_images = bool(find_image_blocks(messages))
        progress_on = self.settings.progress_mode != "off"

        def emit_progress(msg: str):
            if progress_on:
                yield {"progress": msg}

        if had_images:
            # The pipeline wants a callback; we adapt it to the generator by
            # collecting progress strings, then yielding them before forwarding.
            collected: list[str] = []

            def collect(msg: str):
                collected.append(msg)

            vres = self.pipeline.run(messages, progress=collect)
            for p in collected:
                if progress_on:
                    yield {"progress": p}
            if vres.error:
                yield {"error": vres.error, "error_kind": vres.error_kind or "provider_error"}
                return
            forward_messages = vres.rewritten_messages
        else:
            forward_messages = messages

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
