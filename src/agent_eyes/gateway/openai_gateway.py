"""OpenAI-compatible gateway (spec section 5 / 6).

Exposes:
  GET  /v1/models
  POST /v1/chat/completions   (stream + non-stream)
  GET  /v1/health             (local health check for GUI / cc-switch)

The gateway only binds to 127.0.0.1 by default (spec section 15). All business
logic lives in core.Router; this layer is a thin HTTP adapter.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .. import LOCAL_DEFAULT_MODEL
from ..core.router import AppContext, build_context
from .errors import openai_error_response
from .models import models_list, shape_non_stream
from .stream import sse_stream

# Module-level app context, lazily built once per process.
_ctx: AppContext | None = None


def get_context() -> AppContext:
    global _ctx
    if _ctx is None:
        _ctx = build_context()
    return _ctx


def reset_context() -> None:
    """Force a rebuild on next request (used after the GUI saves new config)."""
    global _ctx
    _ctx = None


def create_app() -> FastAPI:
    app = FastAPI(
        title="Agent Eyes",
        description="Local AI vision gateway (OpenAI-compatible).",
        version="1.0.0",
    )

    @app.get("/v1/models")
    async def list_models():
        ctx = get_context()
        from .. import LOCAL_MODELS

        return models_list(*LOCAL_MODELS)

    @app.get("/v1/health")
    async def health():
        ctx = get_context()
        return {
            "status": "ok",
            "service": "agent-eyes",
            "version": "1.0.0",
            "model": ctx.settings.local_model,
            "vision_level": ctx.settings.vision_level,
            "today_cost_cny": round(ctx.cost.today_cost(), 6),
            "cumulative_cost_cny": round(ctx.cost.cumulative_cost(), 6),
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        ctx = get_context()
        try:
            body = await request.json()
        except Exception:
            return openai_error_response(
                "请求体不是合法 JSON。", err_type="invalid_request_error", status=400
            )

        if not isinstance(body, dict) or "messages" not in body:
            return openai_error_response(
                "请求缺少 messages 字段。",
                err_type="invalid_request_error",
                status=400,
            )

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return openai_error_response(
                "messages 必须是非空数组。",
                err_type="invalid_request_error",
                status=400,
            )

        stream = bool(body.get("stream", False))
        # The requested model drives routing (vision_direct vs vision_to_main).
        # Default to the legacy main-vision model for back-compat.
        from .. import LOCAL_DEFAULT_MODEL

        model_name = str(body.get("model") or LOCAL_DEFAULT_MODEL)

        if stream:
            return StreamingResponse(
                sse_stream(ctx.router, body, model_name),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "Connection": "keep-alive",
                },
            )

        # Non-streaming
        try:
            resp = ctx.router.handle(body)
        except Exception as exc:  # noqa: BLE001 - never leak a raw traceback
            return openai_error_response(
                f"内部错误: {type(exc).__name__}",
                err_type="api_error",
                status=500,
            )

        if resp.error:
            # Vision/main errors: return an OpenAI-shaped error.
            status = 502 if resp.error_kind in ("vision_error", "provider_error") else 500
            kind_map = {
                "vision_error": "api_error",
                "auth_error": "invalid_request_error",
                "insufficient_quota": "insufficient_quota",
                "rate_limited": "rate_limit_exceeded",
            }
            return openai_error_response(
                resp.error,
                err_type=kind_map.get(resp.error_kind, "api_error"),
                code=resp.error_kind,
                status=status,
            )

        return JSONResponse(shape_non_stream(resp, model_name))

    # ------------------------------------------------------------------
    # POST /v1/responses  — Codex Responses API compatibility (V1.1).
    # Converts the Responses request into the internal chat shape, delegates
    # to the SAME Router (so dual routing / vision / B-layer all work), then
    # shapes the result back into Responses-API style JSON.
    # ------------------------------------------------------------------
    @app.post("/v1/responses")
    async def responses_api(request: Request):
        ctx = get_context()
        try:
            body = await request.json()
        except Exception:
            return openai_error_response(
                "请求体不是合法 JSON。", err_type="invalid_request_error", status=400
            )

        if not isinstance(body, dict):
            return openai_error_response(
                "请求体必须是 JSON 对象。",
                err_type="invalid_request_error", status=400,
            )

        # --- Capture the FULL raw Codex request for diagnosis ---
        import json as _json
        import os as _os
        from datetime import datetime as _dt
        from ..config.storage import default_data_dir as _ddd
        try:
            _raw_log = _ddd() / "codex_raw_request.json"
            _safe_body = _json.dumps(body, ensure_ascii=False, indent=2)
            # Redact any api_key field
            if isinstance(body, dict) and "api_key" in body:
                _safe_body = _safe_body.replace(str(body["api_key"]), "***REDACTED***")
            _entry = f"=== {_dt.now().isoformat(timespec='seconds')} ===\n{_safe_body}\n\n"
            with open(_raw_log, "a", encoding="utf-8") as _f:
                _f.write(_entry)
        except Exception:
            pass

        from .responses import responses_request_to_chat, shape_responses_non_stream, responses_sse_stream
        from .. import LOCAL_DEFAULT_MODEL

        chat_body = responses_request_to_chat(body)
        model_name = chat_body.get("model") or LOCAL_DEFAULT_MODEL
        stream = bool(chat_body.get("stream", False))

        if stream:
            # Pass the raw Codex body + headers for diagnostic logging.
            raw_headers = {k: v for k, v in request.headers.items()}
            return StreamingResponse(
                responses_sse_stream(ctx.router, chat_body, model_name, raw_body=body, raw_headers=raw_headers),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "Connection": "keep-alive",
                },
            )

        # Non-streaming: delegate to the same router used by chat/completions.
        try:
            resp = ctx.router.handle(chat_body)
        except Exception as exc:  # noqa: BLE001
            return openai_error_response(
                f"内部错误: {type(exc).__name__}",
                err_type="api_error", status=500,
            )

        if resp.error:
            status = 502 if resp.error_kind in ("provider_error", "non_visual_output") else 500
            kind_map = {
                "auth_error": "invalid_request_error",
                "insufficient_quota": "insufficient_quota",
                "rate_limited": "rate_limit_exceeded",
            }
            return openai_error_response(
                resp.error,
                err_type=kind_map.get(resp.error_kind, "api_error"),
                code=resp.error_kind,
                status=status,
            )

        return JSONResponse(shape_responses_non_stream(resp, model_name))

    # Friendly root.
    @app.get("/")
    async def root():
        return {
            "service": "Agent Eyes",
            "version": "1.1.0",
            "models_endpoint": "/v1/models",
            "chat_endpoint": "/v1/chat/completions",
            "responses_endpoint": "/v1/responses",
            "health": "/v1/health",
        }

    return app


app = create_app()


def frozen_safe_log_config() -> dict:
    """A uvicorn log_config that works inside a PyInstaller-frozen exe.

    uvicorn's default LOGGING_CONFIG declares its formatters with the dictConfig
    ``()`` callable form (e.g. ``uvicorn.logging.DefaultFormatter``). Under
    PyInstaller, ``logging.config.dictConfig`` can fail to instantiate those
    callables and raise ``ValueError: Unable to configure formatter 'default'``,
    which prevents the gateway from starting.

    We rebuild the config using the standard ``class`` form + a plain
    ``logging.Formatter``. CRITICALLY, we do NOT register a ``uvicorn.access``
    logger with a custom formatter — uvicorn's access log uses
    ``%(client_addr)s`` / ``%(request_line)s`` / ``%(status_code)s`` which only
    ``uvicorn.logging.AccessFormatter`` injects. A plain ``logging.Formatter``
    lacks those fields → ``KeyError: 'client_addr'`` → the exception propagates
    into the HTTP send path and can abort an in-flight SSE stream (the Codex
    "stream closed before response.completed" bug). Instead, access logging is
    disabled entirely via ``access_log=False`` on the uvicorn Config/run call.
    """
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "default": {"class": "logging.Formatter", "format": "%(levelname)s: %(message)s"},
        },
        "handlers": {
            "default": {"class": "logging.StreamHandler", "formatter": "default", "stream": "ext://sys.stderr"},
        },
        "loggers": {
            "uvicorn": {"handlers": ["default"], "level": "WARNING", "propagate": False},
            "uvicorn.error": {"handlers": ["default"], "level": "WARNING", "propagate": False},
            # No uvicorn.access logger — access_log=False disables it entirely.
        },
    }


def run(host: str = "127.0.0.1", port: int = 8866) -> None:
    """Run the gateway with uvicorn (used by CLI `serve` and GUI start)."""
    import uvicorn

    # access_log=False: prevents KeyError 'client_addr' from uvicorn's access
    # formatter (which needs AccessFormatter, not our plain logging.Formatter).
    uvicorn.run(
        app, host=host, port=port, log_level="warning",
        log_config=frozen_safe_log_config(), access_log=False,
    )
