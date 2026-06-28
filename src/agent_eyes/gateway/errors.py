"""OpenAI-compatible error responses (spec section 22)."""

from __future__ import annotations

from fastapi import HTTPException
from fastapi.responses import JSONResponse


def openai_error_response(
    message: str,
    err_type: str = "api_error",
    code: str | None = None,
    status: int = 500,
) -> JSONResponse:
    """Return an error shaped like OpenAI's error object."""
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "code": code,
                "param": None,
            }
        },
    )


class GatewayError(HTTPException):
    def __init__(self, message: str, status: int = 500, kind: str = "api_error", code: str | None = None):
        super().__init__(status_code=status, detail=message)
        self.message = message
        self.kind = kind
        self.code = code
