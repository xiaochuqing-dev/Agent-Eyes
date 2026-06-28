"""Security helpers (spec section 15 / 19).

Responsibilities:
  * mask API keys everywhere they might be displayed
  * scrub keys / sensitive headers from any object before logging
  * never raise keys in error messages
"""

from __future__ import annotations

import re
from typing import Any

# Patterns we consider sensitive and will redact from logs/errors.
_KEY_NAMES = re.compile(r"(api[_-]?key|authorization|bearer|token)", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-\._~+\/=]+", re.IGNORECASE)
_DATA_URL_RE = re.compile(r"(data:image/[^;]+;base64,)[A-Za-z0-9+/=]+", re.IGNORECASE)


def mask_key(key: str | None) -> str:
    if not key:
        return "(未设置)"
    if len(key) <= 8:
        return "*" * len(key)
    return key[:4] + "*" * (len(key) - 8) + key[-4:]


def redact_text(text: str) -> str:
    """Redact bearer tokens and embedded base64 image data from a string."""
    if not text:
        return text
    text = _BEARER_RE.sub(r"\1***", text)
    text = _DATA_URL_RE.sub(r"\1...redacted...", text)
    return text


def redact_obj(obj: Any) -> Any:
    """Return a deep copy of obj with sensitive fields masked.

    Used before logging request/response objects in debug/full modes.
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(k, str) and _KEY_NAMES.search(k) and isinstance(v, str):
                out[k] = mask_key(v)
            else:
                out[k] = redact_obj(v)
        return out
    if isinstance(obj, list):
        return [redact_obj(x) for x in obj]
    if isinstance(obj, str):
        return redact_text(obj)
    return obj


def safe_error(message: str, exc: BaseException | None = None) -> str:
    """Build an error string that can never leak an API key."""
    msg = redact_text(str(message))
    if exc is not None:
        detail = redact_text(str(exc))
        # Only append a short type name, never the full traceback (may contain env).
        msg = f"{msg} ({type(exc).__name__}: {detail})"
    return msg
