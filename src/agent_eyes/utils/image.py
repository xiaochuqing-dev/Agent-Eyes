"""Image detection, fetching, normalization and hashing (spec section 6 / 23).

This module never persists raw images. It only:
  * detects whether an OpenAI-style messages payload contains images
  * resolves image_url (http/https or data URL) to raw bytes
  * normalizes/optional-compresses oversized images
  * computes a stable hash for caching (hash is over normalized bytes)
"""

from __future__ import annotations

import base64
import hashlib
import io
import re
from dataclasses import dataclass
from typing import Any

import httpx

# Max bytes we will fetch for a remote image URL (anti-DoS).
MAX_REMOTE_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB
# If an image decodes to more than this many pixels, downscale before sending.
MAX_IMAGE_LONG_EDGE = 2048
JPEG_QUALITY = 85

_DATA_URL_RE = re.compile(r"^data:image/(?P<ext>[a-zA-Z0-9+.-]+);base64,(?P<data>.+)$", re.DOTALL)


@dataclass
class ImageRef:
    """A resolved image ready to send to a vision provider."""

    # Original reference as it appeared in the request (URL or truncated data URL).
    source_repr: str
    # MIME type, e.g. "image/png".
    mime: str
    # Normalized bytes (possibly recompressed). Never persisted to disk by us.
    data: bytes

    @property
    def data_url(self) -> str:
        b64 = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.mime};base64,{b64}"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


def _looks_like_image_url(url: str) -> bool:
    return url.startswith("http://") or url.startswith("https://")


def extract_user_text_from_content(content: Any) -> str:
    """Pull the plain-text portions out of a message content (str or list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()
    return ""


def find_image_blocks(messages: list[dict]) -> list[dict]:
    """Return every image_url block found anywhere in messages.

    Handles the common OpenAI-compatible shapes:
      - {"type": "image_url", "image_url": {"url": "..."}}
      - {"type": "image", "image_url": {"url": "..."}}
      - {"type": "image_url", "image_url": "..."}  (some clients)
    """
    found: list[dict] = []
    for msg in messages or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype not in ("image_url", "image"):
                continue
            iu = block.get("image_url")
            url: str | None = None
            if isinstance(iu, dict):
                url = iu.get("url")
            elif isinstance(iu, str):
                url = iu
            if url:
                # Re-normalize to the canonical image_url shape.
                found.append({"type": "image_url", "image_url": {"url": url}})
    return found


def messages_have_images(messages: list[dict]) -> bool:
    return bool(find_image_blocks(messages))


def _resolve_data_url(url: str) -> ImageRef | None:
    m = _DATA_URL_RE.match(url)
    if not m:
        return None
    ext = m.group("ext").lower()
    mime = f"image/{'jpeg' if ext == 'jpg' else ext}"
    try:
        raw = base64.b64decode(m.group("data"))
    except Exception:
        return None
    return ImageRef(source_repr=f"data:{mime};base64,...", mime=mime, data=raw)


def _resolve_remote_url(url: str, timeout: float = 20.0) -> ImageRef:
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout) as client:
            resp = client.get(url)
            resp.raise_for_status()
            raw = resp.content
    except Exception as exc:  # noqa: BLE001 - surface a single error type
        raise ImageFetchError(f"无法获取图片: {exc}") from exc
    if len(raw) > MAX_REMOTE_IMAGE_BYTES:
        raise ImageFetchError(
            f"图片过大 ({len(raw)} bytes)，超过 {MAX_REMOTE_IMAGE_BYTES} bytes 上限。"
        )
    mime = "image/png"
    ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype.startswith("image/"):
        mime = ctype
    return ImageRef(source_repr=url, mime=mime, data=raw)


def _normalize_bytes(img: ImageRef) -> ImageRef:
    """Recompress/resize if the image is huge. Best effort; passthrough on failure."""
    try:
        from PIL import Image  # local import to keep import cost low
    except Exception:
        return img
    try:
        im = Image.open(io.BytesIO(img.data))
        im.load()
    except Exception:
        # Not a recognizable image; return as-is and let the provider reject it.
        return img
    # Downscale if too large.
    w, h = im.size
    long_edge = max(w, h)
    if long_edge > MAX_IMAGE_LONG_EDGE:
        scale = MAX_IMAGE_LONG_EDGE / long_edge
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    # Preserve alpha by keeping PNG when there's transparency, else JPEG.
    out = io.BytesIO()
    if im.mode in ("RGBA", "LA", "P"):
        im.convert("RGBA").save(out, format="PNG")
        mime = "image/png"
    else:
        im.convert("RGB").save(out, format="JPEG", quality=JPEG_QUALITY)
        mime = "image/jpeg"
    return ImageRef(source_repr=img.source_repr, mime=mime, data=out.getvalue())


def resolve_image_block(block: dict) -> ImageRef:
    """Resolve a single image_url block to normalized ImageRef."""
    url = block["image_url"]["url"]
    ref = _resolve_data_url(url)
    if ref is None:
        if _looks_like_image_url(url):
            ref = _resolve_remote_url(url)
        else:
            raise ImageFetchError(f"无法识别的图片来源: {url[:80]}")
    return _normalize_bytes(ref)


def resolve_all_images(blocks: list[dict]) -> list[ImageRef]:
    """Resolve a list of image blocks to normalized ImageRef list."""
    out: list[ImageRef] = []
    for b in blocks:
        out.append(resolve_image_block(b))
    return out


class ImageFetchError(Exception):
    """Raised when an image cannot be fetched, decoded, or is too large."""


# Allowed source MIME-ish extensions for cheap validation without decoding.
SUPPORTED_MIME_PREFIXES = ("image/",)
