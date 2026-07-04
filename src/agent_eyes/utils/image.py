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
import mimetypes
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import httpx

# Max bytes we will fetch for a remote image URL (anti-DoS).
MAX_REMOTE_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_LOCAL_IMAGE_BYTES = MAX_REMOTE_IMAGE_BYTES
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


@dataclass
class ImageAttachmentScan:
    """Normalized image sources and metadata from the current user turn."""

    blocks: list[dict] = field(default_factory=list)
    reference_hashes: list[str] = field(default_factory=list)
    source_types: list[str] = field(default_factory=list)
    unsupported_types: list[str] = field(default_factory=list)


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


def _source_value(block: dict) -> str | None:
    """Return an explicit URL/data/local-path value from an image structure."""
    image_url = block.get("image_url")
    if isinstance(image_url, dict):
        value = image_url.get("url")
        if isinstance(value, str) and value:
            return value
    elif isinstance(image_url, str) and image_url:
        return image_url

    for key in ("url", "file_path", "path"):
        value = block.get(key)
        if isinstance(value, str) and value:
            return value

    source = block.get("source")
    if isinstance(source, dict):
        source_type = str(source.get("type") or "")
        if source_type == "base64":
            data = source.get("data")
            if isinstance(data, str) and data:
                mime = str(source.get("media_type") or source.get("mime_type") or "image/png")
                if mime.startswith("image/"):
                    return f"data:{mime};base64,{data}"
        for key in ("url", "file_path", "path"):
            value = source.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def _source_hash(block: dict) -> str | None:
    """Return a validated SHA-256 image reference from a structured block."""
    candidates = [block.get("image_hash"), block.get("sha256")]
    source = block.get("source")
    if isinstance(source, dict):
        candidates.extend((source.get("image_hash"), source.get("sha256")))
    for candidate in candidates:
        if isinstance(candidate, str) and re.fullmatch(r"[0-9a-fA-F]{64}", candidate):
            return candidate.lower()
    return None


def _looks_image_like(block: dict) -> bool:
    btype = str(block.get("type") or "").lower()
    mime = str(block.get("content_type") or block.get("mime_type") or "").lower()
    name = str(block.get("name") or block.get("filename") or "").lower()
    return (
        btype in ("image_url", "image", "input_image")
        or mime.startswith("image/")
        or name.endswith((".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff"))
    )


def is_image_attachment_block(value: Any) -> bool:
    """Return whether a structured content/attachment object represents an image."""
    return isinstance(value, dict) and _looks_image_like(value)


def _append_image_candidate(
    scan: ImageAttachmentScan, block: dict, source_type: str
) -> None:
    if not _looks_image_like(block):
        return
    value = _source_value(block)
    if not value:
        reference_hash = _source_hash(block)
        if reference_hash:
            if reference_hash not in scan.reference_hashes:
                scan.reference_hashes.append(reference_hash)
                scan.source_types.append(f"{source_type}_hash")
            return
        scan.unsupported_types.append(source_type)
        return
    canonical = {"type": "image_url", "image_url": {"url": value}}
    if canonical not in scan.blocks:
        scan.blocks.append(canonical)
        scan.source_types.append(source_type)


def _scan_image_content(content: Any, scan: ImageAttachmentScan) -> None:
    if not isinstance(content, list):
        return
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = str(block.get("type") or "")
        source_type = (
            block_type
            if block_type in ("image_url", "image", "input_image")
            else "content_image"
        )
        _append_image_candidate(scan, block, source_type)


def _image_blocks_in_content(content: Any) -> list[dict]:
    """Return normalized image blocks inside a single message content."""
    scan = ImageAttachmentScan()
    _scan_image_content(content, scan)
    return scan.blocks


def scan_last_user_image_attachments(messages: list[dict]) -> ImageAttachmentScan:
    """Inspect images only when the request's newest message is a user turn."""
    if not messages or not isinstance(messages[-1], dict):
        return ImageAttachmentScan()
    msg = messages[-1]
    if msg.get("role") != "user":
        return ImageAttachmentScan()
    scan = ImageAttachmentScan()
    _scan_image_content(msg.get("content"), scan)
    attachments = msg.get("attachments")
    if isinstance(attachments, list):
        for item in attachments:
            if isinstance(item, dict):
                _append_image_candidate(scan, item, "attachment")
    elif isinstance(attachments, dict):
        _append_image_candidate(scan, attachments, "attachment")
    return scan


def find_image_blocks(messages: list[dict]) -> list[dict]:
    """Return every image_url block found anywhere in messages.

    Handles the common OpenAI-compatible shapes:
      - {"type": "image_url", "image_url": {"url": "..."}}
      - {"type": "image", "image_url": {"url": "..."}}
      - {"type": "image_url", "image_url": "..."}  (some clients)

    Note: this scans the WHOLE history. For multi-turn routing you almost
    always want :func:`find_image_blocks_in_last_user_message` instead, so
    that images sent in earlier turns do not re-trigger the vision model.
    """
    found: list[dict] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        found.extend(_image_blocks_in_content(msg.get("content")))
    return found


def find_image_blocks_in_last_user_message(messages: list[dict]) -> list[dict]:
    """Return image blocks only when the newest message is a user message.

    This is the multi-turn-correct detector: a vision call should happen only
    when the *current* request ends with a user image, not because an earlier
    user turn did. Tool/function results commonly end the request during agent
    loops and must not revive an image from history.
    """
    return scan_last_user_image_attachments(messages).blocks


def count_history_images(messages: list[dict]) -> int:
    """Count image_url blocks in history, EXCLUDING the last user message.

    Used together with :func:`find_image_blocks_in_last_user_message` to tell
    the three routing states apart:
      - new_images   = len(find_image_blocks_in_last_user_message(messages))
      - history_images = count_history_images(messages)
    """
    # Find the index of the last user message; everything before it is history.
    last_user_idx = -1
    for i in range(len(messages or []) - 1, -1, -1):
        msg = messages[i]
        if isinstance(msg, dict) and msg.get("role") == "user":
            last_user_idx = i
            break
    count = 0
    for i, msg in enumerate(messages or []):
        if i == last_user_idx:
            continue
        if isinstance(msg, dict):
            count += len(_image_blocks_in_content(msg.get("content")))
    return count


def messages_have_images(messages: list[dict]) -> bool:
    return bool(find_image_blocks(messages))


def last_user_message_has_new_images(messages: list[dict]) -> bool:
    """True iff the current turn's last user message uploads a new image."""
    return bool(find_image_blocks_in_last_user_message(messages))


def _resolve_data_url(url: str) -> ImageRef | None:
    m = _DATA_URL_RE.match(url)
    if not m:
        return None
    ext = m.group("ext").lower()
    mime = f"image/{'jpeg' if ext == 'jpg' else ext}"
    try:
        raw = base64.b64decode(m.group("data"), validate=True)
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
    except Exception as exc:
        raise ImageFetchError("图片内容无法解码或格式不受支持") from exc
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


def _resolve_local_path(value: str) -> ImageRef:
    """Read an explicit structured local image path with bounded exposure."""
    raw_value = value
    if value.startswith("file://"):
        parsed = urlparse(value)
        if parsed.netloc not in ("", "localhost"):
            raise ImageFetchError("不支持远程 file URL")
        raw_value = unquote(parsed.path)
        if re.match(r"^/[a-zA-Z]:/", raw_value):
            raw_value = raw_value[1:]
    path = Path(raw_value).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ImageFetchError("本地图片路径无效或文件不存在")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ImageFetchError("无法读取本地图片元数据") from exc
    if size > MAX_LOCAL_IMAGE_BYTES:
        raise ImageFetchError(
            f"本地图片过大 ({size} bytes)，超过 {MAX_LOCAL_IMAGE_BYTES} bytes 上限。"
        )
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ImageFetchError("无法读取本地图片") from exc
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if not mime.startswith("image/"):
        raise ImageFetchError("本地附件不是受支持的图片类型")
    return ImageRef(source_repr=f"local:{path.name}", mime=mime, data=raw)


def resolve_image_block(block: dict) -> ImageRef:
    """Resolve a single image_url block to normalized ImageRef."""
    url = block["image_url"]["url"]
    ref = _resolve_data_url(url)
    if ref is None:
        if _looks_like_image_url(url):
            ref = _resolve_remote_url(url)
        elif url.startswith("file://") or Path(url).is_absolute():
            ref = _resolve_local_path(url)
        else:
            raise ImageFetchError("无法识别的图片来源")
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
