"""Provider base classes and registry.

All providers speak the OpenAI Chat Completions wire format. Vision providers
add an extra `detail` parameter on the image_url block (the MiniMax-style
`low/default/high`). Main-model providers mostly just forward.

A provider receives the resolved :class:`VisionLevelBinding` (for vision) so it
never invents its own detail/preset/max_tokens.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterator

import httpx

from ..config.settings import ProviderConfig
from ..utils.proxy import build_httpx_kwargs
from ..utils.security import safe_error


@dataclass
class ProviderError(Exception):
    """Provider-level failure with an OpenAI-friendly message."""

    message: str
    status: int = 502
    kind: str = "provider_error"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message


@dataclass
class ProviderCallResult:
    """Non-streaming result from a provider call.

    ``tool_calls`` / ``function_call`` carry a *real* structured tool call the
    main model returned (the agent client's protocol). They are kept separate
    from ``content`` so the gateway can forward them verbatim instead of
    treating them as prose to text-guard.
    """

    content: str
    reasoning: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    # Structured tool-call protocol fields (real tool calls, passthrough).
    tool_calls: Any = None
    function_call: Any = None

    @property
    def prompt_tokens(self) -> int:
        return int(self.usage.get("prompt_tokens", 0))

    @property
    def completion_tokens(self) -> int:
        return int(self.usage.get("completion_tokens", 0))

    @property
    def total_tokens(self) -> int:
        return int(self.usage.get("total_tokens", self.prompt_tokens + self.completion_tokens))


def _auth_headers(prov: ProviderConfig) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {prov.api_key}",
        "Content-Type": "application/json",
    }


def _join_url(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    if path.startswith("http://") or path.startswith("https://"):
        return path
    if not path.startswith("/"):
        path = "/" + path
    # Some base URLs already include /v1; we just append the path.
    return base + path


def _extract_usage(data: dict[str, Any]) -> dict[str, int]:
    u = data.get("usage") or {}
    return {
        "prompt_tokens": int(u.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(u.get("completion_tokens", 0) or 0),
        "total_tokens": int(u.get("total_tokens", 0) or 0),
    }


def _extract_content(data: dict[str, Any]) -> tuple[str, str | None, str | None]:
    """Return (content, reasoning, finish_reason) from a non-stream response."""
    choices = data.get("choices") or []
    if not choices:
        return "", None, None
    choice = choices[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    # Reasoning fields vary by provider: reasoning_content (DeepSeek),
    # thinking (some), reasoning (some).
    reasoning = (
        msg.get("reasoning_content")
        or msg.get("reasoning")
        or _extract_thinking_text(msg.get("thinking"))
    )
    finish = choice.get("finish_reason")
    if isinstance(content, list):
        # Some providers return content as a list of blocks.
        content = "".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in content
        )
    return str(content), (str(reasoning) if reasoning else None), finish


def _extract_tool_fields(data: dict[str, Any]) -> tuple[Any, Any]:
    """Return (tool_calls, function_call) from a non-stream response message.

    These are REAL structured tool calls (the agent client's protocol). Returned
    verbatim so the gateway can forward them. Empty/None when the model did not
    make a tool call.
    """
    choices = data.get("choices") or []
    if not choices:
        return None, None
    msg = (choices[0].get("message") or {})
    tc = msg.get("tool_calls")
    fc = msg.get("function_call")
    return tc if tc else None, fc if fc else None


def _extract_thinking_text(thinking: Any) -> str | None:
    """Some providers return thinking as a list of {type:text,text:...} blocks."""
    if thinking is None:
        return None
    if isinstance(thinking, str):
        return thinking
    if isinstance(thinking, list):
        parts = []
        for b in thinking:
            if isinstance(b, dict) and b.get("type") in ("text", "thinking"):
                parts.append(b.get("text") or b.get("content") or "")
            elif isinstance(b, str):
                parts.append(b)
        return "\n".join(p for p in parts if p) or None
    if isinstance(thinking, dict):
        return thinking.get("text") or thinking.get("content")
    return None


class BaseProvider:
    """Common HTTP plumbing for OpenAI-compatible providers."""

    path = "/chat/completions"

    def __init__(self, prov: ProviderConfig, timeout: float = 120.0):
        self.prov = prov
        self.timeout = timeout

    @property
    def client_kwargs(self) -> dict[str, Any]:
        return build_httpx_kwargs(self.prov, self.timeout)

    @property
    def url(self) -> str:
        return _join_url(self.prov.base_url, self.path)

    def _build_payload(self, messages: list[dict], **kw) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.prov.model, "messages": messages}
        # Forward common OpenAI params when present.
        for k in (
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "stop",
            "stream",
        ):
            if k in kw and kw[k] is not None:
                payload[k] = kw[k]
        # Forward tool / function protocol fields so agent clients (ZCode /
        # Codex) keep their tool-calling capability. The Router already gated
        # these by tool_mode (they are stripped upstream in disabled mode), so
        # anything present here is meant to reach the main model. Without this
        # the provider never sees ``tools`` and can only emit fake tool-call
        # TEXT ("Tool: ls Arguments: ...") instead of structured tool_calls.
        for k in (
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "functions",
            "function_call",
            "web_search_options",
        ):
            if k in kw and kw[k] is not None:
                payload[k] = kw[k]
        return payload

    # ------------------------------------------------------------------
    # Non-streaming call
    # ------------------------------------------------------------------
    def complete(self, messages: list[dict], **kw) -> ProviderCallResult:
        payload = self._build_payload(messages, stream=False, **kw)
        try:
            with httpx.Client(**self.client_kwargs) as client:
                resp = client.post(self.url, headers=_auth_headers(self.prov), json=payload)
        except httpx.HTTPError as exc:
            raise ProviderError(
                safe_error(f"连接 {self.prov.provider} 失败", exc),
                status=502,
                kind="connection_error",
            ) from exc
        self._raise_for_status(resp)
        data = resp.json()
        content, reasoning, finish = _extract_content(data)
        tool_calls, function_call = _extract_tool_fields(data)
        return ProviderCallResult(
            content=content,
            reasoning=reasoning,
            finish_reason=finish,
            usage=_extract_usage(data),
            raw=data,
            tool_calls=tool_calls,
            function_call=function_call,
        )

    # ------------------------------------------------------------------
    # Streaming call: yields normalized delta dicts.
    # Each yielded dict has keys among: content, reasoning, usage, finish_reason.
    # ------------------------------------------------------------------
    def stream(
        self, messages: list[dict], **kw
    ) -> Iterator[dict[str, Any]]:
        payload = self._build_payload(messages, stream=True, **kw)
        try:
            with httpx.Client(**self.client_kwargs) as client:
                with client.stream(
                    "POST", self.url, headers=_auth_headers(self.prov), json=payload
                ) as resp:
                    self._raise_for_status(resp)
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        if line.startswith("data: "):
                            line = line[len("data: "):]
                        elif line.startswith("data:"):
                            line = line[len("data:"):]
                        line = line.strip()
                        if not line or line == "[DONE]":
                            if line == "[DONE]":
                                return
                            continue
                        try:
                            evt = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        delta = _extract_delta(evt)
                        if delta is not None:
                            yield delta
        except httpx.HTTPError as exc:
            raise ProviderError(
                "上游模型流式输出中断，请重试。",
                status=502,
                kind="provider_stream_error",
            ) from exc

    # ------------------------------------------------------------------
    def _raise_for_status(self, resp: httpx.Response) -> None:
        if resp.status_code < 400:
            return
        # ``client.stream()`` returns an unread response. Accessing ``json()``,
        # ``text`` or ``content`` before consuming it raises ResponseNotRead and
        # masks the actual upstream HTTP error. Consume error bodies while the
        # response context is still open; successful streams remain incremental.
        if not resp.is_stream_consumed:
            resp.read()
        # Try to read a structured OpenAI-style error body. Many providers
        # return JSON; some return HTML (e.g. a 404 page) which we must NOT
        # surface verbatim into the user's error message.
        msg: str
        kind = "provider_error"
        try:
            body = resp.json()
            err = body.get("error") or {}
            msg = err.get("message") or "provider error"
            kind = err.get("type") or err.get("code") or "provider_error"
        except (ValueError, json.JSONDecodeError):
            # Non-JSON body: synthesize a clean message without dumping HTML.
            ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
            if "html" in ctype or len(resp.text) > 200:
                msg = f"{self.prov.provider} 返回 HTTP {resp.status_code}（非 JSON 响应）"
            else:
                msg = resp.text.strip()[:200] or f"HTTP {resp.status_code}"
        # Map common upstream statuses to gateway-friendly behavior.
        status = resp.status_code
        if status in (401, 403):
            kind = "auth_error"
            msg = msg or "API Key 无效或无权限，请检查主模型/视觉模型 API Key。"
        elif status == 429:
            kind = "rate_limited"
        elif status in (402,):
            kind = "insufficient_quota"
            msg = msg or "余额或额度不足。"
        elif status == 404:
            kind = "not_found"
            msg = f"接口或模型不存在 (HTTP 404)。请检查 Base URL / Model 配置。"
        raise ProviderError(safe_error(msg), status=status, kind=kind)


def _extract_delta(evt: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a streaming SSE event into a small delta dict.

    Keeps reasoning_content / reasoning / thinking + content + usage + finish.
    Also forwards ``tool_calls`` / ``function_call`` when present — those are
    REAL structured tool calls (the agent client's protocol) and must reach the
    gateway untouched.
    """
    choices = evt.get("choices") or []
    out: dict[str, Any] = {}
    if choices:
        choice = choices[0]
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if content:
            out["content"] = content
        reasoning = (
            delta.get("reasoning_content")
            or delta.get("reasoning")
            or _extract_thinking_text(delta.get("thinking"))
        )
        if reasoning:
            out["reasoning"] = reasoning
        # Structured tool-call protocol fields: pass through verbatim.
        tc = delta.get("tool_calls")
        if tc:
            out["tool_calls"] = tc
        fc = delta.get("function_call")
        if fc:
            out["function_call"] = fc
        fr = choice.get("finish_reason")
        if fr:
            out["finish_reason"] = fr
    usage = evt.get("usage")
    if usage:
        out["usage"] = _extract_usage(usage)
    if not out:
        return None
    return out
