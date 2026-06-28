"""Main-model providers (spec section 20).

The main model is the final answerer. Agent Eyes forwards the (possibly
vision-injected) messages to it and transparently passes back content +
reasoning. There is no per-provider business logic — DeepSeek, GLM and Custom
all speak OpenAI Chat Completions, so they differ only in defaults.
"""

from __future__ import annotations

from typing import Any, Iterator

from .base import BaseProvider, ProviderCallResult


class MainProvider(BaseProvider):
    """OpenAI-compatible main model. Transparent forward + passthrough."""

    path = "/chat/completions"

    def forward(self, messages: list[dict], **kw) -> ProviderCallResult:
        return self.complete(messages, **kw)

    def forward_stream(self, messages: list[dict], **kw) -> Iterator[dict[str, Any]]:
        yield from self.stream(messages, **kw)


class DeepSeekMainProvider(MainProvider):
    """DeepSeek. Returns reasoning_content in stream/non-stream."""


class GLMMainProvider(MainProvider):
    """GLM (Zhipu). OpenAI-compatible; reasoning passthrough supported."""


class CustomMainProvider(MainProvider):
    """Any OpenAI-compatible main model the user configures."""


def make_main_provider(prov) -> MainProvider:
    name = (prov.provider or "custom").lower()
    if name == "deepseek":
        return DeepSeekMainProvider(prov)
    if name == "glm":
        return GLMMainProvider(prov)
    return CustomMainProvider(prov)
