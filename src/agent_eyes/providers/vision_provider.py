"""Vision providers (spec section 20).

A vision provider's job is narrow: given images + a fixed prompt + a resolved
detail level, call the OpenAI-compatible vision chat endpoint and return the
raw text the model produced (which should be a JSON Visual Context Packet).

It MUST NOT invent its own detail or prompt — those come from
VisionLevelBinding. It MUST NOT answer the user's question.
"""

from __future__ import annotations

from typing import Any

from ..core.vision_levels import VisionLevelBinding
from ..utils.image import ImageRef
from .base import BaseProvider, ProviderCallResult, ProviderError


def _image_block(ref: ImageRef, detail: str) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {"url": ref.data_url, "detail": detail},
    }


class VisionProvider(BaseProvider):
    """Base for vision providers; adds detail-aware message construction."""

    def build_vision_messages(
        self,
        system_prompt: str,
        user_text: str,
        images: list[ImageRef],
        binding: VisionLevelBinding,
    ) -> list[dict[str, Any]]:
        """Build the message list sent to the vision model.

        The system prompt is the fixed preset. The user message restates the
        user's original text ONLY as a focus hint, plus the images. We never
        ask the vision model to answer the question.
        """
        content: list[dict[str, Any]] = []
        focus = user_text.strip()
        if focus:
            content.append(
                {
                    "type": "text",
                    "text": (
                        "用户原始文字（仅作为关注方向，不要直接回答该问题）：\n"
                        f"{focus}"
                    ),
                }
            )
        else:
            content.append(
                {
                    "type": "text",
                    "text": "用户未提供文字关注方向，请基于图片整体生成视觉上下文。",
                }
            )
        for ref in images:
            content.append(_image_block(ref, binding.provider_detail))
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]

    def generate_context(
        self,
        system_prompt: str,
        user_text: str,
        images: list[ImageRef],
        binding: VisionLevelBinding,
    ) -> ProviderCallResult:
        messages = self.build_vision_messages(
            system_prompt, user_text, images, binding
        )
        # max_tokens + temperature are bound to the level; vision thinking disabled.
        return self.complete(
            messages,
            max_tokens=binding.max_vision_output,
            temperature=getattr(binding, "temperature", 0.0),
        )


class MiniMaxVisionProvider(VisionProvider):
    """MiniMax-M3 vision provider.

    MiniMax speaks the OpenAI-compatible vision chat format and honors the
    `detail` field on image_url. Default base/model come from settings defaults.
    """

    path = "/chat/completions"


class CustomVisionProvider(VisionProvider):
    """Any other OpenAI-compatible vision endpoint the user configures."""

    path = "/chat/completions"


def make_vision_provider(prov) -> VisionProvider:
    """Factory keyed on provider name. Unknown -> Custom."""
    name = (prov.provider or "custom").lower()
    if name == "minimax":
        return MiniMaxVisionProvider(prov)
    return CustomVisionProvider(prov)
