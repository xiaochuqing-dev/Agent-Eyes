"""Privacy policy gate (spec section 15).

A small object that centralizes the "may we persist X?" decisions, derived from
Settings. Every place that wants to log/save something asks this gate first,
so the default-safe behavior is enforced in one spot rather than scattered.
"""

from __future__ import annotations

from ..config.settings import LOG_DEBUG, LOG_FULL, LOG_SAFE, Settings


class PrivacyGate:
    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def log_mode(self) -> str:
        return self.settings.log_mode

    # --- What the logger may persist ---
    def may_log_metadata(self) -> bool:
        # Metadata is always safe to log.
        return True

    def may_log_visual_context(self) -> bool:
        return self.settings.log_mode in (LOG_DEBUG, LOG_FULL)

    def may_log_full_prompt(self) -> bool:
        return self.settings.log_mode == LOG_FULL and self.settings.save_full_prompt

    def may_log_full_response(self) -> bool:
        return self.settings.log_mode == LOG_FULL and self.settings.save_full_response

    def may_save_image(self) -> bool:
        return self.settings.save_images  # default False

    # --- Single source of truth for the README/GUI copy ---
    @staticmethod
    def default_summary() -> str:
        return (
            "Agent Eyes 默认本地优先：只监听 127.0.0.1，不上传用户数据，不内置作者 API Key，"
            "不收集遥测。默认不保存图片、完整 prompt 或完整模型响应。"
            "API Key 仅保存在本地 config.toml，日志永不打印 Key。"
        )
