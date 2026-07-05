"""Typed Agent Eyes configuration (spec section 19).

A single :class:`Settings` object is the source of truth for the whole app.
It is built from defaults, then overlaid with whatever exists in the TOML file.
GUI / CLI mutate it through :meth:`Settings.apply_update` and then persist.

Privacy: API keys are stored only locally in config.toml. They are never logged,
never included in error messages, and masked in every summary view.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Any

from .. import (
    LOCAL_BASE_HOST,
    LOCAL_BASE_PORT,
    LOCAL_DEFAULT_API_KEY,
    LOCAL_DEFAULT_MODEL,
)
from ..core.vision_levels import LEVEL_STANDARD, normalize_level
from . import storage

# ---------------------------------------------------------------------------
# Provider defaults (spec section 20)
# ---------------------------------------------------------------------------
MINIMAX_DEFAULT_BASE_URL = "https://api.minimaxi.com/v1"
MINIMAX_DEFAULT_MODEL = "MiniMax-M3"
DEEPSEEK_DEFAULT_BASE_URL = "https://api.deepseek.com"
GLM_DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"

# Network modes for the second link (Agent Eyes -> provider).
NET_DIRECT = "direct"  # no proxy
NET_SYSTEM = "system"  # follow system proxy
NET_MANUAL = "manual"  # user-supplied proxy URL
NET_NONE = "none"  # explicitly disable proxy
ALL_NET_MODES = (NET_DIRECT, NET_SYSTEM, NET_MANUAL, NET_NONE)

# Privacy / log modes (spec section 14).
LOG_SAFE = "safe"
LOG_DEBUG = "debug"
LOG_FULL = "full"
ALL_LOG_MODES = (LOG_SAFE, LOG_DEBUG, LOG_FULL)

# Progress hint modes (spec section 12).
PROGRESS_SILENT = "silent"
PROGRESS_COMPACT = "compact"
PROGRESS_VERBOSE = "verbose"
PROGRESS_OFF = "off"
ALL_PROGRESS_MODES = (PROGRESS_SILENT, PROGRESS_COMPACT, PROGRESS_VERBOSE)

VISION_FAILURE_STRICT = "strict"
VISION_FAILURE_PARTIAL = "partial"
ALL_VISION_FAILURE_POLICIES = (VISION_FAILURE_STRICT, VISION_FAILURE_PARTIAL)


def normalize_vision_failure_policy(value: object) -> str:
    policy = str(value or VISION_FAILURE_STRICT).strip().lower()
    return policy if policy in ALL_VISION_FAILURE_POLICIES else VISION_FAILURE_STRICT


def normalize_progress_mode(value: object) -> str:
    """Normalize progress configuration while preserving the legacy off alias."""
    mode = str(value or PROGRESS_COMPACT).strip().lower()
    if mode == PROGRESS_OFF:
        return PROGRESS_SILENT
    if mode in ALL_PROGRESS_MODES:
        return mode
    return PROGRESS_COMPACT


def _mask(key: str | None) -> str:
    """Return a non-reversible mask for display. Never logs the real key."""
    if not key:
        return "(未设置)"
    if len(key) <= 8:
        return "*" * len(key)
    return key[:4] + "*" * (len(key) - 8) + key[-4:]


@dataclass
class ProviderConfig:
    """One model provider (vision or main)."""

    provider: str = "custom"  # minimax | custom | deepseek | glm
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    # Whether this main model supports reasoning_content / thinking passthrough.
    enable_reasoning: bool = True
    # Second-link network mode.
    net_mode: str = NET_DIRECT
    manual_proxy: str = ""  # e.g. http://127.0.0.1:7890

    def masked_key(self) -> str:
        return _mask(self.api_key)

    def is_configured(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)


@dataclass
class BudgetConfig:
    """Cost budget (spec section 14)."""

    # Soft budget in CNY; 0 means unlimited. GUI warns when approaching.
    soft_budget: float = 0.0
    # Hard budget in CNY; 0 means unlimited. When exceeded, block HIGH vision
    # level calls until the user explicitly lifts it.
    hard_budget: float = 0.0


@dataclass
class Settings:
    """Full application settings."""

    # --- Local gateway identity (first link) ---
    local_host: str = LOCAL_BASE_HOST
    local_port: int = LOCAL_BASE_PORT
    local_api_key: str = LOCAL_DEFAULT_API_KEY
    local_model: str = LOCAL_DEFAULT_MODEL

    # --- Providers ---
    vision: ProviderConfig = field(
        default_factory=lambda: ProviderConfig(
            provider="minimax",
            base_url=MINIMAX_DEFAULT_BASE_URL,
            model=MINIMAX_DEFAULT_MODEL,
            net_mode=NET_DIRECT,
        )
    )
    main: ProviderConfig = field(
        default_factory=lambda: ProviderConfig(
            provider="deepseek",
            base_url=DEEPSEEK_DEFAULT_BASE_URL,
            model="deepseek-chat",
            net_mode=NET_DIRECT,
        )
    )

    # --- Vision strength (single source; drives detail/preset/max_output) ---
    vision_level: str = LEVEL_STANDARD

    # --- Behavior ---
    progress_mode: str = PROGRESS_COMPACT
    log_mode: str = LOG_SAFE
    vision_failure_policy: str = VISION_FAILURE_STRICT
    # Privacy: never persist full prompts/images/responses by default.
    save_full_prompt: bool = False
    save_images: bool = False
    save_full_response: bool = False

    # --- Cost & stability ---
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    # Pricing constants (spec section 14: keep configurable, not hardcoded
    # in logic). Units: CNY per 1M tokens. Tunable by the user.
    price_vision_input: float = 1.0
    price_vision_output: float = 3.0
    price_main_input: float = 1.0
    price_main_output: float = 8.0

    # --- Timeouts (seconds) ---
    vision_timeout: float = 30.0
    main_timeout: float = 120.0

    # --- Vision result cache (spec section 23: hash -> context, no raw image) ---
    cache_enabled: bool = True
    cache_max_entries: int = 64

    # --- Phase 1 stability: tool-call policy + context safety ---
    # Tool-handling mode (see core.tool_guard.ALL_TOOL_MODES):
    #   * "block_fake_text_only" (DEFAULT) — forward real tool fields AND
    #     structured tool_calls; only intercept fake tool-call *text* in
    #     assistant content. Keeps ZCode / Codex tool capability intact.
    #   * "passthrough" — forward everything, block nothing.
    #   * "disabled" — strip all tool fields + inject the no-tools constraint;
    #     pure chat / vision-Q&A only.
    tool_mode: str = "block_fake_text_only"
    # Legacy bool kept for backwards-compat with old config.toml files. When an
    # old config sets ``tool_guard_constraint = true``, it is mapped to
    # ``tool_mode = disabled`` on load. New configs should set ``tool_mode``.
    tool_guard_constraint: bool = False

    # ------------------------------------------------------------------
    # (De)serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "local": {
                "host": self.local_host,
                "port": self.local_port,
                "api_key": self.local_api_key,
                "model": self.local_model,
            },
            "vision": _provider_to_dict(self.vision),
            "main": _provider_to_dict(self.main),
            "vision_level": self.vision_level,
            "behavior": {
                "progress_mode": self.progress_mode,
                "log_mode": self.log_mode,
                "save_full_prompt": self.save_full_prompt,
                "save_images": self.save_images,
                "save_full_response": self.save_full_response,
                "tool_mode": self.tool_mode,
                "vision_failure_policy": self.vision_failure_policy,
            },
            "budget": {
                "soft_budget": self.budget.soft_budget,
                "hard_budget": self.budget.hard_budget,
            },
            "pricing": {
                "price_vision_input": self.price_vision_input,
                "price_vision_output": self.price_vision_output,
                "price_main_input": self.price_main_input,
                "price_main_output": self.price_main_output,
            },
            "timeouts": {
                "vision_timeout": self.vision_timeout,
                "main_timeout": self.main_timeout,
            },
            "cache": {
                "enabled": self.cache_enabled,
                "max_entries": self.cache_max_entries,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Settings":
        s = cls()
        local = data.get("local", {}) or {}
        s.local_host = str(local.get("host", s.local_host))
        s.local_port = int(local.get("port", s.local_port))
        s.local_api_key = str(local.get("api_key", s.local_api_key))
        s.local_model = str(local.get("model", s.local_model))

        s.vision = _provider_from_dict(data.get("vision", {}), s.vision)
        s.main = _provider_from_dict(data.get("main", {}), s.main)

        try:
            s.vision_level = normalize_level(
                str(data.get("vision_level", s.vision_level))
            )
        except ValueError:
            s.vision_level = LEVEL_STANDARD

        beh = data.get("behavior", {}) or {}
        s.progress_mode = normalize_progress_mode(
            beh.get("progress_mode", s.progress_mode)
        )
        s.log_mode = beh.get("log_mode", s.log_mode)
        s.save_full_prompt = bool(beh.get("save_full_prompt", s.save_full_prompt))
        s.save_images = bool(beh.get("save_images", s.save_images))
        s.save_full_response = bool(
            beh.get("save_full_response", s.save_full_response)
        )
        s.vision_failure_policy = normalize_vision_failure_policy(
            beh.get("vision_failure_policy", s.vision_failure_policy)
        )
        # tool_mode (new) with backwards-compat for the legacy
        # tool_guard_constraint bool: an old config that set
        # tool_guard_constraint=true (under behavior) is mapped to disabled.
        from ..core.tool_guard import (
            DEFAULT_TOOL_MODE,
            TOOL_MODE_DISABLED,
            normalize_tool_mode,
        )
        if "tool_mode" in beh and beh["tool_mode"] is not None:
            s.tool_mode = normalize_tool_mode(beh["tool_mode"])
        elif bool(beh.get("tool_guard_constraint", False)):
            s.tool_mode = TOOL_MODE_DISABLED
        else:
            s.tool_mode = DEFAULT_TOOL_MODE

        bud = data.get("budget", {}) or {}
        s.budget.soft_budget = float(bud.get("soft_budget", 0.0) or 0.0)
        s.budget.hard_budget = float(bud.get("hard_budget", 0.0) or 0.0)

        pr = data.get("pricing", {}) or {}
        s.price_vision_input = float(pr.get("price_vision_input", 1.0))
        s.price_vision_output = float(pr.get("price_vision_output", 3.0))
        s.price_main_input = float(pr.get("price_main_input", 1.0))
        s.price_main_output = float(pr.get("price_main_output", 8.0))

        to = data.get("timeouts", {}) or {}
        s.vision_timeout = float(to.get("vision_timeout", 30.0))
        s.main_timeout = float(to.get("main_timeout", 120.0))

        ca = data.get("cache", {}) or {}
        s.cache_enabled = bool(ca.get("enabled", True))
        s.cache_max_entries = int(ca.get("max_entries", 64))

        return s

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path=None) -> "Settings":
        return cls.from_dict(storage.load_raw(path))

    def save(self, path=None) -> "Path":
        storage.ensure_dirs()
        return storage.save_raw(self.to_dict(), path)

    def clone(self) -> "Settings":
        return copy.deepcopy(self)

    # ------------------------------------------------------------------
    # Mutation helpers used by GUI/CLI
    # ------------------------------------------------------------------
    def set_vision_level(self, level: str) -> None:
        """Set the single vision strength; rejects invalid values."""
        self.vision_level = normalize_level(level)

    def apply_update(self, patch: dict[str, Any]) -> None:
        """Apply a flat-ish patch dict onto settings (used by GUI forms)."""
        if "vision_level" in patch:
            self.set_vision_level(patch["vision_level"])
        if "progress_mode" in patch:
            self.progress_mode = normalize_progress_mode(patch["progress_mode"])
        if "log_mode" in patch:
            self.log_mode = patch["log_mode"]
        if "tool_mode" in patch:
            from ..core.tool_guard import normalize_tool_mode
            self.tool_mode = normalize_tool_mode(patch["tool_mode"])
        if "vision_failure_policy" in patch:
            self.vision_failure_policy = normalize_vision_failure_policy(
                patch["vision_failure_policy"]
            )
        if "local_port" in patch:
            self.local_port = int(patch["local_port"])
        if "local_api_key" in patch:
            self.local_api_key = patch["local_api_key"]
        if "local_model" in patch:
            self.local_model = patch["local_model"]
        for prov_field in ("vision", "main"):
            if prov_field in patch and isinstance(patch[prov_field], dict):
                target = getattr(self, prov_field)
                _apply_provider_patch(target, patch[prov_field])
        if "budget" in patch and isinstance(patch["budget"], dict):
            b = patch["budget"]
            if "soft_budget" in b:
                self.budget.soft_budget = float(b["soft_budget"] or 0.0)
            if "hard_budget" in b:
                self.budget.hard_budget = float(b["hard_budget"] or 0.0)

    # ------------------------------------------------------------------
    # Summary (key-safe) for CLI `config` and GUI display
    # ------------------------------------------------------------------
    def summary(self) -> str:
        from ..core.vision_levels import describe_level, get_binding

        binding = get_binding(self.vision_level)
        lines = [
            "=== Agent Eyes 配置摘要 ===",
            f"本地网关: http://{self.local_host}:{self.local_port}/v1",
            f"本地 API Key: {self.local_api_key}",
            f"本地 Model: {self.local_model}",
            "",
            f"[视觉模型] provider={self.vision.provider}",
            f"  base_url={self.vision.base_url}",
            f"  model={self.vision.model}",
            f"  api_key={self.vision.masked_key()}",
            f"  net_mode={self.vision.net_mode}",
            "",
            f"[主模型] provider={self.main.provider}",
            f"  base_url={self.main.base_url}",
            f"  model={self.main.model}",
            f"  api_key={self.main.masked_key()}",
            f"  enable_reasoning={self.main.enable_reasoning}",
            f"  net_mode={self.main.net_mode}",
            "",
            f"[视觉识别强度] {self.vision_level}",
            f"  {describe_level(self.vision_level)}",
            "",
            f"进度提示: {self.progress_mode} | 日志模式: {self.log_mode}",
            f"工具模式: {self.tool_mode}",
            f"多图失败策略: {self.vision_failure_policy}",
            f"缓存: enabled={self.cache_enabled} (max {self.cache_max_entries})",
            f"超时: vision={self.vision_timeout}s main={self.main_timeout}s",
            f"预算: soft={self.budget.soft_budget} hard={self.budget.hard_budget} CNY",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Provider (de)serialization helpers
# ---------------------------------------------------------------------------
def _provider_to_dict(p: ProviderConfig) -> dict[str, Any]:
    return {
        "provider": p.provider,
        "api_key": p.api_key,
        "base_url": p.base_url,
        "model": p.model,
        "enable_reasoning": p.enable_reasoning,
        "net_mode": p.net_mode,
        "manual_proxy": p.manual_proxy,
    }


def _provider_from_dict(data: dict[str, Any], fallback: ProviderConfig) -> ProviderConfig:
    data = data or {}
    p = ProviderConfig(
        provider=str(data.get("provider", fallback.provider)),
        api_key=str(data.get("api_key", fallback.api_key)),
        base_url=str(data.get("base_url", fallback.base_url)),
        model=str(data.get("model", fallback.model)),
        enable_reasoning=bool(data.get("enable_reasoning", fallback.enable_reasoning)),
        net_mode=str(data.get("net_mode", fallback.net_mode)),
        manual_proxy=str(data.get("manual_proxy", fallback.manual_proxy)),
    )
    if p.net_mode not in ALL_NET_MODES:
        p.net_mode = NET_DIRECT
    return p


def _apply_provider_patch(p: ProviderConfig, patch: dict[str, Any]) -> None:
    for k in (
        "provider",
        "api_key",
        "base_url",
        "model",
        "manual_proxy",
    ):
        if k in patch and patch[k] is not None:
            setattr(p, k, str(patch[k]))
    if "enable_reasoning" in patch:
        p.enable_reasoning = bool(patch["enable_reasoning"])
    if "net_mode" in patch and patch["net_mode"] in ALL_NET_MODES:
        p.net_mode = patch["net_mode"]


# Convenience: a module-level settings cache so GUI/CLI/gateway share one
# instance during a process lifetime. Mutations go through reload()/save().
_cached: Settings | None = None


def get_settings(reload: bool = False) -> Settings:
    global _cached
    if _cached is None or reload:
        _cached = Settings.load()
    return _cached


def commit_settings(settings: Settings) -> Settings:
    """Persist and refresh the process-wide cache."""
    global _cached
    settings.save()
    _cached = settings.clone()
    return _cached
