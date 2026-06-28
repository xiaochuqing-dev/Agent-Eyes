"""Cost accounting (spec section 14).

Estimates per-call and cumulative cost from token usage + user-configurable
pricing constants (kept in Settings, not hardcoded in logic). Enforces soft
and hard budgets: hard budget blocks HIGH vision-level calls until lifted.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime

from ..config.settings import Settings
from ..core.vision_levels import LEVEL_HIGH


@dataclass
class CallCost:
    """One billed call (vision or main)."""

    role: str  # "vision" | "main"
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_cny: float
    had_image: bool
    vision_level: str
    success: bool
    error_kind: str = ""  # stable English enum (spec fix 7.6)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    # Spec fix section 7: non-fatal warnings + Chinese message + partial flag.
    warning_kind: str = "none"
    message: str = ""
    partial: bool = False


class CostTracker:
    """Thread-safe in-process cost ledger.

    V1.0 keeps the ledger in memory + a JSONL log file (via UsageLogger). A
    real DB is explicitly out of scope (spec "暂时不要做" list).
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self.calls: list[CallCost] = []
        self.total_cost_cny: float = 0.0

    # ------------------------------------------------------------------
    def estimate(
        self,
        role: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        s = self.settings
        if role == "vision":
            return (
                prompt_tokens / 1_000_000 * s.price_vision_input
                + completion_tokens / 1_000_000 * s.price_vision_output
            )
        return (
            prompt_tokens / 1_000_000 * s.price_main_input
            + completion_tokens / 1_000_000 * s.price_main_output
        )

    def record(self, call: CallCost) -> None:
        with self._lock:
            self.calls.append(call)
            if len(self.calls) > 2000:
                # Bound memory; older detail is in the JSONL log.
                self.calls = self.calls[-2000:]
            self.total_cost_cny += call.cost_cny

    # ------------------------------------------------------------------
    # Budget enforcement
    # ------------------------------------------------------------------
    def hard_budget_exceeded(self) -> bool:
        hard = self.settings.budget.hard_budget
        if hard <= 0:
            return False
        return self.total_cost_cny >= hard

    def can_run_vision_level(self, level: str) -> tuple[bool, str]:
        """Return (allowed, reason). High level is blocked past hard budget."""
        if level != LEVEL_HIGH:
            return True, ""
        if self.hard_budget_exceeded():
            return False, (
                f"已达硬预算上限 ({self.settings.budget.hard_budget} CNY，"
                f"当前累计 {self.total_cost_cny:.4f} CNY)。"
                "高精度视觉调用已被阻止。请在 GUI 中调高硬预算或改用低成本/标准模式。"
            )
        return True, ""

    def near_soft_budget(self) -> bool:
        soft = self.settings.budget.soft_budget
        if soft <= 0:
            return False
        return self.total_cost_cny >= soft * 0.8

    # ------------------------------------------------------------------
    def today_cost(self) -> float:
        today = datetime.now().date().isoformat()
        with self._lock:
            return sum(c.cost_cny for c in self.calls if c.timestamp.startswith(today))

    def cumulative_cost(self) -> float:
        with self._lock:
            return self.total_cost_cny

    def reset(self) -> None:
        with self._lock:
            self.calls.clear()
            self.total_cost_cny = 0.0
