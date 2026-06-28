"""Vision level binding (spec section 9).

This is a core cost-control mechanism. Normal users only ever choose a single
"vision recognition strength":

    low      -> low cost, fast
    standard -> recommended default
    high     -> high precision, SLOWER and MORE EXPENSIVE, must be explicit

Internally that single choice is *strongly bound* to the underlying parameters
that actually drive cost and quality:

    provider_detail      the detail the vision provider is asked to use
    prompt_preset        which fixed Visual Context Packet prompt is used
    max_vision_output    max output tokens the vision model may emit
    vision_thinking      whether the vision model's own thinking is enabled
    progress_mode        progress hint style emitted to the client

V1.0 deliberately does NOT let the UI expose provider_detail and prompt_preset
as two independent options, so a user can never pick "low detail + rich prompt"
and get an incoherent cost/quality mix. Expert mismatch config is V2.0 only.
"""

from __future__ import annotations

from dataclasses import dataclass

# Canonical level identifiers. These are the only legal values everywhere
# (config file, CLI --vision-level, GUI radio, internal API).
LEVEL_LOW = "low"
LEVEL_STANDARD = "standard"
LEVEL_HIGH = "high"

# Aliases accepted on the CLI (spec section 18: allow both spellings).
LEVEL_ALIASES: dict[str, str] = {
    LEVEL_LOW: LEVEL_LOW,
    "compact": LEVEL_LOW,
    LEVEL_STANDARD: LEVEL_STANDARD,
    "standard": LEVEL_STANDARD,
    LEVEL_HIGH: LEVEL_HIGH,
    "rich": LEVEL_HIGH,
}

ALL_LEVELS = (LEVEL_LOW, LEVEL_STANDARD, LEVEL_HIGH)

# Spec fix section 3: max_vision_output is a range. We pick a concrete value
# per level so the provider has a deterministic number to send. Values raised
# modestly from the original (low 1300->1800, standard 2300->3200) per the fix
# spec, while still bounded — NOT a brute-force blow-up to 5000+/8000+.
MAX_VISION_OUTPUT_BAND: dict[str, tuple[int, int]] = {
    LEVEL_LOW: (1500, 2000),
    LEVEL_STANDARD: (2800, 3500),
    LEVEL_HIGH: (3500, 5000),
}


@dataclass(frozen=True)
class VisionLevelBinding:
    """The fully-resolved, internally-generated parameters for a vision level.

    Upper layers (providers, gateway, GUI) receive this object and never
    assemble these fields themselves.
    """

    level: str
    provider_detail: str  # "low" | "default" | "high"
    prompt_preset: str  # "compact" | "balanced" | "rich"
    max_vision_output: int  # concrete token cap within the band
    vision_thinking: bool  # always False in V1.0 (spec section 9)
    progress_mode: str  # "compact" in V1.0
    temperature: float = 0.0  # spec fix 3: deterministic output, 0 for all levels

    @property
    def output_band(self) -> tuple[int, int]:
        return MAX_VISION_OUTPUT_BAND[self.level]


# Concrete bindings. provider_detail + prompt_preset pairs are intentionally
# the only ones that exist — there is no dataclass instance for a mismatched
# combination, so the type system itself prevents cost/quality misconfiguration.
_BINDINGS: dict[str, VisionLevelBinding] = {
    LEVEL_LOW: VisionLevelBinding(
        level=LEVEL_LOW,
        provider_detail="low",
        prompt_preset="compact",
        max_vision_output=1800,
        vision_thinking=False,
        progress_mode="compact",
        temperature=0.0,
    ),
    LEVEL_STANDARD: VisionLevelBinding(
        level=LEVEL_STANDARD,
        provider_detail="default",
        prompt_preset="balanced",
        max_vision_output=3200,
        vision_thinking=False,
        progress_mode="compact",
        temperature=0.0,
    ),
    LEVEL_HIGH: VisionLevelBinding(
        level=LEVEL_HIGH,
        provider_detail="high",
        prompt_preset="rich",
        max_vision_output=4200,
        vision_thinking=False,
        progress_mode="compact",
        temperature=0.0,
    ),
}


def normalize_level(value: str) -> str:
    """Map any accepted spelling (low/compact/standard/high/rich) to canonical."""
    if value is None:
        raise ValueError("Vision level is required.")
    key = str(value).strip().lower()
    if key not in LEVEL_ALIASES:
        raise ValueError(
            f"Unknown vision level: {value!r}. Expected one of: "
            f"low/compact, standard, high/rich."
        )
    return LEVEL_ALIASES[key]


def get_binding(level: str) -> VisionLevelBinding:
    """Return the immutable binding for a vision level.

    This is the single source of truth: callers must use this instead of
    constructing provider_detail / prompt_preset / max_vision_output by hand.
    """
    canonical = normalize_level(level)
    return _BINDINGS[canonical]


def describe_level(level: str) -> str:
    """Human-readable summary shown in the GUI (read-only detail display)."""
    b = get_binding(level)
    lo, hi = b.output_band
    return (
        f"强度: {b.level} | detail={b.provider_detail} | "
        f"preset={b.prompt_preset} | max_output={b.max_vision_output}"
        f" (band {lo}-{hi}) | thinking={b.vision_thinking}"
    )


def ui_label(level: str) -> str:
    """User-facing one-liner per the spec's recommended GUI copy."""
    canonical = normalize_level(level)
    if canonical == LEVEL_LOW:
        return "低成本：更快、更省，适合普通图片理解。"
    if canonical == LEVEL_STANDARD:
        return "标准：推荐，兼顾质量和成本。"
    return "高精度：更慢、更贵，适合复杂或密集内容，需要用户显式选择。"
