"""Request-local routing and stream lifecycle state.

Instances are created per router invocation and must never be stored on a
process-wide object. Cross-turn visual caches live elsewhere and are accessed
only after the current request has made an explicit routing decision.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RequestState:
    """Mutable state owned by exactly one request."""

    request_id: str
    route: str
    current_turn_has_image: bool = False
    current_turn_images_count: int = 0
    current_turn_image_hashes: list[str] = field(default_factory=list)
    current_turn_visual_evidence: str | None = None
    vision_receipts: list[dict[str, Any]] = field(default_factory=list)
    evidence_hashes: list[str] = field(default_factory=list)
    main_payload_evidence_hashes: list[str] = field(default_factory=list)
    explicit_reference_previous_image: bool = False
    should_reuse_last_visual_context: bool = False
    should_use_pure_text: bool = False
    should_call_vision: bool = False
    should_call_main: bool = False
    visual_evidence_injected: bool = False
    main_payload_has_visual_evidence: bool = False
    stream_started: bool = False
    first_token_received: bool = False
    stream_completed: bool = False
    stream_error: str = ""
    progress_emitted: bool = False
    fallback_attempted: bool = False
    fallback_success: bool = False
    fallback_payload_has_visual_evidence: bool = False
    fail_closed_triggered: bool = False
    fail_closed_reason: str = ""
    stream_closed: bool = False
    cleanup_done: bool = False
    stream_buffer: list[str] = field(default_factory=list, repr=False)
    pending_delta: dict[str, Any] | None = field(default=None, repr=False)

    @classmethod
    def create(cls, route: str) -> "RequestState":
        return cls(request_id=uuid.uuid4().hex, route=route)

    def cleanup(self) -> None:
        self.stream_buffer.clear()
        self.pending_delta = None
        self.current_turn_visual_evidence = None
        self.stream_closed = True
        self.cleanup_done = True
