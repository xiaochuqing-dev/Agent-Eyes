"""Privacy-aware JSONL usage logging.

The logger persists cost metadata under the user's Agent Eyes data directory.
Optional visual/debug details are stored only when the configured log mode
allows them, and every value passes through the shared redaction helper.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import storage
from ..config.settings import LOG_DEBUG, LOG_FULL, Settings
from ..core.cost import CallCost
from ..utils.security import redact_obj, redact_text


class UsageLogger:
    """Append and read redacted usage entries from a local JSONL file."""

    def __init__(self, settings: Settings, path: Path | None = None):
        self.settings = settings
        self.path = Path(path) if path is not None else storage.default_data_dir() / "usage.jsonl"
        self._lock = threading.RLock()
        self._known_secrets = tuple(
            value
            for value in (
                settings.local_api_key,
                settings.vision.api_key,
                settings.main.api_key,
            )
            if value
        )

    def log_call(
        self,
        call: CallCost,
        *,
        visual_context: Any | None = None,
        debug_detail: Any | None = None,
    ) -> None:
        """Persist one call without allowing logging failures to break requests."""
        entry: dict[str, Any] = asdict(call)
        if visual_context is not None and self.settings.log_mode in (LOG_DEBUG, LOG_FULL):
            entry["visual_context"] = visual_context
        if debug_detail is not None and self.settings.log_mode in (LOG_DEBUG, LOG_FULL):
            entry["debug_detail"] = debug_detail
        self._append(entry)

    def debug(self, message: str) -> None:
        """Write a diagnostic message only in debug or full log modes."""
        if self.settings.log_mode not in (LOG_DEBUG, LOG_FULL):
            return
        self._append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "role": "debug",
                "success": True,
                "message": redact_text(message),
            }
        )

    def diagnostic(self, event: str, **fields: Any) -> None:
        """Persist privacy-safe structured routing metadata in every log mode."""
        self._append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "role": "diagnostic",
                "event": str(event),
                **fields,
            }
        )

    def read_recent(self, limit: int = 80) -> list[dict[str, Any]]:
        """Return up to ``limit`` valid entries in chronological order."""
        if limit <= 0:
            return []
        try:
            with self._lock:
                lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []

        entries: list[dict[str, Any]] = []
        for line in lines[-limit:]:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(value, dict):
                entries.append(value)
        return entries

    def clear(self) -> None:
        """Remove the local usage log if it exists."""
        try:
            with self._lock:
                self.path.unlink(missing_ok=True)
        except OSError:
            pass

    def _append(self, entry: dict[str, Any]) -> None:
        safe_entry = self._redact_known_secrets(redact_obj(entry))
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(json.dumps(safe_entry, ensure_ascii=False, separators=(",", ":")))
                    handle.write("\n")
        except (OSError, TypeError, ValueError):
            # Logging is best-effort and must never break a gateway request.
            pass

    def _redact_known_secrets(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: self._redact_known_secrets(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._redact_known_secrets(item) for item in value]
        if isinstance(value, str):
            for secret in self._known_secrets:
                value = value.replace(secret, "***")
        return value
