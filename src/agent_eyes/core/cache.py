"""Vision result cache (spec section 23).

Caches the Visual Context Packet keyed by the normalized image bytes' sha256,
so the same image isn't paid for twice within a session. Only the context is
cached — never the raw image. Bounded LRU; can be disabled/cleared in the GUI.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any


class VisionCache:
    def __init__(self, enabled: bool = True, max_entries: int = 64):
        self._lock = threading.Lock()
        self._store: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        self.enabled = enabled
        self.max_entries = max_entries

    def _key(self, hashes: list[str]) -> str:
        return "|".join(hashes)

    def get(self, image_hashes: list[str]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        key = self._key(image_hashes)
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                return self._store[key]
            return None

    def put(self, image_hashes: list[str], packet: dict[str, Any]) -> None:
        if not self.enabled:
            return
        key = self._key(image_hashes)
        with self._lock:
            self._store[key] = packet
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:  # pragma: no cover - trivial
        with self._lock:
            return len(self._store)
