"""Keep a conversation on the model it started on, so multi-turn clients don't cause swaps."""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass

from .features import Features


@dataclass
class SessionEntry:
    model_id: str
    capability: str
    last_seen: float


class SessionStore:
    def __init__(self, ttl_s: float, max_entries: int = 2000):
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._entries: OrderedDict[str, SessionEntry] = OrderedDict()

    @staticmethod
    def key(f: Features) -> str | None:
        if not f.first_user_text:
            return None
        h = hashlib.sha256()
        h.update(f.system_text[:8000].encode("utf-8", "replace"))
        h.update(b"\0")
        h.update(f.first_user_text[:8000].encode("utf-8", "replace"))
        return h.hexdigest()

    def get(self, key: str) -> SessionEntry | None:
        e = self._entries.get(key)
        if e is None:
            return None
        if time.monotonic() - e.last_seen > self.ttl_s:
            del self._entries[key]
            return None
        e.last_seen = time.monotonic()
        self._entries.move_to_end(key)
        return e

    def put(self, key: str, model_id: str, capability: str) -> None:
        self._entries[key] = SessionEntry(model_id, capability, time.monotonic())
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)
