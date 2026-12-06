"""Short-lived in-memory store of analysis results that have not been saved yet.

An engineer decides explicitly whether to save an inspection to history, so a fresh
analysis (result + images) waits here. Nothing is written to disk until it is saved.
The cache is bounded and is cleared when the backend restarts.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


@dataclass
class CachedAnalysis:
    result: dict[str, Any]
    original_bytes: bytes
    original_ext: str
    display_png: bytes
    heatmap_png: bytes | None
    overlay_png: bytes | None


class AnalysisCache:
    def __init__(self, max_items: int):
        self.max_items = max(1, max_items)
        self._items: "OrderedDict[str, CachedAnalysis]" = OrderedDict()
        self._lock = threading.Lock()

    def put(self, key: str, item: CachedAnalysis) -> None:
        with self._lock:
            self._items[key] = item
            self._items.move_to_end(key)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)

    def get(self, key: str) -> CachedAnalysis | None:
        with self._lock:
            return self._items.get(key)

    def discard(self, key: str) -> None:
        with self._lock:
            self._items.pop(key, None)
