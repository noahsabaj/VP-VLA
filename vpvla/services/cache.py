"""Frame digests and the bounded LRU cache shared by the model services."""

from __future__ import annotations

import collections
import hashlib
from collections.abc import Callable, Hashable
from typing import Any

import numpy as np


def image_digest(image: np.ndarray) -> tuple[tuple[int, ...], bytes]:
    """Cache key of a frame: its shape and a hash of its pixels."""
    return (image.shape, hashlib.blake2b(np.ascontiguousarray(image).tobytes(), digest_size=16).digest())


class LruCache:
    """Keep the `max_entries` most recently used results."""

    def __init__(self, max_entries: int) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: collections.OrderedDict[Hashable, Any] = collections.OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def get_or_compute(self, key: Hashable, compute: Callable[[], Any]) -> Any:
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key]
        value = self._entries[key] = compute()
        if len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
        return value
