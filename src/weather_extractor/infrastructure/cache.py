from __future__ import annotations

import threading
import time
from collections.abc import Callable


class InMemoryTTLCache[K, V]:
    """Bounded, thread-safe TTL cache that purges expired keys before FIFO eviction."""

    def __init__(
        self,
        ttl_seconds: int,
        max_size: int = 2048,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_size = max(1, max_size)
        self._clock = clock
        self._store: dict[K, tuple[float, V]] = {}
        self._lock = threading.RLock()

    def get(self, key: K) -> V | None:
        now = self._clock()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            return value

    def set(self, key: K, value: V) -> None:
        if self._ttl_seconds <= 0:
            return
        now = self._clock()
        expires_at = now + self._ttl_seconds
        with self._lock:
            if key not in self._store and len(self._store) >= self._max_size:
                self._evict_for_capacity_locked(now)
            self._store[key] = (expires_at, value)

    def _evict_for_capacity_locked(self, now: float) -> None:
        # Purge expired entries first so stale items never displace active cache entries.
        expired = [k for k, (exp, _) in self._store.items() if now >= exp]
        for k in expired:
            del self._store[k]
        if len(self._store) >= self._max_size:
            del self._store[next(iter(self._store))]
