"""进程内 TTL 缓存 + 相同 key 并发单飞。

不依赖 Redis，缓存故障不会影响问答服务（FR-028 / FR-029 / ACC-024）。
Redis 适配器后续作为可选实现接入同一 ``CachePort``。
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any


class InMemoryTTLCache:
    """线程安全的 LRU + TTL 缓存。"""

    def __init__(
        self,
        *,
        ttl_seconds: int = 3600,
        max_entries: int = 512,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries 必须 >= 1")
        self._default_ttl = ttl_seconds
        self._max_entries = max_entries
        self._clock = clock
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._guard = threading.Lock()
        self._key_locks: dict[str, list[Any]] = {}

    # ---------------------------------------------------------------- 基本读写
    def get(self, key: str) -> Any | None:
        now = self._clock()
        with self._guard:
            item = self._data.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at <= now:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        ttl = self._default_ttl if ttl_seconds is None else ttl_seconds
        if ttl <= 0:
            return
        expires_at = self._clock() + ttl
        with self._guard:
            if key in self._data:
                del self._data[key]
            elif len(self._data) >= self._max_entries:
                self._data.popitem(last=False)
            self._data[key] = (expires_at, value)

    def delete(self, key: str) -> None:
        with self._guard:
            self._data.pop(key, None)

    def clear(self) -> None:
        with self._guard:
            self._data.clear()

    def __len__(self) -> int:
        with self._guard:
            return len(self._data)

    # ---------------------------------------------------------------- 单飞
    def get_or_compute(
        self,
        key: str,
        factory: Callable[[], Any],
        ttl_seconds: int | None = None,
    ) -> Any:
        cached = self.get(key)
        if cached is not None:
            return cached

        lock = self._acquire_key_lock(key)
        try:
            with lock:
                # 双重检查：等待锁期间可能已有其他线程写入
                cached = self.get(key)
                if cached is not None:
                    return cached
                value = factory()
                if value is not None:
                    self.set(key, value, ttl_seconds)
                return value
        finally:
            self._release_key_lock(key)

    def _acquire_key_lock(self, key: str) -> Any:
        with self._guard:
            entry = self._key_locks.get(key)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._key_locks[key] = entry
            entry[1] += 1
            return entry[0]

    def _release_key_lock(self, key: str) -> None:
        with self._guard:
            entry = self._key_locks.get(key)
            if entry is None:
                return
            entry[1] -= 1
            if entry[1] <= 0:
                self._key_locks.pop(key, None)
