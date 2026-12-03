import threading
import time

import pytest

from contexts.medical_qa.infrastructure.cache import InMemoryTTLCache


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_set_get_and_ttl_expiry() -> None:
    clock = FakeClock()
    cache = InMemoryTTLCache(ttl_seconds=10, clock=clock)

    cache.set("q", {"answer": "ok"})
    assert cache.get("q") == {"answer": "ok"}

    clock.advance(9.9)
    assert cache.get("q") == {"answer": "ok"}

    clock.advance(0.2)
    assert cache.get("q") is None


def test_ttl_zero_does_not_cache() -> None:
    cache = InMemoryTTLCache(ttl_seconds=0)
    cache.set("q", "v")
    assert cache.get("q") is None


def test_lru_eviction() -> None:
    cache = InMemoryTTLCache(ttl_seconds=100, max_entries=2)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1  # a 变为最近使用

    cache.set("c", 3)
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3


def test_get_or_compute_is_single_flight() -> None:
    cache = InMemoryTTLCache(ttl_seconds=100)
    calls = 0
    calls_lock = threading.Lock()
    barrier = threading.Barrier(8)

    def factory() -> str:
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.1)
        return "answer"

    results: list[str] = []
    results_lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        value = cache.get_or_compute("same-question", factory)
        with results_lock:
            results.append(value)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert results == ["answer"] * 8
    assert calls == 1


def test_get_or_compute_does_not_cache_exceptions() -> None:
    cache = InMemoryTTLCache(ttl_seconds=100)
    calls = 0

    def factory() -> str:
        nonlocal calls
        calls += 1
        raise RuntimeError("boom")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            cache.get_or_compute("q", factory)

    assert calls == 2
    assert cache.get("q") is None


def test_delete_and_clear() -> None:
    cache = InMemoryTTLCache(ttl_seconds=100)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.delete("a")
    assert cache.get("a") is None
    assert cache.get("b") == 2
    cache.clear()
    assert len(cache) == 0
