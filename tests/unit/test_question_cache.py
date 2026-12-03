import threading
import time

from contexts.medical_qa.application.dto import AnswerResponse
from contexts.medical_qa.application.services.question_cache import (
    CachedQuestionAnswerer,
)


class FakeCache:
    def __init__(self, error: Exception | None = None) -> None:
        self.data: dict[str, tuple[AnswerResponse, int]] = {}
        self.error = error
        self.gets = 0
        self.sets = 0

    def get(self, key):
        self.gets += 1
        if self.error:
            raise self.error
        item = self.data.get(key)
        return item[0] if item else None

    def set(self, key, value, ttl_seconds=None):
        if self.error:
            raise self.error
        self.sets += 1
        self.data[key] = (value, ttl_seconds)

    def delete(self, key):
        self.data.pop(key, None)

    def get_or_compute(self, key, factory, ttl_seconds=None):
        value = self.get(key)
        if value is None:
            value = factory()
            self.set(key, value, ttl_seconds)
        return value


def _response(status: str = "ok", answer: str = "回答") -> AnswerResponse:
    return AnswerResponse(question="问题", answer=answer, status=status)


def test_cache_hit_returns_cached_result_without_recomputing() -> None:
    cache = FakeCache()
    calls: list[str] = []

    def answerer(question: str) -> AnswerResponse:
        calls.append(question)
        return _response()

    service = CachedQuestionAnswerer(answerer, cache, ttl_seconds=3600)

    first, first_cached = service.answer("问题")
    second, second_cached = service.answer("问题")

    assert first_cached is False
    assert second_cached is True
    assert first == second
    assert calls == ["问题"]
    assert cache.data


def test_normalized_question_hits_same_cache_entry() -> None:
    cache = FakeCache()
    calls = []
    service = CachedQuestionAnswerer(
        lambda question: calls.append(question) or _response(), cache, ttl_seconds=60
    )

    service.answer("高血压  饮食")
    _, cached = service.answer("高血压 饮食")

    assert cached is True
    assert len(calls) == 1


def test_degraded_answer_uses_short_ttl() -> None:
    cache = FakeCache()
    service = CachedQuestionAnswerer(
        lambda question: _response("degraded"), cache, ttl_seconds=3600
    )

    service.answer("问题")

    _, ttl = next(iter(cache.data.values()))
    assert ttl == 60


def test_invalid_answer_is_not_cached() -> None:
    cache = FakeCache()
    service = CachedQuestionAnswerer(
        lambda question: _response("invalid", ""), cache, ttl_seconds=60
    )

    service.answer("问题")

    assert cache.sets == 0


def test_use_cache_false_bypasses_cache() -> None:
    cache = FakeCache()
    calls = []
    service = CachedQuestionAnswerer(
        lambda question: calls.append(question) or _response(), cache, ttl_seconds=60
    )

    service.answer("问题", use_cache=False)
    service.answer("问题", use_cache=False)

    assert len(calls) == 2
    assert cache.gets == 0


def test_cache_failure_does_not_break_answering() -> None:
    service = CachedQuestionAnswerer(
        lambda question: _response(), FakeCache(error=RuntimeError("down")), ttl_seconds=60
    )

    response, cached = service.answer("问题")

    assert cached is False
    assert response.status == "ok"


def test_concurrent_identical_questions_compute_once() -> None:
    cache = FakeCache()
    calls: list[str] = []
    barrier = threading.Barrier(5)

    def answerer(question: str) -> AnswerResponse:
        calls.append(question)
        time.sleep(0.1)
        return _response()

    service = CachedQuestionAnswerer(answerer, cache, ttl_seconds=60)
    results: list[tuple[AnswerResponse, bool]] = []

    def worker() -> None:
        barrier.wait()
        results.append(service.answer("相同问题"))

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(calls) == 1
    assert len(results) == 5
    assert sum(1 for _, cached in results if cached) == 4


def test_ttl_zero_disables_cache() -> None:
    cache = FakeCache()
    calls = []
    service = CachedQuestionAnswerer(
        lambda question: calls.append(question) or _response(), cache, ttl_seconds=0
    )

    service.answer("问题")
    service.answer("问题")

    assert len(calls) == 2
    assert cache.gets == 0
