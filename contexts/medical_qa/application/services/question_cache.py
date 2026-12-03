"""问答结果缓存与相同问题的单飞处理（FR-028 / FR-029 / ACC-024）。

缓存只负责性能：任何缓存读写异常都必须回退到直接回答，不能影响问答。
降级回答只缓存很短时间，避免服务恢复后仍然返回旧的失败结果。
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable

from contexts.medical_qa.application.dto import AnswerResponse
from contexts.medical_qa.domain.ports import CachePort
from shared.logging import get_logger

logger = get_logger(__name__)

_DEGRADED_TTL_SECONDS = 60


class CachedQuestionAnswerer:
    def __init__(
        self,
        answerer: Callable[..., AnswerResponse],
        cache: CachePort,
        *,
        ttl_seconds: int,
        degraded_ttl_seconds: int = _DEGRADED_TTL_SECONDS,
    ) -> None:
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds 不能为负数")
        if degraded_ttl_seconds < 0:
            raise ValueError("degraded_ttl_seconds 不能为负数")
        self._answerer = answerer
        self._cache = cache
        self._ttl = ttl_seconds
        self._degraded_ttl = degraded_ttl_seconds
        self._guard = threading.Lock()
        self._key_locks: dict[str, list] = {}

    def answer(
        self,
        question: str,
        *,
        use_cache: bool = True,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[AnswerResponse, bool]:
        text = (question or "").strip()
        recent_history = list(history or [])[-8:]
        if not use_cache or self._ttl <= 0:
            try:
                return self._answerer(text, history=recent_history), False
            except TypeError:
                return self._answerer(text), False

        key = self._key(text, recent_history)
        cached = self._safe_get(key)
        if cached is not None:
            return cached, True

        lock = self._acquire(key)
        try:
            with lock:
                cached = self._safe_get(key)
                if cached is not None:
                    return cached, True
                try:
                    response = self._answerer(text, history=recent_history)
                except TypeError:
                    response = self._answerer(text)
                self._maybe_store(key, response)
                return response, False
        finally:
            self._release(key)

    # ---------------------------------------------------------------- 内部
    @staticmethod
    def _key(
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        normalized = " ".join(question.split()).casefold()
        history_text = "|".join(
            f"{item.get('role', '')}:{' '.join(str(item.get('content', '')).split())}"
            for item in (history or [])
        )
        raw = f"{normalized}\n{history_text}" if history_text else normalized
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return f"qa:{digest}"

    def _safe_get(self, key: str) -> AnswerResponse | None:
        try:
            return self._cache.get(key)
        except Exception as exc:  # noqa: BLE001 - 缓存故障不影响问答
            logger.warning("缓存读取失败: %s", type(exc).__name__)
            return None

    def _maybe_store(self, key: str, response: AnswerResponse) -> None:
        if response.status == "invalid":
            return
        ttl = self._degraded_ttl if response.status == "degraded" else self._ttl
        if ttl <= 0:
            return
        try:
            self._cache.set(key, response, ttl)
        except Exception as exc:  # noqa: BLE001
            logger.warning("缓存写入失败: %s", type(exc).__name__)

    def _acquire(self, key: str) -> threading.Lock:
        with self._guard:
            entry = self._key_locks.get(key)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._key_locks[key] = entry
            entry[1] += 1
            return entry[0]

    def _release(self, key: str) -> None:
        with self._guard:
            entry = self._key_locks.get(key)
            if entry is None:
                return
            entry[1] -= 1
            if entry[1] <= 0:
                self._key_locks.pop(key, None)
