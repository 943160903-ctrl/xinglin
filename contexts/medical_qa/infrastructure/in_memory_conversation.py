"""基于 LangGraph InMemorySaver 的会话记忆，并用 Redis 做持久化镜像。

设计：
- InMemorySaver 仍是当前进程的活跃记忆，读写路径不变；
- 每次 append 同步写 Redis；
- 进程重启后，第一次读取某个 thread 时从 Redis 回填 InMemorySaver；
- Redis 不可用时不阻断问答，自动退化为纯进程内记忆。
"""

from __future__ import annotations

import json
import os
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from shared.config import get_settings
from shared.logging import get_logger

logger = get_logger(__name__)


class ConversationState(TypedDict):
    messages: Annotated[list[Any], add_messages]


class InMemoryConversationStore:
    """按 thread_id 保存消息；InMemorySaver 为热数据，Redis 为持久化副本。"""

    def __init__(
        self,
        *,
        redis_url: str | None = None,
        ttl_seconds: int | None = None,
    ) -> None:
        self._saver = InMemorySaver()
        builder = StateGraph(ConversationState)
        builder.add_node("keep", lambda state: {})
        builder.add_edge(START, "keep")
        builder.add_edge("keep", END)
        self._graph = builder.compile(checkpointer=self._saver)

        settings = get_settings()
        self._redis_url = (
            redis_url
            or settings.redis_url.strip()
            or "redis://127.0.0.1:6379/0"
        )
        self._ttl = int(
            ttl_seconds
            if ttl_seconds is not None
            else os.environ.get("CONVERSATION_REDIS_TTL_SECONDS", "2592000")
        )
        self._redis = self._connect_redis()

    def _connect_redis(self):
        try:
            from redis import Redis

            client = Redis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
            )
            client.ping()
            logger.info("会话持久化 Redis 已连接")
            return client
        except Exception as exc:  # noqa: BLE001 - Redis 故障不能阻断问答
            logger.warning(
                "会话持久化 Redis 不可用，退化为进程内记忆: %s",
                type(exc).__name__,
            )
            return None

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    @staticmethod
    def _key(thread_id: str) -> str:
        return f"xinglin:conversation:{thread_id}"

    def _read_memory(self, thread_id: str) -> list[dict[str, str]]:
        try:
            snapshot = self._graph.get_state(self._config(thread_id))
            values = snapshot.values or {}
            raw_messages = values.get("messages", [])
        except Exception:  # noqa: BLE001 - 记忆失败不应阻断问答
            return []

        result: list[dict[str, str]] = []
        for message in raw_messages:
            role = "user" if message.__class__.__name__ == "HumanMessage" else "assistant"
            content = getattr(message, "content", "")
            if content:
                result.append({"role": role, "content": str(content)})
        return result

    def _write_redis(self, thread_id: str, messages: list[dict[str, str]]) -> None:
        if self._redis is None:
            return
        try:
            key = self._key(thread_id)
            pipe = self._redis.pipeline()
            pipe.delete(key)
            if messages:
                pipe.rpush(
                    key,
                    *[
                        json.dumps(item, ensure_ascii=False)
                        for item in messages
                    ],
                )
                pipe.expire(key, self._ttl)
            pipe.execute()
        except Exception as exc:  # noqa: BLE001
            logger.warning("会话写入 Redis 失败: %s", type(exc).__name__)
            self._redis = None

    def _read_redis(self, thread_id: str) -> list[dict[str, str]]:
        if self._redis is None:
            return []
        try:
            raw = self._redis.lrange(self._key(thread_id), 0, -1)
        except Exception as exc:  # noqa: BLE001
            logger.warning("会话读取 Redis 失败: %s", type(exc).__name__)
            self._redis = None
            return []

        result: list[dict[str, str]] = []
        for item in raw:
            try:
                value = json.loads(item)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(value, dict):
                continue
            role = str(value.get("role") or "")
            content = str(value.get("content") or "")
            if role in {"user", "assistant"} and content:
                result.append({"role": role, "content": content})
        return result

    def _hydrate(self, thread_id: str, messages: list[dict[str, str]]) -> None:
        if not messages:
            return
        try:
            self._graph.update_state(
                self._config(thread_id),
                {"messages": messages},
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("会话回填失败: %s", type(exc).__name__)

    def _ensure_mirror(self, thread_id: str) -> None:
        if self._redis is None:
            return
        try:
            if not self._redis.exists(self._key(thread_id)):
                self._write_redis(thread_id, self._read_memory(thread_id))
        except Exception as exc:  # noqa: BLE001
            logger.warning("会话镜像检查失败: %s", type(exc).__name__)

    def messages(self, thread_id: str) -> list[dict[str, str]]:
        result = self._read_memory(thread_id)
        if result:
            return result

        # 进程重启后，InMemorySaver 为空；从 Redis 回填。
        restored = self._read_redis(thread_id)
        if restored:
            self._hydrate(thread_id, restored)
            logger.info("已从 Redis 回填会话: %s", thread_id)
        return restored

    def append(self, thread_id: str, role: str, content: str) -> None:
        if not content:
            return

        # 先补齐 Redis 旧消息，再更新内存并追加，避免镜像缺失时重复写入。
        if self._redis is not None:
            self._ensure_mirror(thread_id)

        self._graph.update_state(
            self._config(thread_id),
            {"messages": [{"role": role, "content": content}]},
        )

        if self._redis is None:
            return
        try:
            key = self._key(thread_id)
            self._redis.rpush(
                key,
                json.dumps(
                    {"role": role, "content": content},
                    ensure_ascii=False,
                ),
            )
            self._redis.expire(key, self._ttl)
        except Exception as exc:  # noqa: BLE001
            logger.warning("会话追加 Redis 失败: %s", type(exc).__name__)
            self._redis = None

    def clear(self, thread_id: str) -> None:
        try:
            self._saver.delete_thread(thread_id)
        except Exception:  # noqa: BLE001
            pass
        if self._redis is not None:
            try:
                self._redis.delete(self._key(thread_id))
            except Exception as exc:  # noqa: BLE001
                logger.warning("会话删除 Redis 失败: %s", type(exc).__name__)
