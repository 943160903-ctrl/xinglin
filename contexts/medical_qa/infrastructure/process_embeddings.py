"""进程隔离的 BGE-M3 向量化适配器。

主进程不 import torch / sentence-transformers，避免在 Windows 上与
milvus-lite 的 faiss 后台索引线程发生 OpenMP/GIL 死锁。模型加载与编码
全部发生在 ``embedding_worker`` 子进程。
"""

from __future__ import annotations

import multiprocessing as mp
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from contexts.medical_qa.infrastructure.embedding_worker import serve_bge_embeddings
from shared.config import Settings, get_settings
from shared.errors import EmbeddingError
from shared.logging import get_logger

logger = get_logger(__name__)


class ProcessBgeEmbeddings:
    """实现 ``EmbeddingPort``，通过管道与 BGE-M3 子进程通信。"""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        context: Any | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._context = context or mp.get_context("spawn")
        self._lock = threading.RLock()
        self._parent_conn: Any | None = None
        self._process: Any | None = None
        self._dimension = int(self._settings.embedding_dimension or 1024)

    @property
    def dimension(self) -> int:
        return self._dimension

    # ---------------------------------------------------------------- 生命周期
    def _ensure_worker_locked(self) -> None:
        if self._process is not None and self._process.is_alive() and self._parent_conn is not None:
            return

        self._reset_worker_locked()

        model_path = Path(self._settings.embedding_model_path)
        if not model_path.exists():
            raise EmbeddingError(f"向量化模型路径不存在: {model_path}")

        logger.info("启动 BGE-M3 子进程...")
        parent_conn, child_conn = self._context.Pipe()
        process = self._context.Process(
            target=serve_bge_embeddings,
            args=(
                child_conn,
                str(model_path),
                self._settings.embedding_device,
                self._settings.embedding_threads,
            ),
            daemon=True,
        )
        process.start()
        child_conn.close()

        self._parent_conn = parent_conn
        self._process = process

        if not parent_conn.poll(self._settings.embedding_startup_timeout_seconds):
            self._reset_worker_locked()
            raise EmbeddingError("向量化模型子进程启动超时")

        try:
            status, payload = parent_conn.recv()
        except (EOFError, OSError) as exc:
            self._reset_worker_locked()
            raise EmbeddingError("向量化模型子进程异常退出") from exc

        if status != "ready":
            self._reset_worker_locked()
            raise EmbeddingError(f"向量化模型加载失败: {payload}")

        actual_dimension = int(payload)
        configured = int(self._settings.embedding_dimension or 0)
        if configured and actual_dimension != configured:
            self._reset_worker_locked()
            raise EmbeddingError(
                f"向量维度不一致: 模型={actual_dimension}, 配置={configured}"
            )
        self._dimension = actual_dimension
        logger.info("BGE-M3 子进程就绪 (dim=%s)", actual_dimension)

    def _reset_worker_locked(self) -> None:
        conn, process = self._parent_conn, self._process
        self._parent_conn = None
        self._process = None
        if conn is not None:
            try:
                conn.send(None)
            except Exception:  # noqa: BLE001
                pass
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        if process is not None:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    def close(self) -> None:
        with self._lock:
            self._reset_worker_locked()

    # ---------------------------------------------------------------- 请求
    def _request(self, kind: str, payload: Any) -> Any:
        with self._lock:
            self._ensure_worker_locked()
            assert self._parent_conn is not None  # noqa: S101 - 上面的方法保证非空

            try:
                self._parent_conn.send((kind, payload))
            except (BrokenPipeError, EOFError, OSError) as exc:
                self._reset_worker_locked()
                raise EmbeddingError("向量化子进程不可用") from exc

            if not self._parent_conn.poll(self._settings.embedding_timeout_seconds):
                self._reset_worker_locked()
                raise EmbeddingError("向量化请求超时")

            try:
                status, body = self._parent_conn.recv()
            except (EOFError, OSError) as exc:
                self._reset_worker_locked()
                raise EmbeddingError("向量化子进程异常退出") from exc

            if status != "ok":
                raise EmbeddingError(str(body))
            return body

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._request("documents", [str(text) for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    # ---------------------------------------------------------------- 健康
    def healthcheck(self) -> bool:
        """首次调用会加载模型（约 20s），之后只检查子进程是否存活。"""
        try:
            with self._lock:
                self._ensure_worker_locked()
                return bool(
                    self._process is not None
                    and self._process.is_alive()
                    and self._parent_conn is not None
                )
        except EmbeddingError:
            return False
