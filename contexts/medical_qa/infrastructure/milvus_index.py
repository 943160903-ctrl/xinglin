"""Milvus Lite 文档索引适配器（本地 .db 文件，无需独立服务）。"""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pymilvus import MilvusClient

from contexts.medical_qa.domain.models import DocumentChunk, RetrievedDocument
from shared.config import Settings, get_settings
from shared.errors import VectorStoreError
from shared.logging import get_logger

logger = get_logger(__name__)

_OUTPUT_FIELDS = ["text", "source", "page", "chunk_id", "metadata_json"]


class MilvusLiteDocumentIndex:
    """实现 ``DocumentIndexPort``。

    使用 pymilvus 的 ``MilvusClient`` 直接操作集合；已在 Windows 上验证
    milvus-lite 3.2.2 建表、插入、检索可用。
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        path: str | None = None,
        collection: str | None = None,
        dimension: int | None = None,
        client: MilvusClient | None = None,
    ) -> None:
        settings = settings or get_settings()
        self._collection = collection or settings.milvus_collection
        self._dimension = dimension or settings.embedding_dimension
        self._path = path or settings.milvus_absolute_uri
        self._lock = threading.RLock()

        if client is None:
            self._prepare_local_path()
            try:
                client = MilvusClient(uri=self._path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Milvus Lite 初始化失败: %s", type(exc).__name__)
                raise VectorStoreError("向量库初始化失败") from exc
        self._client = client

        try:
            self._ensure_collection()
        except VectorStoreError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Milvus 集合初始化失败: %s", type(exc).__name__)
            raise VectorStoreError("向量库集合初始化失败") from exc

    # ---------------------------------------------------------------- 初始化
    def _prepare_local_path(self) -> None:
        if "://" in self._path:
            return
        path = Path(self._path)
        if path.exists() and path.is_dir():
            # milvus-lite 3.x 的本地库本身就是一个目录；空目录或已初始化的
            # 数据库目录都可以直接使用，只有不认识的非空目录才拒绝。
            recognized = {"LOCK", "collections", "databases", ".database-staging"}
            if any(path.iterdir()) and not recognized & {item.name for item in path.iterdir()}:
                raise VectorStoreError(f"Milvus Lite 路径是非空目录: {path}")
            logger.info("使用已有的 Milvus Lite 数据库目录: %s", path)
        path.parent.mkdir(parents=True, exist_ok=True)

    def _ensure_collection(self) -> None:
        with self._lock:
            if not self._client.has_collection(self._collection):
                self._client.create_collection(
                    collection_name=self._collection,
                    dimension=self._dimension,
                    metric_type="COSINE",
                    auto_id=True,
                    primary_field_name="id",
                    vector_field_name="vector",
                    enable_dynamic_field=True,
                )
            # 已存在的集合在 Milvus Lite 中可能是 released 状态；每次打开
            # 数据库后都显式 load，否则 search/query 会报 code=101。
            self._load()

    def _load(self) -> None:
        loader = getattr(self._client, "load_collection", None)
        if loader is not None:
            try:
                loader(self._collection)
            except Exception as exc:  # noqa: BLE001
                logger.debug("load_collection 忽略异常: %s", type(exc).__name__)

    # ---------------------------------------------------------------- 写
    def add(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("文档数量与向量数量不一致")
        if not chunks:
            return 0

        rows: list[dict[str, Any]] = []
        for chunk, vector in zip(chunks, embeddings):
            if len(vector) != self._dimension:
                raise VectorStoreError(
                    f"向量维度不一致: 期望 {self._dimension}, 实际 {len(vector)}"
                )
            rows.append(
                {
                    "vector": list(vector),
                    "text": chunk.text,
                    "source": chunk.source,
                    "page": chunk.page if chunk.page is not None else -1,
                    "chunk_id": chunk.chunk_id,
                    "metadata_json": json.dumps(chunk.metadata, ensure_ascii=False),
                }
            )

        try:
            with self._lock:
                self._client.insert(collection_name=self._collection, data=rows)
                flush = getattr(self._client, "flush", None)
                if flush is not None:
                    flush(self._collection)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Milvus 写入失败: %s", type(exc).__name__)
            raise VectorStoreError("文档写入向量库失败") from exc
        return len(rows)

    # ---------------------------------------------------------------- 读
    def search(
        self,
        query_embedding: Sequence[float],
        *,
        limit: int = 5,
        filter_expression: str | None = None,
    ) -> list[RetrievedDocument]:
        if len(query_embedding) != self._dimension:
            raise VectorStoreError(
                f"查询向量维度不一致: 期望 {self._dimension}, 实际 {len(query_embedding)}"
            )
        try:
            with self._lock:
                raw = self._client.search(
                    collection_name=self._collection,
                    data=[list(query_embedding)],
                    filter=filter_expression or "",
                    limit=limit,
                    output_fields=_OUTPUT_FIELDS,
                    search_params={"metric_type": "COSINE"},
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Milvus 检索失败: %s", type(exc).__name__)
            raise VectorStoreError("文档检索失败") from exc

        hits = raw[0] if raw else []
        results: list[RetrievedDocument] = []
        for hit in hits:
            entity = hit.get("entity") or {}
            page = entity.get("page")
            try:
                metadata = json.loads(entity.get("metadata_json") or "{}")
            except json.JSONDecodeError:
                metadata = {}
            chunk = DocumentChunk(
                chunk_id=str(entity.get("chunk_id", hit.get("id", ""))),
                text=str(entity.get("text", "")),
                source=str(entity.get("source", "")),
                page=None if page in (None, -1) else int(page),
                metadata=metadata,
            )
            results.append(
                RetrievedDocument(chunk=chunk, score=float(hit.get("distance", 0.0)))
            )
        return results

    def count(self) -> int:
        with self._lock:
            try:
                rows = self._client.query(
                    collection_name=self._collection,
                    filter="",
                    output_fields=["count(*)"],
                )
                if rows:
                    return int(rows[0].get("count(*)") or 0)
            except Exception as exc:  # noqa: BLE001
                logger.debug("count(*) 失败，尝试 get_collection_stats: %s", type(exc).__name__)
            try:
                stats = self._client.get_collection_stats(self._collection)
                return int(stats.get("row_count") or 0)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Milvus 统计失败: %s", type(exc).__name__)
                raise VectorStoreError("向量库统计失败") from exc

    def healthcheck(self) -> bool:
        try:
            with self._lock:
                return bool(self._client.has_collection(self._collection))
        except Exception:  # noqa: BLE001
            return False

    # ---------------------------------------------------------------- 运维
    def reset(self) -> None:
        """重建集合，供离线索引脚本使用。"""
        try:
            with self._lock:
                if self._client.has_collection(self._collection):
                    self._client.drop_collection(self._collection)
                self._ensure_collection()
        except VectorStoreError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Milvus 重建失败: %s", type(exc).__name__)
            raise VectorStoreError("向量库重建失败") from exc

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:  # noqa: BLE001
            pass
