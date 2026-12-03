"""领域端口（依赖倒置的抽象）。

domain 只定义"需要什么能力"，infrastructure 提供具体实现。
端口只使用标准库类型，禁止出现 neo4j / langchain / pymilvus 等 SDK 类型。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from pathlib import Path

from contexts.medical_qa.domain.models import (
    DocumentChunk,
    LoadedDocument,
    QuestionUnderstanding,
    RetrievedDocument,
)


@runtime_checkable
class IntentClassifierPort(Protocol):
    """把自然语言问题转换为意图 + 实体。"""

    def classify(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
    ) -> QuestionUnderstanding | None:
        """返回问题理解结果；无法由大模型识别时返回 None。"""


@runtime_checkable
class LLMPort(Protocol):
    """大模型文本生成能力。"""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        """生成文本；失败时抛出 ``UpstreamUnavailableError`` 等应用异常。"""

    def healthcheck(self) -> bool:
        """返回模型服务当前是否可用。"""


@runtime_checkable
class EmbeddingPort(Protocol):
    """文本向量化能力。"""

    @property
    def dimension(self) -> int:
        """向量维度。"""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """批量向量化文档。"""

    def embed_query(self, text: str) -> list[float]:
        """向量化查询文本，必须与文档向量处于同一空间。"""


@runtime_checkable
class KnowledgeGraphPort(Protocol):
    """只读知识图谱查询能力。"""

    def read(
        self,
        cypher: str,
        parameters: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        """执行只读查询。实现必须使用只读事务，写操作会被拒绝。"""

    def healthcheck(self) -> bool:
        """返回图谱服务当前是否可用。"""

    def close(self) -> None:
        """释放连接资源。"""


@runtime_checkable
class DocumentLoaderPort(Protocol):
    """从本地文件中解析出按页组织的纯文本。"""

    def load(self, path: Path) -> LoadedDocument:
        """读取并解析文件；解析失败时抛出应用异常。"""


@runtime_checkable
class DocumentIndexPort(Protocol):
    """文档向量索引能力。"""

    def add(self, chunks: Sequence[DocumentChunk], embeddings: Sequence[Sequence[float]]) -> int:
        """写入文档片段及其向量，返回写入数量。"""

    def search(
        self,
        query_embedding: Sequence[float],
        *,
        limit: int = 5,
        filter_expression: str | None = None,
    ) -> list[RetrievedDocument]:
        """按向量相似度检索文档片段。"""

    def count(self) -> int:
        """返回索引中的片段数量。"""

    def healthcheck(self) -> bool:
        """返回向量库当前是否可用。"""

    def reset(self) -> None:
        """清空索引，供知识库全量重建使用。"""

    def close(self) -> None:
        """释放资源。"""


@runtime_checkable
class CachePort(Protocol):
    """带 TTL 的缓存能力；实现必须处理并发相同 key 的单飞。"""

    def get(self, key: str) -> Any | None:
        """读取未过期的缓存值。"""

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        """写入缓存值。"""

    def get_or_compute(
        self,
        key: str,
        factory: Callable[[], Any],
        ttl_seconds: int | None = None,
    ) -> Any:
        """命中直接返回；未命中时只允许一个线程执行 factory，其余等待结果。"""

    def delete(self, key: str) -> None:
        """删除缓存值。"""
