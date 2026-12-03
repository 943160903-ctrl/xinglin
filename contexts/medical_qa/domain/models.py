"""医疗问答领域的值对象。

这些对象不依赖任何框架或 SDK，可以在纯单元测试中构造。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from contexts.medical_qa.domain.intents import EntityType, Intent
from contexts.medical_qa.domain.retrieval_route import RetrievalRoute


@dataclass(frozen=True, slots=True)
class DocumentPage:
    """文档中的一页原始文本。"""

    page: int
    text: str


@dataclass(frozen=True, slots=True)
class LoadedDocument:
    """已解析的原始文档；页码从 1 开始。"""

    source: str
    pages: tuple[DocumentPage, ...]
    content_hash: str = ""

    @property
    def text(self) -> str:
        return "\n".join(page.text for page in self.pages)


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """从医学资料中切分出的一段可检索文本。"""

    chunk_id: str
    text: str
    source: str
    page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievedDocument:
    """向量检索命中的文档片段及相似度分数。"""

    chunk: DocumentChunk
    score: float


@dataclass(frozen=True, slots=True)
class ResolvedEntity:
    """对齐到知识图谱的名称。"""

    name: str
    entity_type: EntityType
    matched_text: str
    score: int = 0


@dataclass(frozen=True, slots=True)
class QuestionUnderstanding:
    """问题理解结果：意图列表 + 实体。"""

    question: str
    intents: tuple[Intent, ...]
    entity: ResolvedEntity | None = None
    confidence: float = 0.0
    source: str = "rule"
    retrieval_route: RetrievalRoute | None = None

    @property
    def primary_intent(self) -> Intent:
        return self.intents[0] if self.intents else Intent.OPEN_QUESTION

    @property
    def fixed_intents(self) -> tuple[Intent, ...]:
        return tuple(
            intent
            for intent in self.intents
            if intent not in (Intent.OPEN_QUESTION, Intent.SMALLTALK)
        )


@dataclass(frozen=True, slots=True)
class IntentResult:
    """单个固定意图的图谱查询结果。"""

    intent: Intent
    entity: ResolvedEntity
    values: tuple[str, ...] = ()
    attribute: str | None = None

    @property
    def is_empty(self) -> bool:
        return not self.values


@dataclass(frozen=True, slots=True)
class FixedQuestionResult:
    """18 类固定问答的结构化结果。"""

    question: str
    understanding: QuestionUnderstanding
    results: tuple[IntentResult, ...] = ()
