"""FastAPI 组合根：创建并持有所有适配器与用例。

只有接口层允许同时依赖 application / domain / infrastructure。任何外部
依赖初始化失败都只降级对应能力，不阻止服务启动（NFR-AVA-01）。
"""

from __future__ import annotations

from contexts.medical_qa.application.dto import AnswerResponse
from contexts.medical_qa.application.services.compound_question_planner import (
    CompoundQuestionPlanner,
)
from contexts.medical_qa.application.services.question_cache import (
    CachedQuestionAnswerer,
)
from contexts.medical_qa.application.use_cases.answer_fixed_question import (
    AnswerFixedQuestionUseCase,
)
from contexts.medical_qa.application.use_cases.answer_open_question import (
    AnswerOpenQuestionUseCase,
)
from contexts.medical_qa.application.use_cases.answer_question import (
    AnswerQuestionUseCase,
)
from contexts.medical_qa.application.use_cases.build_document_index import (
    BuildDocumentIndexUseCase,
)
from contexts.medical_qa.domain.services.answer_formatter import FixedAnswerFormatter
from contexts.medical_qa.domain.services.document_quality import (
    DocumentQualityAssessor,
)
from contexts.medical_qa.domain.services.text_chunker import TextChunker
from contexts.medical_qa.domain.services.entity_resolver import EntityResolver
from contexts.medical_qa.domain.services.evidence_checker import LlmEvidenceChecker
from contexts.medical_qa.domain.services.fixed_query_service import (
    FixedQuestionAnswerService,
)
from contexts.medical_qa.domain.services.graph_search import KnowledgeGraphSearcher
from contexts.medical_qa.domain.services.nl2cypher import Nl2CypherService
from contexts.medical_qa.domain.services.intent_classifier import (
    HybridIntentClassifier,
    LLMIntentClassifier,
    RuleBasedIntentClassifier,
)
from contexts.medical_qa.domain.services.rag_prompt import RagPromptBuilder
from contexts.medical_qa.infrastructure.cache import InMemoryTTLCache
from contexts.medical_qa.infrastructure.deepseek_llm import DeepSeekLLM
from contexts.medical_qa.infrastructure.milvus_index import MilvusLiteDocumentIndex
from contexts.medical_qa.infrastructure.neo4j_repository import Neo4jKnowledgeRepository
from contexts.medical_qa.infrastructure.pdf_document_loader import PdfDocumentLoader
from contexts.medical_qa.infrastructure.process_embeddings import ProcessBgeEmbeddings
from shared.config import Settings
from shared.logging import get_logger

logger = get_logger(__name__)

_UNAVAILABLE_ANSWER = "资料检索暂时不可用，请稍后再试。"


class _UnavailableOpenQA:
    """向量库初始化失败时的降级实现。"""

    def execute(
        self,
        question: str,
        *,
        graph_context: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> AnswerResponse:
        return AnswerResponse(
            question=question,
            answer=_UNAVAILABLE_ANSWER,
            status="degraded",
            source="rag",
        )


class AppContainer:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._closed = False

        self._cache = InMemoryTTLCache(
            ttl_seconds=settings.cache_ttl_seconds,
            max_entries=settings.cache_max_entries,
        )
        self._graph = Neo4jKnowledgeRepository(settings)
        self._resolver = EntityResolver(self._graph)
        self._llm = DeepSeekLLM(settings)

        rule = RuleBasedIntentClassifier(self._resolver)
        llm_classifier = (
            LLMIntentClassifier(self._llm, self._resolver)
            if self._llm.configured
            else None
        )
        self._classifier = HybridIntentClassifier(rule, llm_classifier)

        self._embeddings = ProcessBgeEmbeddings(settings)
        self._index: MilvusLiteDocumentIndex | None = None
        try:
            self._index = MilvusLiteDocumentIndex(settings=settings)
        except Exception as exc:  # noqa: BLE001 - 单依赖失败只降级 RAG
            logger.warning("向量库初始化失败: %s", type(exc).__name__)

        fixed = AnswerFixedQuestionUseCase(
            self._classifier,
            FixedQuestionAnswerService(self._graph),
            FixedAnswerFormatter(),
        )
        if self._index is not None:
            open_qa = AnswerOpenQuestionUseCase(
                self._embeddings,
                self._index,
                self._llm,
                RagPromptBuilder(),
                LlmEvidenceChecker(self._llm),
                top_k=settings.retrieval_top_k,
                min_score=settings.retrieval_min_score,
            )
        else:
            open_qa = _UnavailableOpenQA()
        self._agent = AnswerQuestionUseCase(
            self._classifier,
            fixed,
            open_qa,
            KnowledgeGraphSearcher(self._graph, llm=self._llm),
            Nl2CypherService(self._llm, self._graph),
            compound_planner=CompoundQuestionPlanner(self._llm),
        )
        self._answerer = CachedQuestionAnswerer(
            self._agent.execute,
            self._cache,
            ttl_seconds=settings.cache_ttl_seconds,
        )

    # ---------------------------------------------------------------- 用例
    def answer(
        self,
        question: str,
        *,
        use_cache: bool = True,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[AnswerResponse, bool]:
        return self._answerer.answer(
            question,
            use_cache=use_cache,
            history=history,
        )

    @property
    def can_ingest(self) -> bool:
        return self._index is not None and self._embeddings is not None

    def ingest_pdfs(
        self,
        paths: list,
        *,
        batch_size: int = 8,
    ):
        """使用当前进程的共享向量库/向量化进程入库，不重建、不清空集合。"""
        if self._index is None or self._embeddings is None:
            raise RuntimeError("向量库或向量化服务不可用")
        use_case = BuildDocumentIndexUseCase(
            loader=PdfDocumentLoader(),
            chunker=TextChunker(
                chunk_size=self._settings.chunk_size,
                chunk_overlap=self._settings.chunk_overlap,
            ),
            quality=DocumentQualityAssessor(),
            embeddings=self._embeddings,
            index=self._index,
        )
        return use_case.execute(paths, batch_size=batch_size)

    def document_count(self) -> int:
        if self._index is None:
            return 0
        try:
            return self._index.count()
        except Exception:  # noqa: BLE001
            return 0

    def health_checks(self) -> dict[str, str]:
        checks: dict[str, str] = {"app": "ok"}
        checks["knowledge_graph"] = self._check(self._graph.healthcheck)
        checks["vector_store"] = (
            self._check(self._index.healthcheck) if self._index is not None else "error"
        )
        checks["llm"] = "ok" if self._llm.configured else "not_configured"
        # BGE-M3 首次加载约 20s，健康检查不主动触发加载。
        checks["embedding"] = "lazy"
        return checks

    @staticmethod
    def _check(probe) -> str:
        try:
            return "ok" if probe() else "error"
        except Exception:  # noqa: BLE001
            return "error"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for closer in (
            self._embeddings.close,
            self._index.close if self._index is not None else None,
            self._graph.close,
        ):
            if closer is None:
                continue
            try:
                closer()
            except Exception:  # noqa: BLE001
                pass


def build_container(settings: Settings) -> AppContainer:
    return AppContainer(settings)
