"""真实 Neo4j + 已构建索引 + DeepSeek 的统一问答 Agent 验收。"""

from pathlib import Path

import pytest

from contexts.medical_qa.application.use_cases.answer_fixed_question import (
    AnswerFixedQuestionUseCase,
)
from contexts.medical_qa.application.use_cases.answer_open_question import (
    AnswerOpenQuestionUseCase,
)
from contexts.medical_qa.application.use_cases.answer_question import (
    AnswerQuestionUseCase,
)
from contexts.medical_qa.domain.services.answer_formatter import FixedAnswerFormatter
from contexts.medical_qa.domain.services.entity_resolver import (
    ALL_ENTITY_TYPES,
    EntityResolver,
)
from contexts.medical_qa.domain.services.evidence_checker import LlmEvidenceChecker
from contexts.medical_qa.domain.services.fixed_query_service import (
    FixedQuestionAnswerService,
)
from contexts.medical_qa.domain.services.intent_classifier import (
    HybridIntentClassifier,
    LLMIntentClassifier,
    RuleBasedIntentClassifier,
)
from contexts.medical_qa.domain.services.rag_prompt import RagPromptBuilder
from contexts.medical_qa.infrastructure.deepseek_llm import DeepSeekLLM
from contexts.medical_qa.infrastructure.milvus_index import MilvusLiteDocumentIndex
from contexts.medical_qa.infrastructure.neo4j_repository import Neo4jKnowledgeRepository
from contexts.medical_qa.infrastructure.process_embeddings import ProcessBgeEmbeddings
from shared.config import Settings

pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.fixture(scope="module")
def services():
    settings = Settings()
    if not settings.llm_configured:
        pytest.skip("DEEPSEEK_API_KEY 未配置")
    if not Path(settings.embedding_model_path).exists():
        pytest.skip("BGE-M3 模型路径不存在")

    graph = Neo4jKnowledgeRepository(settings)
    if not graph.healthcheck():
        graph.close()
        pytest.skip("Neo4j 不可用")
    resolver = EntityResolver(graph)
    try:
        resolver.warmup(ALL_ENTITY_TYPES)
    except Exception:
        graph.close()
        pytest.skip("Neo4j 实体名称加载失败")

    index = MilvusLiteDocumentIndex(settings=settings)
    if index.count() == 0:
        index.close()
        graph.close()
        pytest.skip("向量索引为空，请先运行 scripts.build_index")

    llm = DeepSeekLLM(settings=settings)
    classifier = HybridIntentClassifier(
        RuleBasedIntentClassifier(resolver),
        LLMIntentClassifier(llm, resolver),
    )
    embeddings = ProcessBgeEmbeddings(settings=settings)
    fixed = AnswerFixedQuestionUseCase(
        classifier,
        FixedQuestionAnswerService(graph),
        FixedAnswerFormatter(),
    )
    open_qa = AnswerOpenQuestionUseCase(
        embeddings,
        index,
        llm,
        RagPromptBuilder(),
        LlmEvidenceChecker(llm),
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
    )
    agent = AnswerQuestionUseCase(classifier, fixed, open_qa)
    yield agent, graph
    embeddings.close()
    index.close()
    graph.close()


def test_fixed_question_uses_knowledge_graph(services) -> None:
    agent, _ = services

    response = agent.execute("感冒有什么症状")

    assert response.status in ("ok", "partial")
    assert response.entity == "感冒"
    assert "症状" in response.answer
    assert response.source in ("rule", "hybrid")


def test_colloquial_question_also_uses_graph_search(services) -> None:
    agent, _ = services

    response = agent.execute("最近总是很累")

    assert response.source in ("graph_llm", "graph_search", "hybrid")
    assert response.answer.strip()
    assert response.status in ("ok", "partial")


def test_open_question_combines_retrieval_and_generation(services) -> None:
    agent, _ = services

    response = agent.execute("高血压患者平时生活中应该注意哪些方面？")

    assert response.status in ("ok", "partial")
    assert response.source in ("rag", "hybrid")
    assert response.citations
    assert response.evidence_status in ("supported", "unsupported", "unchecked")
    assert "高血压" in response.answer or "血压" in response.answer
