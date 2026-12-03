"""真实索引 + DeepSeek 的开放式问答验收（需要先构建索引）。"""

from pathlib import Path

import pytest

from contexts.medical_qa.application.use_cases.answer_open_question import (
    AnswerOpenQuestionUseCase,
)
from contexts.medical_qa.domain.services.evidence_checker import LlmEvidenceChecker
from contexts.medical_qa.domain.services.rag_prompt import RagPromptBuilder
from contexts.medical_qa.infrastructure.deepseek_llm import DeepSeekLLM
from contexts.medical_qa.infrastructure.milvus_index import MilvusLiteDocumentIndex
from contexts.medical_qa.infrastructure.process_embeddings import ProcessBgeEmbeddings
from shared.config import Settings

pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.fixture(scope="module")
def settings() -> Settings:
    current = Settings()
    if not current.llm_configured:
        pytest.skip("DEEPSEEK_API_KEY 未配置")
    if not Path(current.embedding_model_path).exists():
        pytest.skip("BGE-M3 模型路径不存在")
    return current


def test_open_question_uses_index_and_returns_citations(settings) -> None:
    index = MilvusLiteDocumentIndex(settings=settings)
    embeddings = ProcessBgeEmbeddings(settings=settings)
    try:
        if index.count() == 0:
            pytest.skip("向量索引为空，请先运行 scripts.build_index")
        llm = DeepSeekLLM(settings=settings)
        use_case = AnswerOpenQuestionUseCase(
            embeddings=embeddings,
            index=index,
            llm=llm,
            prompt_builder=RagPromptBuilder(),
            evidence_checker=LlmEvidenceChecker(llm),
            top_k=settings.retrieval_top_k,
            min_score=settings.retrieval_min_score,
        )

        response = use_case.execute("高血压患者为什么要控制食盐摄入？")
    finally:
        embeddings.close()
        index.close()

    assert response.status in ("ok", "partial")
    assert response.answer.strip()
    assert response.source == "rag"
    assert response.citations
    assert all(citation.source for citation in response.citations)
    assert response.evidence_status in ("supported", "unsupported", "unchecked")
