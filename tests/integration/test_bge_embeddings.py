import sys
from pathlib import Path

import pytest

from contexts.medical_qa.domain.ports import EmbeddingPort
from contexts.medical_qa.infrastructure.process_embeddings import ProcessBgeEmbeddings
from shared.config import Settings

pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.fixture(scope="module")
def embeddings() -> ProcessBgeEmbeddings:
    settings = Settings()
    if not Path(settings.embedding_model_path).exists():
        pytest.skip("BGE-M3 模型路径不存在")
    instance = ProcessBgeEmbeddings(settings=settings)
    yield instance
    instance.close()


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def test_embeddings_satisfy_port(embeddings: ProcessBgeEmbeddings) -> None:
    assert isinstance(embeddings, EmbeddingPort)
    assert embeddings.dimension == 1024


def test_parent_process_does_not_import_torch(
    embeddings: ProcessBgeEmbeddings,
) -> None:
    # 这是进程隔离的核心保证：主进程一旦加载 torch，Milvus 查询会卡死。
    embeddings.embed_query("感冒有哪些症状？")
    assert "torch" not in sys.modules
    assert "sentence_transformers" not in sys.modules


def test_document_vectors_are_normalized(embeddings: ProcessBgeEmbeddings) -> None:
    vectors = embeddings.embed_documents(["感冒通常表现为咳嗽和流涕。"])

    assert len(vectors) == 1
    assert len(vectors[0]) == 1024
    norm = sum(value * value for value in vectors[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-3


def test_query_prefers_semantically_closer_document(
    embeddings: ProcessBgeEmbeddings,
) -> None:
    cold_text, hypertension_text = embeddings.embed_documents(
        [
            "感冒通常会出现咳嗽、流涕、发热等症状。",
            "高血压患者需要长期监测血压并控制食盐摄入。",
        ]
    )
    query = embeddings.embed_query("感冒有哪些症状？")

    assert _cosine(query, cold_text) > _cosine(query, hypertension_text)


def test_empty_documents_returns_empty_list_without_starting_worker() -> None:
    instance = ProcessBgeEmbeddings()
    try:
        assert instance.embed_documents([]) == []
    finally:
        instance.close()
