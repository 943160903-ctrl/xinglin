"""真实 PDF → BGE-M3 → Milvus Lite → 语义检索 的端到端验证。"""

from pathlib import Path

import pytest

from contexts.medical_qa.application.use_cases.build_document_index import (
    BuildDocumentIndexUseCase,
)
from contexts.medical_qa.domain.services.document_quality import (
    DocumentQualityAssessor,
)
from contexts.medical_qa.domain.services.text_chunker import TextChunker
from contexts.medical_qa.infrastructure.milvus_index import MilvusLiteDocumentIndex
from contexts.medical_qa.infrastructure.pdf_document_loader import PdfDocumentLoader
from contexts.medical_qa.infrastructure.process_embeddings import ProcessBgeEmbeddings
from shared.config import Settings

pytestmark = [pytest.mark.integration, pytest.mark.slow]

PDF = Settings().data_path / (
    "饮用水中七种微量元素与原发性高血压患病率关系的初步研究_NormalPdf.pdf"
)


@pytest.fixture(scope="module")
def embeddings() -> ProcessBgeEmbeddings:
    settings = Settings()
    if not Path(settings.embedding_model_path).exists():
        pytest.skip("BGE-M3 模型路径不存在")
    instance = ProcessBgeEmbeddings(settings=settings)
    yield instance
    instance.close()


def test_pdf_ingest_and_semantic_search(tmp_path, embeddings) -> None:
    if not PDF.is_file():
        pytest.skip("测试 PDF 不存在")

    settings = Settings()
    index = MilvusLiteDocumentIndex(
        path=str(tmp_path / "rag.db"),
        collection="test_rag_ingest",
        dimension=embeddings.dimension,
    )
    try:
        use_case = BuildDocumentIndexUseCase(
            loader=PdfDocumentLoader(),
            chunker=TextChunker(chunk_size=400, chunk_overlap=80),
            quality=DocumentQualityAssessor(),
            embeddings=embeddings,
            index=index,
        )

        report = use_case.execute([PDF], batch_size=16)

        assert [item.status for item in report.indexed_files] == ["indexed"]
        assert report.indexed_chunks > 0
        assert index.count() == report.indexed_chunks

        query = embeddings.embed_query("饮用水中微量元素与原发性高血压有什么关系？")
        results = index.search(query, limit=5)

        assert results
        assert any(
            "高血压" in hit.chunk.text or "微量元素" in hit.chunk.text
            for hit in results
        )
        assert all(hit.chunk.source == PDF.name for hit in results)
        assert all(hit.chunk.page is not None for hit in results)
    finally:
        index.close()
