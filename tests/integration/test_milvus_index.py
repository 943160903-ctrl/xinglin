import pytest

from contexts.medical_qa.domain.models import DocumentChunk
from contexts.medical_qa.domain.ports import DocumentIndexPort
from contexts.medical_qa.infrastructure.milvus_index import MilvusLiteDocumentIndex
from shared.errors import VectorStoreError

pytestmark = pytest.mark.integration


@pytest.fixture()
def index(tmp_path) -> MilvusLiteDocumentIndex:
    instance = MilvusLiteDocumentIndex(
        path=str(tmp_path / "index.db"),
        collection="test_medical_docs",
        dimension=4,
    )
    yield instance
    instance.close()


def test_index_satisfies_port(index: MilvusLiteDocumentIndex) -> None:
    assert isinstance(index, DocumentIndexPort)


def test_add_search_and_count(index: MilvusLiteDocumentIndex) -> None:
    chunks = [
        DocumentChunk("c1", "感冒通常表现为咳嗽、流涕。", "docA", 1),
        DocumentChunk("c2", "高血压需要长期监测血压。", "docB", 2),
        DocumentChunk("c3", "糖尿病与饮食控制密切相关。", "docA", 3),
    ]
    vectors = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0]]

    assert index.add(chunks, vectors) == 3
    assert index.count() == 3

    results = index.search([1.0, 0.0, 0.0, 0.0], limit=2)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "c1"
    assert results[0].score > 0.99
    assert results[0].chunk.text.startswith("感冒")
    assert results[0].chunk.page == 1


def test_search_filter_expression(index: MilvusLiteDocumentIndex) -> None:
    chunks = [
        DocumentChunk("c1", "感冒资料", "docA", 1),
        DocumentChunk("c2", "高血压资料", "docB", 2),
    ]
    index.add(chunks, [[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0]])

    results = index.search(
        [1.0, 0.0, 0.0, 0.0], limit=5, filter_expression='source == "docB"'
    )

    assert [item.chunk.chunk_id for item in results] == ["c2"]


def test_reset_recreates_empty_collection(index: MilvusLiteDocumentIndex) -> None:
    index.add([DocumentChunk("c1", "文本", "doc", 1)], [[1.0, 0.0, 0.0, 0.0]])
    assert index.count() == 1

    index.reset()

    assert index.count() == 0


def test_dimension_mismatch_is_rejected(index: MilvusLiteDocumentIndex) -> None:
    with pytest.raises(VectorStoreError):
        index.add([DocumentChunk("c1", "文本", "doc", 1)], [[1.0, 0.0]])


def test_empty_directory_is_used_as_lite_storage(tmp_path) -> None:
    path = tmp_path / "milvus_agent.db"
    path.mkdir()

    instance = MilvusLiteDocumentIndex(
        path=str(path), collection="test_convert", dimension=4
    )
    try:
        # milvus-lite 3.x 在给定路径上维护一个目录，而不是单文件
        assert path.is_dir()
        assert instance.count() == 0
        assert instance.add(
            [DocumentChunk("c1", "文本", "doc", 1)], [[1.0, 0.0, 0.0, 0.0]]
        ) == 1
    finally:
        instance.close()


def test_non_empty_directory_is_rejected(tmp_path) -> None:
    path = tmp_path / "milvus_agent.db"
    path.mkdir()
    (path / "keep.txt").write_text("do not delete", encoding="utf-8")

    with pytest.raises(VectorStoreError):
        MilvusLiteDocumentIndex(path=str(path), collection="test_reject", dimension=4)


def test_reopened_collection_is_loaded_for_search(tmp_path) -> None:
    path = str(tmp_path / "reopen.db")
    first = MilvusLiteDocumentIndex(
        path=path, collection="test_reopen", dimension=4
    )
    first.add([DocumentChunk("c1", "感冒资料", "doc", 1)], [[1.0, 0.0, 0.0, 0.0]])
    first.close()

    second = MilvusLiteDocumentIndex(
        path=path, collection="test_reopen", dimension=4
    )
    try:
        assert second.count() == 1
        hits = second.search([1.0, 0.0, 0.0, 0.0], limit=1)
        assert [item.chunk.chunk_id for item in hits] == ["c1"]
    finally:
        second.close()
