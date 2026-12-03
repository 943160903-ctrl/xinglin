from pathlib import Path

import pytest

from contexts.medical_qa.application.use_cases.build_document_index import (
    BuildDocumentIndexUseCase,
)
from contexts.medical_qa.domain.models import DocumentChunk, DocumentPage, LoadedDocument
from contexts.medical_qa.domain.services.document_quality import (
    DocumentQualityAssessor,
)
from contexts.medical_qa.domain.services.text_chunker import TextChunker
from shared.errors import InvalidRequestError

GOOD_TEXT = "高血压患者需要长期监测血压，并控制食盐摄入。" * 20


def _document(source: str, text: str = GOOD_TEXT, *, content_hash: str = "h1") -> LoadedDocument:
    return LoadedDocument(
        source=source,
        pages=(DocumentPage(page=1, text=text),),
        content_hash=content_hash,
    )


class FakeLoader:
    def __init__(self, documents: dict[str, LoadedDocument], failing=()) -> None:
        self._documents = documents
        self._failing = set(failing)
        self.loaded: list[str] = []

    def load(self, path: Path) -> LoadedDocument:
        self.loaded.append(path.name)
        if path.name in self._failing:
            raise InvalidRequestError("PDF 文件无法解析")
        return self._documents[path.name]


class FakeEmbeddings:
    dimension = 2

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class FakeIndex:
    def __init__(self) -> None:
        self.chunks: list[DocumentChunk] = []
        self.vectors: list[list[float]] = []
        self.batches: list[int] = []

    def add(self, chunks, embeddings) -> int:
        self.batches.append(len(chunks))
        self.chunks.extend(chunks)
        self.vectors.extend(embeddings)
        return len(chunks)

    def search(self, query_embedding, *, limit=5, filter_expression=None):
        return []

    def count(self) -> int:
        return len(self.chunks)

    def healthcheck(self) -> bool:
        return True

    def reset(self) -> None:
        self.chunks.clear()
        self.vectors.clear()

    def close(self) -> None:
        pass


def _use_case(loader, embeddings=None, index=None, chunk_size=100) -> BuildDocumentIndexUseCase:
    return BuildDocumentIndexUseCase(
        loader=loader,
        chunker=TextChunker(chunk_size=chunk_size, chunk_overlap=20),
        quality=DocumentQualityAssessor(),
        embeddings=embeddings,
        index=index,
    )


def test_indexes_usable_documents_in_batches() -> None:
    documents = {"a.pdf": _document("a.pdf", content_hash="ha")}
    loader = FakeLoader(documents)
    embeddings = FakeEmbeddings()
    index = FakeIndex()

    report = _use_case(loader, embeddings, index).execute(
        [Path("a.pdf")], batch_size=2
    )

    expected_chunks = TextChunker(chunk_size=100, chunk_overlap=20).split_document(
        documents["a.pdf"]
    )
    assert report.indexed_chunks == len(expected_chunks)
    assert report.indexed_files[0].status == "indexed"
    assert index.count() == len(expected_chunks)
    assert all(len(batch) <= 2 for batch in embeddings.calls)
    assert all(batch <= 2 for batch in index.batches)


def test_duplicate_documents_are_skipped() -> None:
    loader = FakeLoader(
        {
            "a.pdf": _document("a.pdf", content_hash="same"),
            "b.pdf": _document("b.pdf", content_hash="same"),
        }
    )
    index = FakeIndex()

    report = _use_case(loader, FakeEmbeddings(), index).execute(
        [Path("a.pdf"), Path("b.pdf")]
    )

    assert report.indexed_files[0].source == "a.pdf"
    assert report.skipped_files[0].source == "b.pdf"
    assert "内容重复" in (report.skipped_files[0].reason or "")
    assert index.count() == report.indexed_chunks


def test_low_quality_document_is_skipped_without_embedding() -> None:
    loader = FakeLoader({"bad.pdf": _document("bad.pdf", '!"#$%\'()' * 100)})
    embeddings = FakeEmbeddings()

    report = _use_case(loader, embeddings, FakeIndex()).execute([Path("bad.pdf")])

    assert report.skipped_files[0].status == "skipped"
    assert "乱码" in (report.skipped_files[0].reason or "")
    assert embeddings.calls == []


def test_dry_run_does_not_embed_or_write() -> None:
    loader = FakeLoader({"a.pdf": _document("a.pdf")})
    embeddings = FakeEmbeddings()
    index = FakeIndex()

    report = _use_case(loader, embeddings, index).execute(
        [Path("a.pdf")], dry_run=True
    )

    assert report.indexed_files[0].status == "would_index"
    assert report.indexed_files[0].chunks > 0
    assert embeddings.calls == []
    assert index.chunks == []


def test_failed_file_does_not_stop_other_files() -> None:
    loader = FakeLoader(
        {"a.pdf": _document("a.pdf", content_hash="ha")},
        failing={"bad.pdf"},
    )
    index = FakeIndex()

    report = _use_case(loader, FakeEmbeddings(), index).execute(
        [Path("bad.pdf"), Path("a.pdf")]
    )

    assert [item.source for item in report.failed_files] == ["bad.pdf"]
    assert [item.source for item in report.indexed_files] == ["a.pdf"]
    assert index.count() == report.indexed_chunks


def test_invalid_batch_size_is_rejected() -> None:
    with pytest.raises(ValueError):
        _use_case(FakeLoader({})).execute([], dry_run=True, batch_size=0)


def test_non_dry_run_requires_dependencies() -> None:
    with pytest.raises(ValueError):
        _use_case(FakeLoader({})).execute([Path("a.pdf")])


def test_empty_file_list_returns_empty_report() -> None:
    report = _use_case(FakeLoader({}), FakeEmbeddings(), FakeIndex()).execute([])

    assert report.total_files == 0
    assert report.indexed_chunks == 0
