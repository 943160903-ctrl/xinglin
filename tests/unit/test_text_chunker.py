import pytest

from contexts.medical_qa.domain.models import DocumentPage, LoadedDocument
from contexts.medical_qa.domain.services.text_chunker import TextChunker, clean_text


def _doc(*pages: str, source: str = "资料.pdf") -> LoadedDocument:
    return LoadedDocument(
        source=source,
        pages=tuple(
            DocumentPage(page=index, text=text)
            for index, text in enumerate(pages, start=1)
        ),
        content_hash="hash",
    )


def test_clean_text_removes_layout_noise() -> None:
    raw = "糖 尿 病 患 者 � 应 少 吃 糖 ， 多 吃 蔬 菜 。\n\n\n"

    cleaned = clean_text(raw)

    assert cleaned == "糖尿病患者应少吃糖，多吃蔬菜。"


def test_clean_text_keeps_english_word_spacing() -> None:
    assert clean_text("BGE-M3 model is  good") == "BGE-M3 model is good"


def test_chunks_do_not_exceed_size_and_cover_text() -> None:
    text = "第一句话内容。" * 100
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)

    chunks = chunker.split_document(_doc(text))

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 100 for chunk in chunks)
    assert chunks[0].text.startswith("第一句话内容。")
    assert chunks[-1].text.endswith("第一句话内容。")
    assert all(chunk.text.endswith("。") for chunk in chunks)


def test_adjacent_chunks_overlap() -> None:
    text = "甲" * 500
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)

    chunks = chunker.split_document(_doc(text))

    assert len(chunks) == 6
    for previous, following in zip(chunks, chunks[1:]):
        assert following.text.startswith(previous.text[-20:])


def test_chunks_do_not_cross_pages() -> None:
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)

    chunks = chunker.split_document(_doc("甲" * 300, "乙" * 300))

    assert {chunk.page for chunk in chunks} == {1, 2}
    for chunk in chunks:
        assert set(chunk.text) == ({"甲"} if chunk.page == 1 else {"乙"})


def test_chunk_ids_are_deterministic() -> None:
    document = _doc("糖尿病" * 300)
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)

    first = [chunk.chunk_id for chunk in chunker.split_document(document)]
    second = [chunk.chunk_id for chunk in chunker.split_document(document)]

    assert first == second
    assert len(set(first)) == len(first)


def test_tiny_fragments_are_dropped() -> None:
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)

    assert chunker.split_document(_doc("1", "  ")) == []


def test_invalid_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        TextChunker(chunk_size=10)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=-1)
