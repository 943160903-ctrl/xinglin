"""文本清洗与分块。

分块规则（Step 3）：
- 按页切分，片段不跨页，保留页码方便回答标注来源；
- 目标长度 ``chunk_size``（默认 700 字），相邻片段重叠 ``chunk_overlap``；
- 优先在句末标点处断开，避免把一句话拦腰截断；
- 片段 id 由「文件名 + 页码 + 序号」哈希得到，重建索引时保持稳定。

纯标准库实现，不依赖 LangChain 或任何 SDK。
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator

from contexts.medical_qa.domain.models import DocumentChunk, LoadedDocument

# 清洗后仍可能留下的控制字符、零宽字符、BOM。
_JUNK = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏‪-‮﻿]"
)
_HORIZONTAL_SPACE = re.compile("[ \t 　]+")
_SPACE_BETWEEN_CJK = re.compile(
    "(?<=[一-鿿])[ \t ]+(?=[一-鿿])"
)
_SPACE_BEFORE_PUNCT = re.compile(
    "[ \t ]+(?=[，。！？；：、）》」』】])"
)
_SPACE_AFTER_PUNCT = re.compile(
    "(?<=[，。！？；：、])[ \t ]+(?=[一-鿿])"
)
_SPACE_AFTER_OPEN = re.compile("(?<=[（《「『【])[ \t ]+")
_SENTENCE_ENDINGS = frozenset("。！？；!?;\n")
_MIN_CHUNK_CHARS = 20


def clean_text(text: str) -> str:
    """去掉 PDF 版式噪声，得到适合检索的连续中文文本。"""
    if not text:
        return ""
    text = text.replace("�", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _JUNK.sub("", text)
    text = _HORIZONTAL_SPACE.sub(" ", text)
    text = _SPACE_BETWEEN_CJK.sub("", text)
    text = _SPACE_BEFORE_PUNCT.sub("", text)
    text = _SPACE_AFTER_PUNCT.sub("", text)
    text = _SPACE_AFTER_OPEN.sub("", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


class TextChunker:
    def __init__(self, *, chunk_size: int = 700, chunk_overlap: int = 100) -> None:
        if chunk_size < 50:
            raise ValueError("chunk_size 不能小于 50")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必须满足 0 <= overlap < chunk_size")
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    @property
    def chunk_overlap(self) -> int:
        return self._chunk_overlap

    def split_document(self, document: LoadedDocument) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        for page in document.pages:
            text = clean_text(page.text)
            if not text:
                continue
            for ordinal, part in enumerate(self._split_text(text)):
                chunks.append(
                    DocumentChunk(
                        chunk_id=_chunk_id(document.source, page.page, ordinal),
                        text=part,
                        source=document.source,
                        page=page.page,
                        metadata={
                            "page": page.page,
                            "chunk_index": ordinal,
                            "content_hash": document.content_hash,
                        },
                    )
                )
        return chunks

    # ---------------------------------------------------------------- 内部
    def _split_text(self, text: str) -> Iterator[str]:
        length = len(text)
        start = 0
        while start < length:
            end = min(start + self._chunk_size, length)
            if end < length:
                end = self._preferred_end(text, start, end)

            part = text[start:end].strip()
            if len(part) >= _MIN_CHUNK_CHARS:
                yield part

            if end >= length:
                break
            next_start = max(end - self._chunk_overlap, start + 1)
            while next_start < length and text[next_start].isspace():
                next_start += 1
            start = next_start

    def _preferred_end(self, text: str, start: int, end: int) -> int:
        """在窗口后半段回退到最近的句末标点，找不到则硬切。"""
        floor = max(start + self._chunk_size // 2, end - 200)
        for index in range(end - 1, floor - 1, -1):
            if text[index] in _SENTENCE_ENDINGS:
                return index + 1
        for index in range(end - 1, floor - 1, -1):
            if text[index].isspace():
                return index
        return end


def _chunk_id(source: str, page: int, ordinal: int) -> str:
    raw = f"{source}#{page}#{ordinal}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]
