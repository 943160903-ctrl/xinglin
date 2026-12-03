"""文档入库用例：解析 PDF → 质量检查 → 分块 → 向量化 → 写入 Milvus。

这是应用层编排，具体的解析、向量化和存储都由端口注入，便于用假实现做
单元测试。单个文件失败不会中断整批构建，结果通过 ``IngestReport`` 返回。
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

from contexts.medical_qa.application.dto import IngestFileReport, IngestReport
from contexts.medical_qa.domain.models import DocumentChunk
from contexts.medical_qa.domain.ports import (
    DocumentIndexPort,
    DocumentLoaderPort,
    EmbeddingPort,
)
from contexts.medical_qa.domain.services.document_quality import (
    DocumentQualityAssessor,
)
from contexts.medical_qa.domain.services.text_chunker import TextChunker
from shared.errors import AppError
from shared.logging import get_logger

logger = get_logger(__name__)


class BuildDocumentIndexUseCase:
    def __init__(
        self,
        loader: DocumentLoaderPort,
        chunker: TextChunker,
        quality: DocumentQualityAssessor,
        embeddings: EmbeddingPort | None = None,
        index: DocumentIndexPort | None = None,
    ) -> None:
        self._loader = loader
        self._chunker = chunker
        self._quality = quality
        self._embeddings = embeddings
        self._index = index

    def execute(
        self,
        paths: Sequence[Path],
        *,
        dry_run: bool = False,
        batch_size: int = 32,
    ) -> IngestReport:
        if batch_size < 1:
            raise ValueError("batch_size 必须大于 0")
        if not dry_run and (self._embeddings is None or self._index is None):
            raise ValueError("非 dry_run 模式必须提供 embeddings 与 index")

        started = time.perf_counter()
        reports: list[IngestFileReport] = []
        indexed_chunks = 0
        seen_hashes: dict[str, str] = {}

        for path in sorted(paths, key=lambda item: item.name):
            report, chunks_written = self._ingest_one(
                path,
                dry_run=dry_run,
                batch_size=batch_size,
                seen_hashes=seen_hashes,
            )
            reports.append(report)
            indexed_chunks += chunks_written

        duration = time.perf_counter() - started
        report = IngestReport(
            files=tuple(reports),
            indexed_chunks=indexed_chunks,
            duration_seconds=duration,
        )
        logger.info(
            "入库完成：文件 %d（成功 %d / 跳过 %d / 失败 %d），片段 %d，用时 %.1fs",
            report.total_files,
            len(report.indexed_files),
            len(report.skipped_files),
            len(report.failed_files),
            report.indexed_chunks,
            report.duration_seconds,
        )
        return report

    # ---------------------------------------------------------------- 单文件
    def _ingest_one(
        self,
        path: Path,
        *,
        dry_run: bool,
        batch_size: int,
        seen_hashes: dict[str, str],
    ) -> tuple[IngestFileReport, int]:
        try:
            document = self._loader.load(path)
        except AppError as exc:
            logger.warning("解析失败 %s: %s", path.name, exc.detail)
            return IngestFileReport(path.name, "failed", reason=exc.user_message), 0
        except Exception as exc:  # noqa: BLE001
            logger.warning("解析失败 %s: %s", path.name, type(exc).__name__)
            return IngestFileReport(path.name, "failed", reason="文件解析失败"), 0

        pages = len(document.pages)
        quality = self._quality.assess(document.text)
        if not quality.usable:
            logger.info("跳过 %s: %s", path.name, quality.reason)
            return (
                IngestFileReport(
                    path.name,
                    "skipped",
                    pages=pages,
                    chars=quality.total_chars,
                    reason=quality.reason,
                ),
                0,
            )

        duplicate_of = seen_hashes.get(document.content_hash)
        if duplicate_of:
            reason = f"与 {duplicate_of} 内容重复"
            logger.info("跳过 %s: %s", path.name, reason)
            return (
                IngestFileReport(
                    path.name,
                    "skipped",
                    pages=pages,
                    chars=quality.total_chars,
                    reason=reason,
                ),
                0,
            )

        chunks = self._chunker.split_document(document)
        if not chunks:
            logger.info("跳过 %s: 分块后没有有效文本", path.name)
            return (
                IngestFileReport(
                    path.name,
                    "skipped",
                    pages=pages,
                    chars=quality.total_chars,
                    reason="分块后没有有效文本",
                ),
                0,
            )

        if dry_run:
            logger.info(
                "检查 %s: %d 页 / %d 字 / %d 块（dry-run，未写入）",
                path.name,
                pages,
                quality.total_chars,
                len(chunks),
            )
            if document.content_hash:
                seen_hashes[document.content_hash] = path.name
            return (
                IngestFileReport(
                    path.name,
                    "would_index",
                    pages=pages,
                    chars=quality.total_chars,
                    chunks=len(chunks),
                ),
                0,
            )

        try:
            vectors = self._embed(chunks, batch_size=batch_size, source=path.name)
            self._write(chunks, vectors, batch_size=batch_size)
        except AppError as exc:
            logger.warning("入库失败 %s: %s", path.name, exc.detail)
            return (
                IngestFileReport(
                    path.name,
                    "failed",
                    pages=pages,
                    chars=quality.total_chars,
                    chunks=len(chunks),
                    reason=exc.user_message,
                ),
                0,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("入库失败 %s: %s", path.name, type(exc).__name__)
            return (
                IngestFileReport(
                    path.name,
                    "failed",
                    pages=pages,
                    chars=quality.total_chars,
                    chunks=len(chunks),
                    reason="向量化或写入失败",
                ),
                0,
            )

        if document.content_hash:
            seen_hashes[document.content_hash] = path.name
        logger.info(
            "写入 %s: %d 页 / %d 字 / %d 块",
            path.name,
            pages,
            quality.total_chars,
            len(chunks),
        )
        return (
            IngestFileReport(
                path.name,
                "indexed",
                pages=pages,
                chars=quality.total_chars,
                chunks=len(chunks),
            ),
            len(chunks),
        )

    def _embed(
        self,
        chunks: Sequence[DocumentChunk],
        *,
        batch_size: int,
        source: str,
    ) -> list[list[float]]:
        assert self._embeddings is not None  # noqa: S101 - execute 已校验
        vectors: list[list[float]] = []
        total = len(chunks)
        for start in range(0, total, batch_size):
            batch = chunks[start : start + batch_size]
            vectors.extend(
                self._embeddings.embed_documents([chunk.text for chunk in batch])
            )
            done = min(start + batch_size, total)
            if done < total:
                logger.info("  向量化 %s: %d/%d", source, done, total)
        if len(vectors) != total:
            raise AppError("向量数量与文本数量不一致")
        return vectors

    def _write(
        self,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[Sequence[float]],
        *,
        batch_size: int,
    ) -> None:
        assert self._index is not None  # noqa: S101 - execute 已校验
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            batch_vectors = vectors[start : start + batch_size]
            self._index.add(batch, batch_vectors)
