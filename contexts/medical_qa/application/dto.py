"""应用层返回给接口层的 DTO。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SourceCitation:
    """回答引用的资料定位信息（FR-023 / 14.8）。"""

    source: str
    page: int | None = None
    chunk_id: str = ""


@dataclass(frozen=True, slots=True)
class AnswerResponse:
    question: str
    answer: str
    status: str
    intents: tuple[str, ...] = ()
    entity: str | None = None
    confidence: float = 0.0
    source: str = "rule"
    citations: tuple[SourceCitation, ...] = ()
    # supported / unsupported / unchecked / not_checked
    evidence_status: str = "not_checked"
    # graph / rag / hybrid；由大模型路由结果带出
    retrieval_route: str | None = None


@dataclass(frozen=True, slots=True)
class IngestFileReport:
    """单个文件的入库结果。"""

    source: str
    status: str  # indexed / would_index / skipped / failed
    pages: int = 0
    chars: int = 0
    chunks: int = 0
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class IngestReport:
    """一次索引构建的汇总结果。"""

    files: tuple[IngestFileReport, ...] = ()
    indexed_chunks: int = 0
    duration_seconds: float = 0.0

    @property
    def total_files(self) -> int:
        return len(self.files)

    @property
    def indexed_files(self) -> tuple[IngestFileReport, ...]:
        return tuple(
            item for item in self.files if item.status in ("indexed", "would_index")
        )

    @property
    def skipped_files(self) -> tuple[IngestFileReport, ...]:
        return tuple(item for item in self.files if item.status == "skipped")

    @property
    def failed_files(self) -> tuple[IngestFileReport, ...]:
        return tuple(item for item in self.files if item.status == "failed")

    @property
    def total_chunks(self) -> int:
        return sum(item.chunks for item in self.files)
