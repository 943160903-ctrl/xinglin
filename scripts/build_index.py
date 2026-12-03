"""从 data/大健康资料文档 下的 PDF 构建 Milvus Lite 向量索引。

用法：
    .venv/Scripts/python -m scripts.build_index --reset
    .venv/Scripts/python scripts/build_index.py --dry-run
    .venv/Scripts/python -m scripts.build_index --file 某某.pdf --reset

默认全量索引；``--reset`` 会先清空集合。乱码或无文本层的 PDF 会被跳过并
在汇总里说明原因，不影响其他文件。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from contexts.medical_qa.application.use_cases.build_document_index import (  # noqa: E402
    BuildDocumentIndexUseCase,
)
from contexts.medical_qa.domain.services.document_quality import (  # noqa: E402
    DocumentQualityAssessor,
)
from contexts.medical_qa.domain.services.text_chunker import TextChunker  # noqa: E402
from contexts.medical_qa.infrastructure.milvus_index import (  # noqa: E402
    MilvusLiteDocumentIndex,
)
from contexts.medical_qa.infrastructure.pdf_document_loader import (  # noqa: E402
    PdfDocumentLoader,
)
from contexts.medical_qa.infrastructure.process_embeddings import (  # noqa: E402
    ProcessBgeEmbeddings,
)
from shared.config import Settings  # noqa: E402
from shared.logging import configure_logging  # noqa: E402


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建大健康资料向量索引")
    parser.add_argument("--reset", action="store_true", help="先清空向量集合再写入")
    parser.add_argument("--dry-run", action="store_true", help="只解析和分块，不向量化、不写库")
    parser.add_argument("--limit", type=int, default=0, help="最多处理前 N 个文件")
    parser.add_argument(
        "--file",
        action="append",
        default=[],
        metavar="NAME",
        help="只处理指定文件名（可重复）",
    )
    parser.add_argument("--data-dir", default=None, help="PDF 目录，默认取配置")
    parser.add_argument("--batch-size", type=int, default=8, help="向量化与写入批大小")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出汇总")
    return parser.parse_args(argv)


def _select_paths(settings: Settings, args: argparse.Namespace) -> list[Path]:
    data_dir = Path(args.data_dir) if args.data_dir else settings.data_path
    if args.file:
        paths = [data_dir / name for name in args.file]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise SystemExit("找不到文件:\n" + "\n".join(missing))
    else:
        if not data_dir.is_dir():
            raise SystemExit(f"资料目录不存在: {data_dir}")
        paths = sorted(data_dir.glob("*.pdf"), key=lambda item: item.name)
    if args.limit > 0:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit(f"目录下没有 PDF: {data_dir}")
    return paths


def _print_report(report, *, dry_run: bool, collection: str, total_in_index: int | None) -> None:
    action = "检查" if dry_run else "索引"
    print()
    print(
        f"{action}完成：共 {report.total_files} 个文件，"
        f"成功 {len(report.indexed_files)}，跳过 {len(report.skipped_files)}，"
        f"失败 {len(report.failed_files)}；"
        f"片段 {report.indexed_chunks if not dry_run else report.total_chunks}，"
        f"用时 {report.duration_seconds:.1f}s"
    )
    if report.skipped_files:
        print("跳过文件：")
        for item in report.skipped_files:
            print(f"  - {item.source}：{item.reason}")
    if report.failed_files:
        print("失败文件：")
        for item in report.failed_files:
            print(f"  - {item.source}：{item.reason}")
    if total_in_index is not None:
        print(f"集合 {collection} 当前片段总数：{total_in_index}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    settings = Settings()
    configure_logging(settings.log_level)
    paths = _select_paths(settings, args)

    index: MilvusLiteDocumentIndex | None = None
    embeddings: ProcessBgeEmbeddings | None = None
    try:
        if not args.dry_run:
            print(f"Milvus Lite 路径：{settings.milvus_absolute_uri}")
            index = MilvusLiteDocumentIndex(settings=settings)
            if args.reset:
                index.reset()
                print(f"已清空集合 {settings.milvus_collection}")
            # 离线批量编码比在线查询慢得多，单批 8×700 字在 CPU 上也可能
            # 超过默认的 120s；构建脚本单独放宽到至少 600s。
            embedding_settings = settings.model_copy(
                update={
                    "embedding_timeout_seconds": max(
                        settings.embedding_timeout_seconds, 600
                    )
                }
            )
            embeddings = ProcessBgeEmbeddings(settings=embedding_settings)

        use_case = BuildDocumentIndexUseCase(
            loader=PdfDocumentLoader(),
            chunker=TextChunker(
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            ),
            quality=DocumentQualityAssessor(),
            embeddings=embeddings,
            index=index,
        )
        report = use_case.execute(
            paths,
            dry_run=args.dry_run,
            batch_size=args.batch_size,
        )
        total_in_index = index.count() if index is not None else None
    finally:
        if embeddings is not None:
            embeddings.close()
        if index is not None:
            index.close()

    if args.json:
        payload = dataclasses.asdict(report)
        payload["collection"] = settings.milvus_collection
        payload["total_in_index"] = total_in_index
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_report(
            report,
            dry_run=args.dry_run,
            collection=settings.milvus_collection,
            total_in_index=total_in_index,
        )
    return 1 if report.failed_files else 0


if __name__ == "__main__":
    raise SystemExit(main())
