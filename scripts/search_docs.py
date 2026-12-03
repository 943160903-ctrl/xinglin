"""向量库语义检索冒烟工具。

用法：
    .venv/Scripts/python -m scripts.search_docs "高血压患者饮食要注意什么？"
    .venv/Scripts/python -m scripts.search_docs "糖尿病" --limit 8 --source 某文件.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from contexts.medical_qa.infrastructure.milvus_index import (  # noqa: E402
    MilvusLiteDocumentIndex,
)
from contexts.medical_qa.infrastructure.process_embeddings import (  # noqa: E402
    ProcessBgeEmbeddings,
)
from shared.config import Settings  # noqa: E402


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检索大健康资料向量库")
    parser.add_argument("query", nargs="+", help="查询文本，可一次传多个")
    parser.add_argument("--limit", type=int, default=5, help="返回条数")
    parser.add_argument("--source", default=None, help="只检索指定文件名")
    parser.add_argument("--max-chars", type=int, default=160, help="片段预览长度")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    settings = Settings()
    filter_expression = None
    if args.source:
        safe_source = args.source.replace('"', "")
        filter_expression = f'source == "{safe_source}"'

    embeddings = ProcessBgeEmbeddings(settings=settings)
    index = MilvusLiteDocumentIndex(settings=settings)
    queries = args.query if isinstance(args.query, list) else [args.query]
    try:
        for query in queries:
            vector = embeddings.embed_query(query)
            results = index.search(
                vector,
                limit=args.limit,
                filter_expression=filter_expression,
            )
            _print_results(query, results, args.max_chars)
    finally:
        embeddings.close()
        index.close()
    return 0


def _print_results(query: str, results, max_chars: int) -> None:
    if not results:
        print(f"查询：{query}\n没有检索到相关片段。\n")
        return
    print(f"查询：{query}")
    print(f"命中 {len(results)} 条\n")
    for rank, hit in enumerate(results, start=1):
        chunk = hit.chunk
        text = " ".join(chunk.text.split())
        if len(text) > max_chars:
            text = text[:max_chars] + "…"
        print(f"[{rank}] score={hit.score:.4f}  来源={chunk.source}  页={chunk.page}")
        print(f"    {text}\n")


if __name__ == "__main__":
    raise SystemExit(main())
