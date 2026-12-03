"""BGE-M3 子进程 worker。

Windows 上 torch/faiss 的 OpenMP 运行时会在同一进程内与 milvus-lite 的
后台索引线程冲突，表现为 Milvus 查询永久阻塞。因此把模型推理放到独立
进程：主进程只操作 Milvus，子进程只加载 torch/BGE-M3。
"""

from __future__ import annotations

import os
from typing import Any


def serve_bge_embeddings(
    conn: Any,
    model_path: str,
    device: str,
    threads: int = 1,
) -> None:
    """子进程入口：加载模型，循环处理 query / documents 请求。"""
    # 必须在 import torch 之前设置，顺序不能调整。
    thread_count = max(1, int(threads))
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["OMP_NUM_THREADS"] = str(thread_count)
    os.environ["MKL_NUM_THREADS"] = str(thread_count)

    try:
        import torch

        torch.set_num_threads(thread_count)
        from contexts.medical_qa.infrastructure.bge_embeddings import BgeM3Embeddings
        from shared.config import Settings

        settings = Settings(
            embedding_model_path=model_path,
            embedding_device=device,
        )
        embeddings = BgeM3Embeddings(settings=settings)
        conn.send(("ready", embeddings.dimension))
    except Exception as exc:  # noqa: BLE001 - 把失败原因通过管道报告给主进程
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
        conn.close()
        return

    try:
        while True:
            request = conn.recv()
            if request is None:
                break
            kind, payload = request
            try:
                if kind == "query":
                    conn.send(("ok", embeddings.embed_query(payload)))
                elif kind == "documents":
                    conn.send(("ok", embeddings.embed_documents(payload)))
                else:
                    conn.send(("error", f"未知请求类型: {kind}"))
            except Exception as exc:  # noqa: BLE001
                conn.send(("error", f"{type(exc).__name__}: {exc}"))
    except (EOFError, OSError):
        pass
    finally:
        conn.close()
