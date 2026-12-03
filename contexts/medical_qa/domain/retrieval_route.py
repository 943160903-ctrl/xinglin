"""检索路径：由大模型根据问题和意图决定，不由规则路由。"""

from __future__ import annotations

from enum import Enum


class RetrievalRoute(str, Enum):
    GRAPH = "graph"
    RAG = "rag"
    HYBRID = "hybrid"
