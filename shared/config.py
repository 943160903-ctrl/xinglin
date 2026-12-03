"""全局配置。

配置只在这里读取一次，其他层通过 ``get_settings()`` 获取，不允许各模块
自行读取环境变量，避免配置来源分散。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _ascii_safe_milvus_path(path: Path) -> Path:
    """Windows 上 faiss 无法在非 ASCII 路径写索引文件，自动换到用户目录。

    Milvus Lite 的内部索引由 faiss 写盘；路径里出现中文时 ``faiss`` 会报
    ``could not open ... No such file or directory``。这里只在 Windows 且
    路径非 ASCII 时生效，ASCII 路径保持原样。
    """
    if os.name != "nt" or path.as_posix().isascii():
        return path
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home())
    return base / "xinglin_medical_qa" / path.name


class Settings(BaseSettings):
    """应用配置，可通过环境变量或项目根目录的 ``.env`` 覆盖。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- 应用 ----
    app_name: str = "杏林大健康 AI 问答系统"
    app_version: str = "0.1.0"
    environment: str = "dev"
    log_level: str = "INFO"

    # ---- Neo4j 知识图谱（只读） ----
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "12345678"
    neo4j_database: str = "neo4j"

    # ---- DeepSeek（OpenAI 兼容接口） ----
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    llm_timeout_seconds: int = 60

    # ---- 向量化模型（BGE-M3） ----
    embedding_model_path: Path = Path(r"D:\code\models\bge-m3")
    embedding_device: str = "cpu"
    embedding_dimension: int = 1024
    # BGE-M3 只在独立子进程中加载，线程数不影响主进程里的 Milvus/faiss。
    embedding_threads: int = Field(default=8, ge=1, le=32)
    # 子进程首次加载 BGE-M3 需要 20s 左右；编码大文档时单次可能更久。
    embedding_startup_timeout_seconds: int = 180
    embedding_timeout_seconds: int = 120

    # ---- Milvus Lite ----
    # 注意：不要命名为 MILVUS_URI。pymilvus 会自动读取 .env 中的 MILVUS_URI，
    # 并把它当成远程服务地址解析（只接受 http(s)://），导致 import 阶段报错。
    milvus_lite_path: str = "milvus_agent.db"
    milvus_collection: str = "medical_docs"

    # ---- 文档与检索 ----
    data_dir: Path = Path("data") / "大健康资料文档"
    chunk_size: int = 700
    chunk_overlap: int = 100
    retrieval_top_k: int = 5
    # 低于该余弦相似度的片段不参与开放式问答，避免拿无关资料硬答。
    retrieval_min_score: float = Field(default=0.30, ge=0.0, le=1.0)

    # ---- 问答与缓存 ----
    cache_ttl_seconds: int = Field(default=3600, ge=0)
    cache_max_entries: int = Field(default=512, ge=1)
    request_timeout_seconds: int = 90
    redis_url: str = ""  # 可选；为空时只使用进程内缓存

    @property
    def data_path(self) -> Path:
        """数据目录的绝对路径。"""
        return self.data_dir if self.data_dir.is_absolute() else PROJECT_ROOT / self.data_dir

    @property
    def milvus_absolute_uri(self) -> str:
        """Milvus Lite 需要绝对文件路径；远程 URI 原样返回。"""
        if "://" in self.milvus_lite_path:
            return self.milvus_lite_path
        path = Path(self.milvus_lite_path)
        resolved = path if path.is_absolute() else PROJECT_ROOT / path
        return str(_ascii_safe_milvus_path(resolved))

    @property
    def llm_configured(self) -> bool:
        return bool(self.deepseek_api_key.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
