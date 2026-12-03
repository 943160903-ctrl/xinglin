"""BGE-M3 本地向量化适配器。

模型只加载一次（进程级缓存），CPU 推理默认使用归一化向量 + 余弦相似度。
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from shared.config import Settings, get_settings
from shared.errors import EmbeddingError
from shared.logging import get_logger

logger = get_logger(__name__)

_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_MODEL_LOCK = threading.Lock()


def _load_model(model_path: str, device: str) -> Any:
    key = (model_path, device)
    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(key)
        if model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("加载向量化模型: %s (device=%s)", model_path, device)
            model = SentenceTransformer(model_path, device=device)
            _MODEL_CACHE[key] = model
            logger.info("向量化模型加载完成")
        return model


class BgeM3Embeddings:
    """实现 ``EmbeddingPort``。"""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: Any | None = None,
        batch_size: int = 16,
    ) -> None:
        self._settings = settings or get_settings()
        self._batch_size = batch_size
        self._lock = threading.RLock()

        path = Path(self._settings.embedding_model_path)
        if model is None and not path.exists():
            raise EmbeddingError(f"向量化模型路径不存在: {path}")

        try:
            self._model = model or _load_model(
                str(path), self._settings.embedding_device
            )
            # sentence-transformers 6.x 把方法改名为 get_embedding_dimension，
            # 这里兼容新旧版本，避免启动时的 FutureWarning。
            get_dimension = getattr(self._model, "get_embedding_dimension", None)
            if get_dimension is None:
                get_dimension = self._model.get_sentence_embedding_dimension
            self._dimension = int(get_dimension())
        except EmbeddingError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("向量化模型加载失败: %s", type(exc).__name__)
            raise EmbeddingError("向量化模型加载失败") from exc

        configured_dim = self._settings.embedding_dimension
        if configured_dim and self._dimension != configured_dim:
            raise EmbeddingError(
                f"向量维度不一致: 模型={self._dimension}, 配置={configured_dim}"
            )

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            with self._lock:
                vectors = self._model.encode(
                    list(texts),
                    normalize_embeddings=True,
                    batch_size=self._batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
            return vectors.tolist()
        except Exception as exc:  # noqa: BLE001
            logger.warning("文档向量化失败: %s", type(exc).__name__)
            raise EmbeddingError("文档向量化失败") from exc

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
