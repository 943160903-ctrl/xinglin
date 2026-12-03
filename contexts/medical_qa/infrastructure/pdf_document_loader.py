"""PDF 文档解析适配器（pypdf）。

只负责把 PDF 变成「按页的纯文本」，不做清洗、分块或质量判断——那些属于
领域层。解析前读取整个文件计算内容哈希，用于识别重复上传的文件。
"""

from __future__ import annotations

import hashlib
import io
import logging
import warnings
from pathlib import Path

from pypdf import PdfReader

from contexts.medical_qa.domain.models import DocumentPage, LoadedDocument
from shared.errors import InvalidRequestError
from shared.logging import get_logger

logger = get_logger(__name__)

# 大量医学 PDF 存在重复字体字典等问题，pypdf 会逐页打印警告；不影响解析。
logging.getLogger("pypdf").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning, module="pypdf")


class PdfDocumentLoader:
    """实现 ``DocumentLoaderPort``。"""

    def load(self, path: Path) -> LoadedDocument:
        path = Path(path)
        if not path.is_file():
            raise InvalidRequestError(f"文件不存在: {path}")

        data = path.read_bytes()
        content_hash = hashlib.sha256(data).hexdigest()

        try:
            reader = PdfReader(io.BytesIO(data), strict=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("PDF 打开失败 %s: %s", path.name, type(exc).__name__)
            raise InvalidRequestError("PDF 文件无法解析") from exc

        pages: list[DocumentPage] = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:  # noqa: BLE001 - 单页失败不影响整份文档
                logger.warning(
                    "PDF 第 %d 页解析失败 %s: %s",
                    number,
                    path.name,
                    type(exc).__name__,
                )
                text = ""
            pages.append(DocumentPage(page=number, text=text))

        return LoadedDocument(
            source=path.name,
            pages=tuple(pages),
            content_hash=content_hash,
        )
