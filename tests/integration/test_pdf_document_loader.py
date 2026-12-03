from pathlib import Path

import pytest

from contexts.medical_qa.domain.ports import DocumentLoaderPort
from contexts.medical_qa.domain.services.document_quality import (
    DocumentQualityAssessor,
)
from contexts.medical_qa.infrastructure.pdf_document_loader import PdfDocumentLoader
from shared.config import Settings

pytestmark = pytest.mark.integration

PDF_DIR = Settings().data_path
NORMAL_PDF = PDF_DIR / (
    "BMJ基于心肾事件预防与体质量管理的2型糖尿病治疗药物动态临床实践指南解读.pdf"
)
GARBLED_PDF = PDF_DIR / "一氧化氮在肾性高血压大鼠心肌肥厚中的作用_NormalPdf.pdf"


def test_loader_satisfies_port() -> None:
    assert isinstance(PdfDocumentLoader(), DocumentLoaderPort)


def test_loads_real_pdf_with_pages_and_hash() -> None:
    if not NORMAL_PDF.is_file():
        pytest.skip("测试 PDF 不存在")

    document = PdfDocumentLoader().load(NORMAL_PDF)

    assert document.source == NORMAL_PDF.name
    assert len(document.pages) == 7
    assert document.pages[0].page == 1
    assert len(document.content_hash) == 64
    assert "糖尿病" in document.text
    assert len(document.pages[0].text) > 100


def test_garbled_pdf_is_flagged_by_quality_assessor() -> None:
    if not GARBLED_PDF.is_file():
        pytest.skip("测试 PDF 不存在")

    document = PdfDocumentLoader().load(GARBLED_PDF)
    report = DocumentQualityAssessor().assess(document.text)

    assert report.usable is False
    assert "乱码" in (report.reason or "")


def test_missing_file_raises() -> None:
    with pytest.raises(Exception):
        PdfDocumentLoader().load(Path("不存在的文件.pdf"))
