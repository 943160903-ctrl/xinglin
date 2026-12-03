from contexts.medical_qa.domain.services.document_quality import (
    DocumentQualityAssessor,
)


def test_normal_chinese_text_is_usable() -> None:
    report = DocumentQualityAssessor().assess(
        "高血压患者需要长期监测血压，并控制食盐摄入。" * 20
    )

    assert report.usable is True
    assert report.reason is None
    assert report.cjk_ratio > 0.9


def test_symbol_mojibake_is_rejected() -> None:
    report = DocumentQualityAssessor().assess('!"#$%&\'()%*+,-./01' * 60)

    assert report.usable is False
    assert "乱码" in (report.reason or "")


def test_wrong_cjk_encoding_is_rejected() -> None:
    # 旧字体错位会把中文映射到 U+0xxx 等非汉字区。
    report = DocumentQualityAssessor().assess("ᇏԵ࣮၄॓ն࿐" * 60)

    assert report.usable is False
    assert "乱码" in (report.reason or "")


def test_empty_text_is_rejected() -> None:
    report = DocumentQualityAssessor().assess(" \n\t ")

    assert report.usable is False
    assert "没有可提取" in (report.reason or "")


def test_too_short_text_is_rejected() -> None:
    report = DocumentQualityAssessor().assess("高血压患者" * 10)

    assert report.usable is False
    assert "过少" in (report.reason or "")


def test_replacement_characters_do_not_block_readable_text() -> None:
    report = DocumentQualityAssessor().assess(
        "本文研究糖尿病患者的血压变化���共 120 例。" * 20
    )

    assert report.usable is True
    assert report.replacement_ratio > 0
