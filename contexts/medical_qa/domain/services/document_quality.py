"""文档文本质量判定。

部分 PDF 没有可用的文本层（扫描件），或使用了错误的字体编码，``pypdf``
提取出来的是符号乱码。这类文本如果进入向量库，会挤占检索结果并污染回答，
因此在入库前统一过滤。

判定只看提取结果本身，不依赖任何第三方库，便于单元测试。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_CJK = re.compile(r"[一-鿿]")
_NON_SPACE = re.compile(r"\S")


@dataclass(frozen=True, slots=True)
class TextQualityReport:
    """一个文件的文本质量指标。"""

    total_chars: int
    cjk_ratio: float
    replacement_ratio: float
    usable: bool
    reason: str | None = None


class DocumentQualityAssessor:
    """用中文字符占比识别乱码 / 无文本层文件。

    语料全部是中文医学文献：正常文件的中文字符占比在 0.23 以上，乱码文件
    接近 0（符号乱码、旧字体错位、扫描件），两者区分度很大。少量 ``�``
    替换字符（如数字丢失）不影响正文可读性，清洗时会移除。
    """

    def __init__(
        self,
        *,
        min_chars: int = 200,
        min_cjk_ratio: float = 0.20,
    ) -> None:
        if min_chars < 0:
            raise ValueError("min_chars 不能为负数")
        if not 0.0 <= min_cjk_ratio <= 1.0:
            raise ValueError("min_cjk_ratio 必须在 [0, 1] 之间")
        self._min_chars = min_chars
        self._min_cjk_ratio = min_cjk_ratio

    def assess(self, text: str) -> TextQualityReport:
        chars = _NON_SPACE.findall(text or "")
        total = len(chars)
        if total == 0:
            return TextQualityReport(0, 0.0, 0.0, False, "没有可提取的文本（可能是扫描件）")

        cjk = sum(1 for char in chars if _CJK.match(char))
        replacements = sum(1 for char in chars if char == "�")
        cjk_ratio = cjk / total
        replacement_ratio = replacements / total

        if total < self._min_chars:
            return TextQualityReport(
                total,
                cjk_ratio,
                replacement_ratio,
                False,
                f"有效文本过少（{total} 字）",
            )
        if cjk_ratio < self._min_cjk_ratio:
            return TextQualityReport(
                total,
                cjk_ratio,
                replacement_ratio,
                False,
                f"文本乱码（中文字符占比 {cjk_ratio:.1%}）",
            )
        return TextQualityReport(total, cjk_ratio, replacement_ratio, True)
