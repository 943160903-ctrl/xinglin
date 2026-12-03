"""回答依据核验（FR-023 / ACC-018 / ACC-019）。

用 LLM 判断题对生成的回答是否都能被检索到的资料直接支持。核验本身失败
时不能让问答失败，也不能伪装成"已核验"——这时返回 ``checked=False``，
调用方据实提示即可（12.5）。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from contexts.medical_qa.domain.models import RetrievedDocument
from contexts.medical_qa.domain.ports import LLMPort
from contexts.medical_qa.domain.services.rag_prompt import _location, _truncate
from shared.errors import AppError
from shared.logging import get_logger

logger = get_logger(__name__)

_CHECK_SYSTEM_PROMPT = (
    "你是医学资料事实核验助手。请判断<回答>中的每一条结论是否能在<资料>中"
    "找到直接依据。只输出 JSON，格式为："
    '{"supported": true/false, "unsupported_claims": ["缺乏依据的结论", ...]}。'
    "如果回答只是复述资料或给出谨慎的通用提示，视为有依据；"
    "如果回答补充了资料中没有的数据、剂量、诊断或绝对化结论，则 supported=false，"
    "并列出最多 3 条缺乏依据的结论。不要输出 JSON 以外的任何内容。"
)

_MAX_CLAIMS = 3


@dataclass(frozen=True, slots=True)
class EvidenceCheck:
    checked: bool
    supported: bool = False
    unsupported_claims: tuple[str, ...] = ()
    reason: str | None = None


class LlmEvidenceChecker:
    """实现基于 LLM 的回答依据核验。"""

    def __init__(self, llm: LLMPort, *, max_source_chars: int = 600) -> None:
        self._llm = llm
        self._max_source_chars = max_source_chars

    def check(self, answer: str, documents: Sequence[RetrievedDocument]) -> EvidenceCheck:
        if not answer.strip():
            return EvidenceCheck(False, reason="回答为空，未核验")

        sources = "\n\n".join(
            f"[{index}] {_location(item.chunk.source, item.chunk.page)}\n"
            f"{_truncate(item.chunk.text.strip(), self._max_source_chars)}"
            for index, item in enumerate(documents, start=1)
        )
        user_prompt = (
            f"<资料>\n{sources}\n</资料>\n\n"
            f"<回答>\n{answer.strip()}\n</回答>\n\n"
            "请判断并输出 JSON。"
        )

        try:
            raw = self._llm.generate(
                _CHECK_SYSTEM_PROMPT,
                user_prompt,
                temperature=0.0,
                json_mode=True,
            )
        except AppError as exc:
            logger.warning("回答依据核验失败: %s", type(exc).__name__)
            return EvidenceCheck(False, reason="依据核验未完成")
        except Exception as exc:  # noqa: BLE001
            logger.warning("回答依据核验异常: %s", type(exc).__name__)
            return EvidenceCheck(False, reason="依据核验未完成")

        payload = _parse_payload(raw)
        if payload is None:
            logger.warning("回答依据核验返回无法解析的 JSON")
            return EvidenceCheck(False, reason="依据核验结果无法解析")

        claims = _claims(payload.get("unsupported_claims"))
        supported = bool(payload.get("supported")) and not claims
        return EvidenceCheck(True, supported, claims)


def _parse_payload(raw: str) -> dict | None:
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict) or "supported" not in payload:
        return None
    return payload


def _claims(value) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return ()
    claims: list[str] = []
    for item in value:
        text = str(item).strip()
        if text:
            claims.append(text[:200])
        if len(claims) >= _MAX_CLAIMS:
            break
    return tuple(claims)
