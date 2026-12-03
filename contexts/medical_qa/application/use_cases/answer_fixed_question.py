"""固定问答用例：理解问题 → 查询图谱 → 模板回答。"""

from __future__ import annotations

from contexts.medical_qa.application.dto import AnswerResponse
from contexts.medical_qa.domain.intents import Intent
from contexts.medical_qa.domain.models import QuestionUnderstanding
from contexts.medical_qa.domain.ports import IntentClassifierPort
from contexts.medical_qa.domain.services.answer_formatter import FixedAnswerFormatter
from contexts.medical_qa.domain.services.fixed_query_service import (
    FixedQuestionAnswerService,
)
from shared.errors import AppError
from shared.logging import get_logger

logger = get_logger(__name__)

_GREETING = (
    "你好，我是杏林大健康 AI 问答助手。"
    "你可以询问疾病症状、病因、预防、治疗、药品、食品、检查等问题。"
)


class AnswerFixedQuestionUseCase:
    def __init__(
        self,
        classifier: IntentClassifierPort | None,
        query_service: FixedQuestionAnswerService,
        formatter: FixedAnswerFormatter,
    ) -> None:
        self._classifier = classifier
        self._query_service = query_service
        self._formatter = formatter

    def execute(self, question: str) -> AnswerResponse:
        text = (question or "").strip()
        if not text:
            return AnswerResponse(
                question=question,
                answer="请输入你想咨询的大健康问题。",
                status="invalid",
            )

        if self._classifier is None:
            return AnswerResponse(
                question=question,
                answer="智能问答服务暂时不可用，请稍后再试。",
                status="degraded",
                source="rule",
            )

        understanding = self._classifier.classify(text)
        if understanding is None:
            return AnswerResponse(
                question=question,
                answer="智能问答服务暂时不可用，请稍后再试。",
                status="degraded",
                source="rule",
            )
        return self.answer(understanding, question=text)

    def answer(
        self,
        understanding: QuestionUnderstanding,
        *,
        question: str | None = None,
    ) -> AnswerResponse:
        """用已经识别好的意图回答，供 Agent 编排复用分类结果。"""
        text = (question or understanding.question or "").strip()

        if understanding.primary_intent is Intent.SMALLTALK:
            return AnswerResponse(
                question=text,
                answer=_GREETING,
                status="smalltalk",
                intents=tuple(intent.value for intent in understanding.intents),
                confidence=understanding.confidence,
                source=understanding.source,
            )

        if not understanding.fixed_intents or understanding.entity is None:
            return AnswerResponse(
                question=text,
                answer="",
                status="needs_open_qa",
                intents=tuple(intent.value for intent in understanding.intents),
                confidence=understanding.confidence,
                source=understanding.source,
            )

        try:
            result = self._query_service.answer(understanding)
        except AppError as exc:
            logger.warning("固定问答查询失败: %s", type(exc).__name__)
            return AnswerResponse(
                question=text,
                answer="知识服务暂时不可用，请稍后再试。",
                status="degraded",
                intents=tuple(intent.value for intent in understanding.intents),
                entity=understanding.entity.name,
                confidence=understanding.confidence,
                source=understanding.source,
            )

        answer = self._formatter.format(result)
        status = "ok" if any(not item.is_empty for item in result.results) else "empty"
        return AnswerResponse(
            question=text,
            answer=answer,
            status=status,
            intents=tuple(intent.value for intent in understanding.intents),
            entity=understanding.entity.name,
            confidence=understanding.confidence,
            source=understanding.source,
        )
