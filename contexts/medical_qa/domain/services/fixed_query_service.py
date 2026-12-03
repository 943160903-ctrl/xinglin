"""执行 18 类固定问答的图谱查询。"""

from __future__ import annotations

from typing import Any

from contexts.medical_qa.domain.intents import INTENT_ENTITY_TYPE, Intent
from contexts.medical_qa.domain.models import (
    FixedQuestionResult,
    IntentResult,
    QuestionUnderstanding,
)
from contexts.medical_qa.domain.ports import KnowledgeGraphPort
from contexts.medical_qa.domain.services.cypher_guard import validate_read_only_cypher
from contexts.medical_qa.domain.services.cypher_templates import build_fixed_query


class FixedQuestionAnswerService:
    def __init__(self, graph: KnowledgeGraphPort, *, limit: int = 30) -> None:
        self._graph = graph
        self._limit = limit

    def answer(self, understanding: QuestionUnderstanding) -> FixedQuestionResult:
        entity = understanding.entity
        if entity is None:
            return FixedQuestionResult(
                question=understanding.question,
                understanding=understanding,
                results=(),
            )

        results: list[IntentResult] = []
        for intent in understanding.fixed_intents:
            if INTENT_ENTITY_TYPE[intent] != entity.entity_type:
                continue
            built = build_fixed_query(intent, entity.name, limit=self._limit)
            safe_cypher = validate_read_only_cypher(built.cypher)
            rows = self._graph.read(safe_cypher, built.parameters)
            values = _normalise_values(rows, built.shape)
            results.append(
                IntentResult(
                    intent=intent,
                    entity=entity,
                    values=values,
                    attribute=intent.value if built.shape == "value" else None,
                )
            )

        return FixedQuestionResult(
            question=understanding.question,
            understanding=understanding,
            results=tuple(results),
        )


def _normalise_values(rows: list[dict[str, Any]], shape: str) -> tuple[str, ...]:
    collected: list[str] = []
    for row in rows:
        raw = row.get("item") if shape == "list" else row.get("value")
        if raw is None:
            continue
        if isinstance(raw, (list, tuple, set)):
            for value in raw:
                _append(collected, value)
        else:
            _append(collected, raw)
    return tuple(dict.fromkeys(collected))


def _append(collected: list[str], value: Any) -> None:
    if value is None:
        return
    text = str(value).strip()
    if text:
        collected.append(text)
