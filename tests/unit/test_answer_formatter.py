from contexts.medical_qa.domain.intents import EntityType, Intent
from contexts.medical_qa.domain.models import (
    FixedQuestionResult,
    IntentResult,
    QuestionUnderstanding,
    ResolvedEntity,
)
from contexts.medical_qa.domain.services.answer_formatter import FixedAnswerFormatter


def _result(
    intent: Intent,
    values: tuple[str, ...],
    *,
    entity_type: EntityType = EntityType.DISEASE,
    entity_name: str = "感冒",
    attribute: str | None = None,
) -> FixedQuestionResult:
    entity = ResolvedEntity(entity_name, entity_type, entity_name)
    understanding = QuestionUnderstanding("q", (intent,), entity, 0.9)
    return FixedQuestionResult(
        question="q",
        understanding=understanding,
        results=(IntentResult(intent, entity, values, attribute),),
    )


def test_list_answer_is_formatted() -> None:
    text = FixedAnswerFormatter().format(
        _result(Intent.DISEASE_SYMPTOM, ("咳嗽", "流涕"))
    )

    assert "感冒的常见症状包括" in text
    assert "咳嗽、流涕" in text


def test_empty_answer_is_explicit() -> None:
    text = FixedAnswerFormatter().format(_result(Intent.DISEASE_CAUSE, ()))

    assert "暂未找到" in text
    assert "感冒" in text


def test_drug_answer_includes_disclaimer() -> None:
    text = FixedAnswerFormatter().format(
        _result(Intent.DISEASE_DRUG, ("穿心莲片",))
    )

    assert "遵医嘱" in text
    assert "不构成诊断或处方" in text


def test_long_list_is_truncated_with_count() -> None:
    values = tuple(f"项目{i}" for i in range(12))
    text = FixedAnswerFormatter().format(_result(Intent.DISEASE_CHECK, values))

    assert "项目0" in text
    assert "项目11" not in text
    assert "等 12 项" in text


def test_multi_intent_sections_are_labelled() -> None:
    entity = ResolvedEntity("高血压", EntityType.DISEASE, "高血压")
    understanding = QuestionUnderstanding(
        "q",
        (Intent.DISEASE_PREVENTION, Intent.DISEASE_TREATMENT),
        entity,
        0.9,
    )
    result = FixedQuestionResult(
        question="q",
        understanding=understanding,
        results=(
            IntentResult(Intent.DISEASE_PREVENTION, entity, ("低盐饮食",)),
            IntentResult(Intent.DISEASE_TREATMENT, entity, ("药物治疗",)),
        ),
    )

    text = FixedAnswerFormatter().format(result)

    assert "【疾病预防】" in text
    assert "【治疗方式】" in text
    assert "不构成诊断或处方" in text


def test_attribute_text_is_compacted() -> None:
    text = FixedAnswerFormatter().format(
        _result(Intent.DISEASE_CAUSE, ("第一行\n第二行",))
    )

    assert "第一行 第二行" in text
