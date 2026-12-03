import pytest

from contexts.medical_qa.domain.intents import EntityType, Intent
from contexts.medical_qa.domain.services.entity_resolver import EntityResolver
from contexts.medical_qa.domain.services.intent_classifier import (
    RuleBasedIntentClassifier,
)

NAMES = {
    EntityType.DISEASE: ["感冒", "高血压", "咳嗽", "头痛"],
    EntityType.SYMPTOM: ["咳嗽", "发热", "乏力", "头痛"],
    EntityType.DRUG: ["阿莫西林胶囊", "穿心莲片"],
    EntityType.FOOD: ["苹果", "咸鱼", "鸡蛋"],
    EntityType.CHECK: ["血常规", "血压"],
    EntityType.DEPARTMENT: ["呼吸内科", "心内科"],
}


@pytest.fixture()
def classifier() -> RuleBasedIntentClassifier:
    return RuleBasedIntentClassifier(EntityResolver(names=NAMES))


@pytest.mark.parametrize(
    ("question", "entity_type", "entity_name", "expected"),
    [
        ("感冒有什么症状", EntityType.DISEASE, "感冒", Intent.DISEASE_SYMPTOM),
        ("咳嗽可能是什么疾病", EntityType.SYMPTOM, "咳嗽", Intent.SYMPTOM_DISEASE),
        ("感冒的病因是什么", EntityType.DISEASE, "感冒", Intent.DISEASE_CAUSE),
        ("高血压如何预防", EntityType.DISEASE, "高血压", Intent.DISEASE_PREVENTION),
        ("感冒治疗周期多久", EntityType.DISEASE, "感冒", Intent.DISEASE_TREATMENT_PERIOD),
        ("高血压怎么治疗", EntityType.DISEASE, "高血压", Intent.DISEASE_TREATMENT),
        ("感冒能治好吗", EntityType.DISEASE, "感冒", Intent.DISEASE_CURE_INFO),
        ("高血压容易发生在哪些人", EntityType.DISEASE, "高血压", Intent.DISEASE_SUSCEPTIBLE),
        ("感冒是什么", EntityType.DISEASE, "感冒", Intent.DISEASE_DESCRIPTION),
        ("感冒的并发症有哪些", EntityType.DISEASE, "感冒", Intent.DISEASE_COMPLICATION),
        ("感冒不能吃什么", EntityType.DISEASE, "感冒", Intent.DISEASE_FORBIDDEN_FOOD),
        ("感冒吃什么好", EntityType.DISEASE, "感冒", Intent.DISEASE_RECOMMENDED_FOOD),
        (
            "咸鱼与哪些疾病有禁忌关系",
            EntityType.FOOD,
            "咸鱼",
            Intent.FOOD_FORBIDDEN_DISEASE,
        ),
        (
            "鸡蛋适合哪些疾病",
            EntityType.FOOD,
            "鸡蛋",
            Intent.FOOD_RECOMMENDED_DISEASE,
        ),
        ("感冒吃什么药", EntityType.DISEASE, "感冒", Intent.DISEASE_DRUG),
        (
            "阿莫西林胶囊主要治疗什么疾病",
            EntityType.DRUG,
            "阿莫西林胶囊",
            Intent.DRUG_DISEASE,
        ),
        ("感冒需要做什么检查", EntityType.DISEASE, "感冒", Intent.DISEASE_CHECK),
        ("血常规能查出什么病", EntityType.CHECK, "血常规", Intent.CHECK_DISEASE),
        ("感冒挂什么科", EntityType.DISEASE, "感冒", Intent.DISEASE_DEPARTMENT),
        (
            "心内科看什么疾病",
            EntityType.DEPARTMENT,
            "心内科",
            Intent.DEPARTMENT_DISEASE,
        ),
    ],
)
def test_eighteen_fixed_intents(
    classifier: RuleBasedIntentClassifier,
    question: str,
    entity_type: EntityType,
    entity_name: str,
    expected: Intent,
) -> None:
    result = classifier.classify(question)

    assert result.primary_intent is expected
    assert result.entity is not None
    assert result.entity.entity_type is entity_type
    assert result.entity.name == entity_name
    assert result.confidence >= 0.85


def test_check_mention_without_check_intent_is_open_question(
    classifier: RuleBasedIntentClassifier,
) -> None:
    result = classifier.classify("长期睡眠不好会影响血压吗")

    assert result.primary_intent is Intent.OPEN_QUESTION
    assert result.entity is None


def test_bare_department_defaults_to_department_disease(
    classifier: RuleBasedIntentClassifier,
) -> None:
    result = classifier.classify("心内科")

    assert result.primary_intent is Intent.DEPARTMENT_DISEASE
    assert result.entity is not None
    assert result.entity.entity_type is EntityType.DEPARTMENT


def test_bare_check_defaults_to_check_disease(
    classifier: RuleBasedIntentClassifier,
) -> None:
    result = classifier.classify("血常规")

    assert result.primary_intent is Intent.CHECK_DISEASE
    assert result.entity is not None
    assert result.entity.entity_type is EntityType.CHECK


def test_bare_symptom_defaults_to_symptom_disease(
    classifier: RuleBasedIntentClassifier,
) -> None:
    result = classifier.classify("咳嗽")

    assert result.primary_intent is Intent.SYMPTOM_DISEASE
    assert result.entity is not None
    assert result.entity.entity_type is EntityType.SYMPTOM


def test_bare_disease_defaults_to_description(
    classifier: RuleBasedIntentClassifier,
) -> None:
    result = classifier.classify("感冒")

    assert result.primary_intent is Intent.DISEASE_DESCRIPTION
    assert result.entity is not None
    assert result.entity.entity_type is EntityType.DISEASE


def test_multi_intent_question_keeps_both(
    classifier: RuleBasedIntentClassifier,
) -> None:
    result = classifier.classify("高血压怎么治疗、如何预防")

    assert Intent.DISEASE_TREATMENT in result.intents
    assert Intent.DISEASE_PREVENTION in result.intents


def test_drug_question_is_not_misread_as_food(
    classifier: RuleBasedIntentClassifier,
) -> None:
    result = classifier.classify("感冒不能吃什么药")

    assert result.primary_intent is Intent.DISEASE_DRUG
    assert Intent.DISEASE_FORBIDDEN_FOOD not in result.intents


def test_description_is_dropped_when_specific_intent_matches(
    classifier: RuleBasedIntentClassifier,
) -> None:
    result = classifier.classify("感冒的病因是什么")

    assert Intent.DISEASE_DESCRIPTION not in result.intents


def test_smalltalk(classifier: RuleBasedIntentClassifier) -> None:
    result = classifier.classify("你好")

    assert result.primary_intent is Intent.SMALLTALK
    assert result.entity is None
    assert result.confidence >= 0.9


def test_unknown_question_is_open(classifier: RuleBasedIntentClassifier) -> None:
    result = classifier.classify("最近总感觉身体不舒服")

    assert result.primary_intent is Intent.OPEN_QUESTION
    assert result.entity is None
