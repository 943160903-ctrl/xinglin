import json

from contexts.medical_qa.domain.intents import EntityType, Intent
from contexts.medical_qa.domain.services.entity_resolver import EntityResolver
from contexts.medical_qa.domain.services.intent_classifier import (
    HybridIntentClassifier,
    LLMIntentClassifier,
    RuleBasedIntentClassifier,
)
from shared.errors import UpstreamUnavailableError

NAMES = {
    EntityType.DISEASE: ["感冒", "高血压"],
    EntityType.SYMPTOM: ["咳嗽", "乏力"],
    EntityType.DRUG: ["阿莫西林胶囊", "穿心莲片"],
    EntityType.FOOD: ["苹果"],
    EntityType.CHECK: ["血常规"],
}


class FakeLLM:
    def __init__(self, output: str = "", error: Exception | None = None) -> None:
        self.output = output
        self.error = error
        self.calls = 0
        self.last_json_mode = False

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        self.calls += 1
        self.last_json_mode = json_mode
        if self.error is not None:
            raise self.error
        return self.output

    def healthcheck(self) -> bool:
        return True


def _resolver() -> EntityResolver:
    return EntityResolver(names=NAMES)


def test_valid_json_is_parsed_and_entity_resolved() -> None:
    llm = FakeLLM(
        json.dumps(
            {
                "intents": ["disease_symptom"],
                "entity": {"name": "感冒", "type": "Disease"},
                "confidence": 0.93,
            },
            ensure_ascii=False,
        )
    )
    classifier = LLMIntentClassifier(llm, _resolver())

    result = classifier.classify("感冒都有哪些身体不适")

    assert result is not None
    assert result.primary_intent is Intent.DISEASE_SYMPTOM
    assert result.entity is not None
    assert result.entity.name == "感冒"
    assert result.source == "llm"
    assert llm.last_json_mode is True


def test_fenced_json_is_accepted() -> None:
    llm = FakeLLM(
        "```json\n"
        '{"intents": ["disease_prevention"], '
        '"entity": {"name": "高血压", "type": "Disease"}, "confidence": 0.9}\n'
        "```"
    )
    classifier = LLMIntentClassifier(llm, _resolver())

    result = classifier.classify("高血压平时要怎么防范")

    assert result is not None
    assert result.primary_intent is Intent.DISEASE_PREVENTION


def test_drug_alias_is_resolved() -> None:
    llm = FakeLLM(
        json.dumps(
            {
                "intents": ["drug_disease"],
                "entity": {"name": "阿莫西林", "type": "Drug"},
                "confidence": 0.9,
            },
            ensure_ascii=False,
        )
    )
    classifier = LLMIntentClassifier(llm, _resolver())

    result = classifier.classify("阿莫西林是用来治啥病的")

    assert result is not None
    assert result.entity is not None
    assert result.entity.name == "阿莫西林胶囊"


def test_invalid_json_returns_none() -> None:
    classifier = LLMIntentClassifier(FakeLLM("我觉得这是感冒"), _resolver())

    assert classifier.classify("感冒") is None


def test_llm_failure_returns_none() -> None:
    classifier = LLMIntentClassifier(
        FakeLLM(error=UpstreamUnavailableError("down")), _resolver()
    )

    assert classifier.classify("感冒") is None


def test_incompatible_intent_entity_is_dropped() -> None:
    llm = FakeLLM(
        json.dumps(
            {
                "intents": ["disease_symptom"],
                "entity": {"name": "咳嗽", "type": "Symptom"},
                "confidence": 0.9,
            },
            ensure_ascii=False,
        )
    )
    classifier = LLMIntentClassifier(llm, _resolver())

    assert classifier.classify("咳嗽有哪些表现") is None


def test_open_question_without_entity_is_kept() -> None:
    llm = FakeLLM(
        json.dumps(
            {"intents": ["open_question"], "entity": None, "confidence": 0.8},
            ensure_ascii=False,
        )
    )
    classifier = LLMIntentClassifier(llm, _resolver())

    result = classifier.classify("我最近总是没精神")

    assert result is not None
    assert result.primary_intent is Intent.OPEN_QUESTION
    assert result.entity is None


def test_hybrid_skips_llm_for_high_confidence_rules() -> None:
    resolver = _resolver()
    llm = FakeLLM(
        json.dumps(
            {
                "intents": ["disease_prevention"],
                "entity": {"name": "感冒", "type": "Disease"},
                "confidence": 0.9,
            },
            ensure_ascii=False,
        )
    )
    hybrid = HybridIntentClassifier(
        RuleBasedIntentClassifier(resolver),
        LLMIntentClassifier(llm, resolver),
    )

    result = hybrid.classify("感冒有什么症状")

    assert result.primary_intent is Intent.DISEASE_SYMPTOM
    assert result.source == "rule"
    assert llm.calls == 0


def test_hybrid_uses_llm_for_low_confidence_rules() -> None:
    resolver = _resolver()
    llm = FakeLLM(
        json.dumps(
            {
                "intents": ["disease_description"],
                "entity": {"name": "感冒", "type": "Disease"},
                "confidence": 0.9,
            },
            ensure_ascii=False,
        )
    )
    hybrid = HybridIntentClassifier(
        RuleBasedIntentClassifier(resolver),
        LLMIntentClassifier(llm, resolver),
    )

    result = hybrid.classify("感冒")

    assert result.source == "llm"
    assert llm.calls == 1
    assert result.primary_intent is Intent.DISEASE_DESCRIPTION
