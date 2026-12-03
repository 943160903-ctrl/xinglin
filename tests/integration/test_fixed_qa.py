import pytest

from contexts.medical_qa.application.use_cases.answer_fixed_question import (
    AnswerFixedQuestionUseCase,
)
from contexts.medical_qa.domain.intents import EntityType, Intent
from contexts.medical_qa.domain.models import (
    QuestionUnderstanding,
    ResolvedEntity,
)
from contexts.medical_qa.domain.services.answer_formatter import FixedAnswerFormatter
from contexts.medical_qa.domain.services.entity_resolver import (
    ALL_ENTITY_TYPES,
    EntityResolver,
)
from contexts.medical_qa.domain.services.fixed_query_service import (
    FixedQuestionAnswerService,
)
from contexts.medical_qa.domain.services.intent_classifier import (
    HybridIntentClassifier,
    LLMIntentClassifier,
    RuleBasedIntentClassifier,
)
from contexts.medical_qa.infrastructure.deepseek_llm import DeepSeekLLM
from contexts.medical_qa.infrastructure.neo4j_repository import Neo4jKnowledgeRepository
from shared.config import Settings
from shared.errors import KnowledgeQueryError

pytestmark = pytest.mark.integration


class BrokenGraph:
    def read(self, cypher, parameters=None, *, timeout=None):
        raise KnowledgeQueryError("down")

    def healthcheck(self) -> bool:
        return False

    def close(self) -> None:
        pass


@pytest.fixture(scope="module")
def repo() -> Neo4jKnowledgeRepository:
    instance = Neo4jKnowledgeRepository()
    if not instance.healthcheck():
        instance.close()
        pytest.skip("Neo4j 不可用")
    yield instance
    instance.close()


@pytest.fixture(scope="module")
def resolver(repo: Neo4jKnowledgeRepository) -> EntityResolver:
    instance = EntityResolver(repo)
    instance.warmup(ALL_ENTITY_TYPES)
    return instance


@pytest.fixture(scope="module")
def use_case(
    resolver: EntityResolver,
    repo: Neo4jKnowledgeRepository,
) -> AnswerFixedQuestionUseCase:
    return AnswerFixedQuestionUseCase(
        RuleBasedIntentClassifier(resolver),
        FixedQuestionAnswerService(repo),
        FixedAnswerFormatter(),
    )


@pytest.mark.parametrize(
    ("question", "intent", "entity_type", "entity_name", "expected_text"),
    [
        ("感冒有什么症状", Intent.DISEASE_SYMPTOM, EntityType.DISEASE, "感冒", "发烧"),
        ("咳嗽可能是什么疾病", Intent.SYMPTOM_DISEASE, EntityType.SYMPTOM, "咳嗽", "哮喘"),
        ("感冒的病因是什么", Intent.DISEASE_CAUSE, EntityType.DISEASE, "感冒", "病毒"),
        ("感冒如何预防", Intent.DISEASE_PREVENTION, EntityType.DISEASE, "感冒", "预防措施"),
        ("感冒治疗周期多久", Intent.DISEASE_TREATMENT_PERIOD, EntityType.DISEASE, "感冒", "7-14天"),
        ("高血压怎么治疗", Intent.DISEASE_TREATMENT, EntityType.DISEASE, "高血压", "药物治疗"),
        ("感冒能治好吗", Intent.DISEASE_CURE_INFO, EntityType.DISEASE, "感冒", "97%"),
        ("高血压容易发生在哪些人", Intent.DISEASE_SUSCEPTIBLE, EntityType.DISEASE, "高血压", "家族史"),
        ("感冒是什么", Intent.DISEASE_DESCRIPTION, EntityType.DISEASE, "感冒", "普通感冒"),
        ("感冒的并发症有哪些", Intent.DISEASE_COMPLICATION, EntityType.DISEASE, "感冒", "支气管炎"),
        ("感冒不能吃什么", Intent.DISEASE_FORBIDDEN_FOOD, EntityType.DISEASE, "感冒", "咸鱼"),
        ("感冒吃什么好", Intent.DISEASE_RECOMMENDED_FOOD, EntityType.DISEASE, "感冒", "南瓜子仁"),
        (
            "咸鱼与哪些疾病有禁忌关系",
            Intent.FOOD_FORBIDDEN_DISEASE,
            EntityType.FOOD,
            "咸鱼",
            "通常建议限制",
        ),
        (
            "鸡蛋适合哪些疾病",
            Intent.FOOD_RECOMMENDED_DISEASE,
            EntityType.FOOD,
            "鸡蛋",
            "通常被推荐",
        ),
        ("感冒吃什么药", Intent.DISEASE_DRUG, EntityType.DISEASE, "感冒", "依托红霉素片"),
        (
            "穿心莲片主要治疗什么疾病",
            Intent.DRUG_DISEASE,
            EntityType.DRUG,
            "穿心莲片",
            "常用于以下疾病",
        ),
        ("感冒需要做什么检查", Intent.DISEASE_CHECK, EntityType.DISEASE, "感冒", "血常规"),
        (
            "血常规能查出什么病",
            Intent.CHECK_DISEASE,
            EntityType.CHECK,
            "血常规",
            "可能涉及以下疾病",
        ),
        (
            "感冒挂什么科",
            Intent.DISEASE_DEPARTMENT,
            EntityType.DISEASE,
            "感冒",
            "呼吸内科",
        ),
        (
            "心内科看什么疾病",
            Intent.DEPARTMENT_DISEASE,
            EntityType.DEPARTMENT,
            "心内科",
            "X综合征",
        ),
    ],
)
def test_eighteen_fixed_questions_end_to_end(
    use_case: AnswerFixedQuestionUseCase,
    question: str,
    intent: Intent,
    entity_type: EntityType,
    entity_name: str,
    expected_text: str,
) -> None:
    response = use_case.execute(question)

    assert response.status == "ok"
    assert response.intents[0] == intent.value
    assert response.entity == entity_name
    assert expected_text in response.answer
    assert "Traceback" not in response.answer


def test_multi_intent_question_answers_both(
    use_case: AnswerFixedQuestionUseCase,
) -> None:
    response = use_case.execute("高血压怎么治疗、如何预防")

    assert response.status == "ok"
    assert Intent.DISEASE_TREATMENT.value in response.intents
    assert Intent.DISEASE_PREVENTION.value in response.intents
    assert "【治疗方式】" in response.answer
    assert "【疾病预防】" in response.answer


def test_greeting_is_smalltalk(use_case: AnswerFixedQuestionUseCase) -> None:
    response = use_case.execute("你好")

    assert response.status == "smalltalk"
    assert "杏林大健康" in response.answer


def test_open_question_is_left_for_agent(
    use_case: AnswerFixedQuestionUseCase,
) -> None:
    response = use_case.execute("最近总感觉身体不舒服")

    assert response.status == "needs_open_qa"
    assert response.answer == ""


def test_empty_question_is_invalid(use_case: AnswerFixedQuestionUseCase) -> None:
    response = use_case.execute("   ")

    assert response.status == "invalid"
    assert "请输入" in response.answer


def test_graph_failure_degrades_without_internal_details(resolver: EntityResolver) -> None:
    entity = ResolvedEntity("感冒", EntityType.DISEASE, "感冒")
    understanding = QuestionUnderstanding(
        "感冒有什么症状", (Intent.DISEASE_SYMPTOM,), entity, 0.9
    )

    class FixedClassifier:
        def classify(self, question: str) -> QuestionUnderstanding:
            return understanding

    use_case = AnswerFixedQuestionUseCase(
        FixedClassifier(),  # type: ignore[arg-type]
        FixedQuestionAnswerService(BrokenGraph()),  # type: ignore[arg-type]
        FixedAnswerFormatter(),
    )

    response = use_case.execute("感冒有什么症状")

    assert response.status == "degraded"
    assert "暂时不可用" in response.answer
    assert "Traceback" not in response.answer
    assert "neo4j" not in response.answer.lower()


@pytest.fixture(scope="module")
def live_hybrid(resolver: EntityResolver) -> HybridIntentClassifier:
    settings = Settings()
    if not settings.llm_configured:
        pytest.skip("DEEPSEEK_API_KEY 未配置")
    rule = RuleBasedIntentClassifier(resolver)
    llm = LLMIntentClassifier(DeepSeekLLM(settings=settings), resolver)
    return HybridIntentClassifier(rule, llm)


def test_live_llm_handles_paraphrase(
    live_hybrid: HybridIntentClassifier,
    resolver: EntityResolver,
) -> None:
    result = live_hybrid.classify("高血压平时要怎么防范？")

    assert result.source == "llm"
    assert result.primary_intent is Intent.DISEASE_PREVENTION
    assert result.entity is not None
    assert result.entity.name == "高血压"
