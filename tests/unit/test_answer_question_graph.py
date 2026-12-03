from contexts.medical_qa.application.dto import AnswerResponse, SourceCitation
from contexts.medical_qa.application.use_cases.answer_question import (
    AnswerQuestionUseCase,
)
from contexts.medical_qa.domain.intents import EntityType, Intent
from contexts.medical_qa.domain.models import QuestionUnderstanding, ResolvedEntity
from contexts.medical_qa.domain.services.graph_search import (
    GraphHit,
    GraphSearchResult,
)
from contexts.medical_qa.domain.services.nl2cypher import GraphQueryResult


def _understanding(
    intents,
    *,
    entity_type: EntityType | None = None,
    name: str = "高血压",
) -> QuestionUnderstanding:
    entity = ResolvedEntity(name, entity_type, name, 100) if entity_type else None
    return QuestionUnderstanding(
        question="问题",
        intents=tuple(intents),
        entity=entity,
        confidence=0.9,
        source="rule",
    )


class FakeClassifier:
    def __init__(self, understanding: QuestionUnderstanding, error=None) -> None:
        self.understanding = understanding
        self.error = error
        self.questions: list[str] = []

    def classify(self, question: str) -> QuestionUnderstanding:
        self.questions.append(question)
        if self.error:
            raise self.error
        return self.understanding


class FakeFixed:
    def __init__(self, response: AnswerResponse | None = None) -> None:
        self.response = response or AnswerResponse("问题", "固定回答", "ok")
        self.calls: list[QuestionUnderstanding] = []

    def answer(self, understanding, *, question=None) -> AnswerResponse:
        self.calls.append(understanding)
        return self.response


class FakeRag:
    def __init__(self, response: AnswerResponse | None = None) -> None:
        self.response = response or AnswerResponse("问题", "资料回答", "ok")
        self.calls: list[str] = []
        self.graph_contexts: list[str | None] = []

    def execute(self, question: str, *, graph_context=None) -> AnswerResponse:
        self.calls.append(question)
        self.graph_contexts.append(graph_context)
        return self.response


class FakeGraphSearch:
    def __init__(self, result: GraphSearchResult | None = None) -> None:
        self.result = result or GraphSearchResult()
        self.calls: list[str] = []

    def search(self, question: str, *, limit: int = 6) -> GraphSearchResult:
        self.calls.append(question)
        return self.result


class FakeNl2Cypher:
    def __init__(self, rows=()) -> None:
        self.rows = tuple(rows)
        self.calls: list[str] = []

    def query(self, question: str) -> GraphQueryResult:
        self.calls.append(question)
        return GraphQueryResult(question, cypher="MATCH ...", rows=self.rows)


def _use_case(understanding, *, fixed=None, rag=None, graph_search=None, nl2cypher=None):
    classifier = FakeClassifier(understanding)
    fixed = fixed or FakeFixed()
    rag = rag or FakeRag()
    graph_search = graph_search or FakeGraphSearch()
    return (
        AnswerQuestionUseCase(classifier, fixed, rag, graph_search, nl2cypher),
        classifier,
        fixed,
        rag,
        graph_search,
    )


def _graph_hits() -> GraphSearchResult:
    return GraphSearchResult(
        hits=(GraphHit("Symptom", "乏力", 2, ("has_symptom→慢性疲劳综合征",)),),
        keywords=("乏力",),
    )


def test_empty_question_is_invalid_and_skips_graph() -> None:
    case, classifier, _, _, _ = _use_case(_understanding([Intent.OPEN_QUESTION]))

    response = case.execute("  ")

    assert response.status == "invalid"
    assert classifier.questions == []


def test_smalltalk_skips_both_retrievals() -> None:
    fixed = FakeFixed(AnswerResponse("你好", "你好，我是杏林助手。", "smalltalk"))
    case, _, fixed, rag, graph_search = _use_case(
        _understanding([Intent.SMALLTALK]), fixed=fixed
    )

    response = case.execute("你好")

    assert response.status == "smalltalk"
    assert len(fixed.calls) == 1
    assert rag.calls == []
    assert graph_search.calls == []


def test_fixed_question_also_retrieves_documents() -> None:
    fixed = FakeFixed(AnswerResponse("问题", "固定回答", "ok"))
    rag = FakeRag(
        AnswerResponse(
            "问题",
            "资料回答",
            "ok",
            citations=(SourceCitation("指南.pdf", 2, "c1"),),
            evidence_status="supported",
            source="rag",
        )
    )
    case, _, fixed, rag, graph_search = _use_case(
        _understanding([Intent.DISEASE_SYMPTOM], entity_type=EntityType.DISEASE),
        fixed=fixed,
        rag=rag,
    )

    response = case.execute("高血压有什么症状")

    assert response.source == "hybrid"
    assert "固定回答" in response.answer
    assert "资料回答" in response.answer
    assert rag.calls == ["高血压有什么症状"]
    assert graph_search.calls == []
    assert response.citations[0].source == "指南.pdf"


def test_fixed_question_falls_back_to_documents_when_empty() -> None:
    fixed = FakeFixed(AnswerResponse("问题", "知识库暂未找到", "empty"))
    rag = FakeRag(AnswerResponse("问题", "资料里说……", "ok", source="rag"))
    case, _, _, _, _ = _use_case(
        _understanding([Intent.DISEASE_SYMPTOM], entity_type=EntityType.DISEASE),
        fixed=fixed,
        rag=rag,
    )

    response = case.execute("高血压有什么症状")

    assert response.answer == "资料里说……"


def test_open_question_without_entity_searches_graph_and_documents() -> None:
    rag = FakeRag(AnswerResponse("问题", "资料回答", "ok", source="rag"))
    graph_search = FakeGraphSearch(_graph_hits())
    case, _, fixed, rag, graph_search = _use_case(
        _understanding([Intent.OPEN_QUESTION]),
        rag=rag,
        graph_search=graph_search,
    )

    response = case.execute("最近总是很累")

    assert fixed.calls == []
    assert graph_search.calls == ["最近总是很累"]
    assert rag.calls == ["最近总是很累"]
    assert response.source == "hybrid"
    assert response.answer == "资料回答"
    assert rag.graph_contexts[0] is not None
    assert "乏力" in rag.graph_contexts[0]


def test_no_entity_question_uses_llm_generated_graph_query() -> None:
    rag = FakeRag(AnswerResponse("问题", "资料回答", "ok", source="rag"))
    nl2cypher = FakeNl2Cypher(rows=({"name": "乏力", "disease": "慢性疲劳综合征"},))
    case, _, _, _, graph_search = _use_case(
        _understanding([Intent.OPEN_QUESTION]),
        rag=rag,
        graph_search=FakeGraphSearch(),
        nl2cypher=nl2cypher,
    )

    response = case.execute("最近总是很累")

    assert nl2cypher.calls == ["最近总是很累"]
    assert graph_search.calls == []
    assert response.source == "hybrid"
    assert rag.graph_contexts[0] is not None
    assert "慢性疲劳综合征" in rag.graph_contexts[0]


def test_open_question_without_entity_uses_rag_when_graph_empty() -> None:
    rag = FakeRag(AnswerResponse("问题", "资料回答", "ok", source="rag"))
    case, _, _, rag, graph_search = _use_case(
        _understanding([Intent.OPEN_QUESTION]),
        rag=rag,
        graph_search=FakeGraphSearch(),
    )

    response = case.execute("最近总是很累")

    assert graph_search.calls
    assert response.answer == "资料回答"


def test_open_question_with_entity_queries_structured_graph() -> None:
    fixed = FakeFixed(AnswerResponse("问题", "发烧可能对应这些疾病", "ok", entity="发烧"))
    rag = FakeRag(AnswerResponse("问题", "资料里的处理建议", "ok", source="rag"))
    case, _, fixed, rag, graph_search = _use_case(
        _understanding(
            [Intent.OPEN_QUESTION], entity_type=EntityType.SYMPTOM, name="发烧"
        ),
        fixed=fixed,
        rag=rag,
    )

    response = case.execute("发烧了怎么办")

    assert fixed.calls[0].fixed_intents == (Intent.SYMPTOM_DISEASE,)
    assert rag.calls == ["发烧了怎么办"]
    assert graph_search.calls == []
    assert response.source == "hybrid"


def test_graph_results_survive_when_documents_are_insufficient() -> None:
    rag = FakeRag(AnswerResponse("问题", "现有资料不足", "insufficient"))
    graph_search = FakeGraphSearch(_graph_hits())
    case, _, _, _, _ = _use_case(
        _understanding([Intent.OPEN_QUESTION]),
        rag=rag,
        graph_search=graph_search,
    )

    response = case.execute("最近总是很累")

    assert response.status == "partial"
    assert response.source == "graph_search"
    assert "乏力" in response.answer


def test_degraded_rag_is_returned_when_graph_has_no_hits() -> None:
    rag = FakeRag(AnswerResponse("问题", "资料检索暂不可用", "degraded", source="rag"))
    case, _, _, _, _ = _use_case(
        _understanding([Intent.OPEN_QUESTION]),
        rag=rag,
        graph_search=FakeGraphSearch(),
    )

    response = case.execute("问题")

    assert response.status == "degraded"
    assert response.answer == "资料检索暂不可用"


def test_classifier_exception_returns_degraded_instead_of_raising() -> None:
    classifier = FakeClassifier(
        _understanding([Intent.OPEN_QUESTION]), error=RuntimeError("boom")
    )
    case = AnswerQuestionUseCase(
        classifier, FakeFixed(), FakeRag(), FakeGraphSearch()
    )

    response = case.execute("问题")

    assert response.status == "degraded"
    assert "暂时不可用" in response.answer
