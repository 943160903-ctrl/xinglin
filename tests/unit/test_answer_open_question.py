import pytest

from contexts.medical_qa.application.use_cases.answer_open_question import (
    AnswerOpenQuestionUseCase,
)
from contexts.medical_qa.domain.models import DocumentChunk, RetrievedDocument
from contexts.medical_qa.domain.services.evidence_checker import LlmEvidenceChecker
from contexts.medical_qa.domain.services.rag_prompt import RagPromptBuilder
from shared.errors import UpstreamUnavailableError, VectorStoreError


def _hit(
    text: str = "高血压患者应限制食盐摄入，每日食盐量不宜过高。",
    *,
    source: str = "高血压指南.pdf",
    page: int = 3,
    score: float = 0.82,
    chunk_id: str = "c1",
) -> RetrievedDocument:
    return RetrievedDocument(
        chunk=DocumentChunk(chunk_id, text, source, page),
        score=score,
    )


class FakeEmbeddings:
    dimension = 2

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [1.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FakeIndex:
    def __init__(self, results=None, error: Exception | None = None) -> None:
        self.results = list(results or [])
        self.error = error
        self.calls: list[int] = []

    def search(self, query_embedding, *, limit=5, filter_expression=None):
        self.calls.append(limit)
        if self.error:
            raise self.error
        return self.results[:limit]

    def add(self, chunks, embeddings):
        return len(chunks)

    def count(self):
        return len(self.results)

    def healthcheck(self):
        return True

    def reset(self):
        pass

    def close(self):
        pass


class FakeLLM:
    def __init__(
        self,
        answer: str = "高血压患者应限制食盐摄入[1]。",
        check_json: str = '{"supported": true, "unsupported_claims": []}',
        generation_error: Exception | None = None,
        check_error: Exception | None = None,
    ) -> None:
        self.answer = answer
        self.check_json = check_json
        self.generation_error = generation_error
        self.check_error = check_error
        self.calls: list[dict] = []

    def generate(self, system_prompt, user_prompt, *, temperature=0.2, json_mode=False):
        self.calls.append(
            {
                "system": system_prompt,
                "user": user_prompt,
                "json_mode": json_mode,
            }
        )
        if json_mode:
            if self.check_error:
                raise self.check_error
            return self.check_json
        if self.generation_error:
            raise self.generation_error
        return self.answer

    def healthcheck(self) -> bool:
        return True


def _use_case(index, llm, *, min_score: float = 0.3, top_k: int = 5):
    return AnswerOpenQuestionUseCase(
        embeddings=FakeEmbeddings(),
        index=index,
        llm=llm,
        prompt_builder=RagPromptBuilder(),
        evidence_checker=LlmEvidenceChecker(llm),
        top_k=top_k,
        min_score=min_score,
    )


def test_grounded_answer_returns_citations() -> None:
    llm = FakeLLM(check_json='{"supported": true, "unsupported_claims": []}')

    response = _use_case(FakeIndex([_hit()]), llm).execute(
        "高血压患者的饮食要注意什么？"
    )

    assert response.status == "ok"
    assert response.source == "rag"
    assert response.evidence_status == "supported"
    assert response.answer.startswith("高血压患者应限制食盐")
    assert len(response.citations) == 1
    assert response.citations[0].source == "高血压指南.pdf"
    assert response.citations[0].page == 3
    generation = llm.calls[0]
    assert generation["json_mode"] is False
    assert "高血压指南.pdf" in generation["user"]
    assert "高血压患者的饮食要注意什么？" in generation["user"]


def test_graph_context_can_answer_without_documents() -> None:
    llm = FakeLLM(answer="根据知识图谱，乏力常与慢性疲劳综合征相关。")

    response = _use_case(FakeIndex([]), llm).execute(
        "最近总是很累",
        graph_context="知识图谱查询结果：乏力 → 慢性疲劳综合征",
    )

    assert response.status == "ok"
    assert response.evidence_status == "unchecked"
    assert response.citations == ()
    assert "知识图谱" in response.answer
    assert "乏力" in llm.calls[0]["user"]
    assert len(llm.calls) == 1


def test_graph_only_generation_failure_returns_graph_context() -> None:
    llm = FakeLLM(generation_error=UpstreamUnavailableError("down"))

    response = _use_case(FakeIndex([]), llm).execute(
        "最近总是很累",
        graph_context="知识图谱查询结果：乏力 → 慢性疲劳综合征",
    )

    assert response.status == "degraded"
    assert "知识图谱" in response.answer
    assert "慢性疲劳综合征" in response.answer


def test_no_relevant_documents_returns_insufficient() -> None:
    llm = FakeLLM()

    response = _use_case(FakeIndex([]), llm).execute("今天天气怎么样？")

    assert response.status == "insufficient"
    assert "不足以回答" in response.answer
    assert response.citations == ()
    assert llm.calls == []


def test_low_score_documents_are_filtered() -> None:
    llm = FakeLLM()

    response = _use_case(FakeIndex([_hit(score=0.1)]), llm).execute("无关问题")

    assert response.status == "insufficient"
    assert llm.calls == []


def test_only_sources_referenced_by_answer_are_returned() -> None:
    llm = FakeLLM(answer="可参考第二条资料[2]。")
    index = FakeIndex(
        [
            _hit(chunk_id="c1", source="资料一.pdf"),
            _hit(chunk_id="c2", source="资料二.pdf"),
        ]
    )

    response = _use_case(index, llm).execute("问题")

    assert [citation.source for citation in response.citations] == ["资料二.pdf"]


def test_unsupported_claims_append_notice() -> None:
    llm = FakeLLM(
        answer="每天喝八杯水即可[1]。",
        check_json='{"supported": false, "unsupported_claims": ["每天喝八杯水"]}',
    )

    response = _use_case(FakeIndex([_hit()]), llm).execute("怎么喝水？")

    assert response.status == "partial"
    assert response.evidence_status == "unsupported"
    assert "未能从现有资料中得到直接支持" in response.answer


def test_evidence_check_failure_keeps_answer_but_marks_unchecked() -> None:
    llm = FakeLLM(check_error=UpstreamUnavailableError("down"))

    response = _use_case(FakeIndex([_hit()]), llm).execute("高血压饮食")

    assert response.status == "ok"
    assert response.evidence_status == "unchecked"
    assert response.answer == "高血压患者应限制食盐摄入[1]。"


def test_generation_failure_returns_extractive_fallback() -> None:
    llm = FakeLLM(generation_error=UpstreamUnavailableError("down"))
    index = FakeIndex([_hit(), _hit(text="减少油腻食物。", chunk_id="c2", page=4)])

    response = _use_case(index, llm).execute("高血压饮食")

    assert response.status == "degraded"
    assert response.evidence_status == "not_checked"
    assert "资料摘录" in response.answer
    assert response.citations[0].source == "高血压指南.pdf"
    assert len(llm.calls) == 1
    assert llm.calls[0]["json_mode"] is False


def test_retrieval_failure_returns_degraded() -> None:
    response = _use_case(
        FakeIndex(error=VectorStoreError("down")), FakeLLM()
    ).execute("高血压饮食")

    assert response.status == "degraded"
    assert "检索暂时不可用" in response.answer
    assert response.citations == ()


def test_empty_question_is_invalid() -> None:
    llm = FakeLLM()

    response = _use_case(FakeIndex([_hit()]), llm).execute("   ")

    assert response.status == "invalid"
    assert llm.calls == []


def test_constructor_validates_options() -> None:
    llm = FakeLLM()
    with pytest.raises(ValueError):
        _use_case(FakeIndex([]), llm, top_k=0)
    with pytest.raises(ValueError):
        _use_case(FakeIndex([]), llm, min_score=2.0)
