from fastapi.testclient import TestClient

from contexts.medical_qa.application.dto import AnswerResponse, SourceCitation
from interfaces.http.main import create_app
from shared.errors import UpstreamUnavailableError


class FakeContainer:
    def __init__(self, response: AnswerResponse | None = None, error: Exception | None = None) -> None:
        self.response = response or AnswerResponse(
            question="问题",
            answer="回答内容",
            status="ok",
            intents=("disease_symptom",),
            entity="高血压",
            confidence=0.9,
            source="hybrid",
            citations=(SourceCitation("指南.pdf", 3, "c1"),),
            evidence_status="supported",
        )
        self.error = error
        self.calls: list[tuple[str, bool]] = []
        self.cached = False

    def answer(self, question, *, use_cache=True):
        self.calls.append((question, use_cache))
        if self.error:
            raise self.error
        return self.response, self.cached

    def health_checks(self):
        return {"app": "ok", "knowledge_graph": "ok", "vector_store": "ok", "llm": "ok"}

    def close(self):
        pass


def _client(container: FakeContainer, *, raise_server_exceptions: bool = True) -> TestClient:
    app = create_app(lambda settings: container)
    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


def test_chat_returns_answer_and_citations() -> None:
    container = FakeContainer()

    with _client(container) as client:
        response = client.post("/v1/chat", json={"question": "高血压有什么症状"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "回答内容"
    assert body["status"] == "ok"
    assert body["entity"] == "高血压"
    assert body["source"] == "hybrid"
    assert body["citations"] == [
        {"source": "指南.pdf", "page": 3, "chunk_id": "c1"}
    ]
    assert body["evidence_status"] == "supported"
    assert body["cached"] is False
    assert container.calls == [("高血压有什么症状", True)]


def test_chat_passes_use_cache_flag() -> None:
    container = FakeContainer()

    with _client(container) as client:
        client.post("/v1/chat", json={"question": "问题", "use_cache": False})

    assert container.calls == [("问题", False)]


def test_chat_reports_cached_response() -> None:
    container = FakeContainer()
    container.cached = True

    with _client(container) as client:
        body = client.post("/v1/chat", json={"question": "问题"}).json()

    assert body["cached"] is True


def test_blank_question_is_rejected_with_friendly_error() -> None:
    container = FakeContainer()

    with _client(container) as client:
        response = client.post("/v1/chat", json={"question": "   "})

    assert response.status_code == 422
    assert response.json() == {
        "error": {
            "code": "invalid_request",
            "message": "问题内容不合法，请检查后重试。",
        }
    }
    assert container.calls == []


def test_too_long_question_is_rejected() -> None:
    with _client(FakeContainer()) as client:
        response = client.post("/v1/chat", json={"question": "问" * 1001})

    assert response.status_code == 422


def test_upstream_error_returns_friendly_message() -> None:
    container = FakeContainer(error=UpstreamUnavailableError("internal detail"))

    with _client(container) as client:
        response = client.post("/v1/chat", json={"question": "问题"})

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "upstream_unavailable"
    assert "internal detail" not in response.text


def test_unexpected_error_is_hidden() -> None:
    container = FakeContainer(error=RuntimeError("secret stack detail"))

    with _client(container, raise_server_exceptions=False) as client:
        response = client.post("/v1/chat", json={"question": "问题"})

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "secret stack detail" not in response.text
    assert "RuntimeError" not in response.text
