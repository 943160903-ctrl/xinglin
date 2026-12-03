from fastapi.testclient import TestClient

from interfaces.http.main import create_app


class FakeContainer:
    def __init__(self, checks: dict[str, str] | None = None) -> None:
        self.checks = checks or {
            "app": "ok",
            "knowledge_graph": "ok",
            "vector_store": "ok",
            "llm": "ok",
            "embedding": "lazy",
        }

    def health_checks(self) -> dict[str, str]:
        return self.checks

    def answer(self, question: str, *, use_cache: bool = True):
        raise AssertionError("health 测试不应调用问答")

    def close(self) -> None:
        pass


def _client(checks: dict[str, str] | None = None) -> TestClient:
    app = create_app(lambda settings: FakeContainer(checks))
    return TestClient(app)


def test_health_reports_dependency_status() -> None:
    with _client() as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == "0.1.0"
    assert body["environment"] == "dev"
    assert body["checks"]["app"] == "ok"
    assert body["checks"]["knowledge_graph"] == "ok"
    assert body["checks"]["vector_store"] == "ok"


def test_health_is_degraded_when_dependency_fails() -> None:
    with _client({"app": "ok", "knowledge_graph": "error", "vector_store": "ok", "llm": "ok"}) as client:
        body = client.get("/health").json()

    assert body["status"] == "degraded"


def test_health_hides_configuration_details() -> None:
    with _client() as client:
        body = client.get("/health").json()

    serialized = str(body).lower()
    assert "neo4j" not in serialized
    assert "deepseek" not in serialized
    assert "bolt://" not in serialized
    assert "12345678" not in serialized
