"""验收测试：真实 FastAPI 组合根 + Neo4j + 已构建索引 + DeepSeek。

对应 ACC-001 / ACC-002 / ACC-011 / ACC-018 / ACC-024 / ACC-035。
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from interfaces.http.main import create_app
from shared.config import Settings

pytestmark = [pytest.mark.acceptance, pytest.mark.integration, pytest.mark.slow]


@pytest.fixture(scope="module")
def client():
    settings = Settings()
    if not settings.llm_configured:
        pytest.skip("DEEPSEEK_API_KEY 未配置")
    if not Path(settings.embedding_model_path).exists():
        pytest.skip("BGE-M3 模型路径不存在")

    app = create_app()
    with TestClient(app) as test_client:
        container = app.state.container
        if container.document_count() == 0:
            pytest.skip("向量索引为空，请先运行 scripts.build_index")
        yield test_client


def test_acc001_fixed_question_is_answered(client) -> None:
    response = client.post("/v1/chat", json={"question": "感冒有什么症状？"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "症状" in body["answer"]
    assert body["entity"] == "感冒"


def test_acc011_open_question_answers_from_documents(client) -> None:
    response = client.post(
        "/v1/chat",
        json={"question": "长期睡眠不好会影响血压吗？"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] in ("ok", "partial")
    assert body["answer"].strip()
    assert body["citations"]
    assert all(citation["source"] for citation in body["citations"])


def test_acc018_and_019_evidence_status_is_reported(client) -> None:
    body = client.post(
        "/v1/chat",
        json={"question": "长期睡眠不好会影响血压吗？"},
    ).json()

    assert body["evidence_status"] in (
        "supported",
        "unsupported",
        "unchecked",
    )
    if body["evidence_status"] == "unsupported":
        assert "未能从现有资料中得到直接支持" in body["answer"]


def test_acc024_repeated_question_is_served_from_cache(client) -> None:
    first = client.post("/v1/chat", json={"question": "高血压不能吃什么？"}).json()
    second = client.post("/v1/chat", json={"question": "高血压不能吃什么？"}).json()

    assert first["cached"] is False
    assert second["cached"] is True
    assert second["answer"] == first["answer"]


def test_acc035_medical_boundary_disclaimer(client) -> None:
    body = client.post("/v1/chat", json={"question": "感冒吃什么药？"}).json()

    assert body["status"] in ("ok", "partial")
    assert "不构成诊断或处方" in body["answer"]
