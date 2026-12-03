import json

from contexts.medical_qa.domain.services.nl2cypher import (
    GraphQueryResult,
    Nl2CypherService,
)
from shared.errors import UnsafeQueryError, UpstreamUnavailableError


class FakeLLM:
    def __init__(self, output: str = "", error=None) -> None:
        self.output = output
        self.error = error
        self.prompts: list[str] = []

    def generate(self, system_prompt, user_prompt, *, temperature=0.2, json_mode=False):
        self.prompts.append(user_prompt)
        if self.error:
            raise self.error
        return self.output

    def healthcheck(self):
        return True


class FakeGraph:
    def __init__(self, rows=None, error=None) -> None:
        self.rows = rows or []
        self.error = error
        self.queries: list[str] = []

    def read(self, cypher, parameters=None, *, timeout=None):
        self.queries.append(cypher)
        if self.error:
            raise self.error
        return self.rows

    def healthcheck(self):
        return True

    def close(self):
        pass


def _llm(cypher: str) -> FakeLLM:
    return FakeLLM(json.dumps({"cypher": cypher}, ensure_ascii=False))


def test_generated_read_only_query_is_executed() -> None:
    graph = FakeGraph([{"name": "感冒", "symptom": ["发烧", "咳嗽"]}])
    service = Nl2CypherService(
        _llm("MATCH (d:Disease {name:'感冒'})-[:has_symptom]->(s) "
             "RETURN d.name AS name, collect(s.name) AS symptom LIMIT 5"),
        graph,
    )

    result = service.query("感冒有什么症状")

    assert result.error is None
    assert result.rows[0]["name"] == "感冒"
    assert "发烧" in result.rows[0]["symptom"]
    assert graph.queries


def test_missing_limit_is_added() -> None:
    graph = FakeGraph([{"name": "感冒"}])
    service = Nl2CypherService(
        _llm("MATCH (d:Disease {name:'感冒'}) RETURN d.name AS name"), graph
    )

    service.query("感冒")

    assert graph.queries[0].upper().endswith("LIMIT 12")


def test_unsafe_cypher_is_rejected_before_execution() -> None:
    graph = FakeGraph()
    service = Nl2CypherService(_llm("MATCH (n) DETACH DELETE n"), graph)

    result = service.query("删库")

    assert result.is_empty
    assert result.error == "unsafe_cypher"
    assert graph.queries == []


def test_invalid_json_returns_empty_result() -> None:
    result = Nl2CypherService(FakeLLM("不是 JSON"), FakeGraph()).query("问题")

    assert result.is_empty
    assert result.error is None


def test_empty_cypher_returns_empty_result() -> None:
    result = Nl2CypherService(
        _llm(""), FakeGraph()
    ).query("今天天气")

    assert result.is_empty


def test_llm_failure_returns_error_result() -> None:
    result = Nl2CypherService(
        FakeLLM(error=UpstreamUnavailableError("down")), FakeGraph()
    ).query("问题")

    assert result.is_empty
    assert result.error == "llm_unavailable"


def test_format_lists_rows() -> None:
    text = Nl2CypherService.format(
        GraphQueryResult(
            question="问题",
            cypher="MATCH ...",
            rows=({"name": "感冒", "symptom": "发烧、咳嗽"},),
        )
    )

    assert "知识图谱查询结果" in text
    assert "name=感冒" in text
    assert "symptom=发烧、咳嗽" in text
