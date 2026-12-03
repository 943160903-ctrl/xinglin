import pytest

from contexts.medical_qa.domain.ports import KnowledgeGraphPort
from contexts.medical_qa.infrastructure.neo4j_repository import Neo4jKnowledgeRepository
from shared.errors import UnsafeQueryError

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def repository() -> Neo4jKnowledgeRepository:
    repo = Neo4jKnowledgeRepository()
    if not repo.healthcheck():
        pytest.skip("Neo4j 不可用")
    yield repo
    repo.close()


def test_repository_satisfies_port(repository: Neo4jKnowledgeRepository) -> None:
    assert isinstance(repository, KnowledgeGraphPort)


def test_read_returns_disease_count(repository: Neo4jKnowledgeRepository) -> None:
    rows = repository.read("MATCH (d:Disease) RETURN count(d) AS c")

    assert rows == [{"c": 8808}]


def test_parameterized_query_returns_expected_shape(
    repository: Neo4jKnowledgeRepository,
) -> None:
    rows = repository.read(
        "MATCH (d:Disease {name: $name})-[:has_symptom]->(s:Symptom) "
        "RETURN s.name AS symptom LIMIT $limit",
        {"name": "感冒", "limit": 5},
    )

    assert 1 <= len(rows) <= 5
    assert all(isinstance(row["symptom"], str) and row["symptom"] for row in rows)


def test_write_statement_is_rejected(repository: Neo4jKnowledgeRepository) -> None:
    with pytest.raises(UnsafeQueryError):
        repository.read(
            "CREATE (n:__XinglinLayerTest {id: $id}) RETURN n",
            {"id": "should-not-exist"},
        )

    rows = repository.read(
        "MATCH (n:__XinglinLayerTest {id: $id}) RETURN count(n) AS c",
        {"id": "should-not-exist"},
    )
    assert rows == [{"c": 0}]
