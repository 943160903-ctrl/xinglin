import pytest

from contexts.medical_qa.domain.intents import FIXED_INTENTS
from contexts.medical_qa.domain.services.cypher_guard import validate_read_only_cypher
from contexts.medical_qa.domain.services.cypher_templates import build_fixed_query
from shared.errors import UnsafeQueryError


@pytest.mark.parametrize("intent", sorted(FIXED_INTENTS, key=lambda item: item.value))
def test_all_fixed_templates_pass_guard(intent) -> None:
    built = build_fixed_query(intent, "感冒")
    validated = validate_read_only_cypher(built.cypher)

    assert "$entity_name" in validated
    assert "RETURN" in validated.upper()


@pytest.mark.parametrize(
    "cypher",
    [
        "MATCH (n) DETACH DELETE n",
        "MATCH (n) SET n.x = 1 RETURN n",
        "MATCH (n) REMOVE n.x RETURN n",
        "CREATE (n:Test) RETURN n",
        "MERGE (n:Test) RETURN n",
        "DROP INDEX test_index",
        "CALL db.labels()",
        "CALL apoc.cypher.runFirstColumn('MATCH (n) RETURN n', {}) RETURN 1",
        "LOAD CSV FROM 'file:///x.csv' AS row RETURN row",
        "MATCH (n) RETURN n UNION MATCH (m) RETURN m",
        "MATCH (n) RETURN n; MATCH (m) DELETE m",
        "MATCH (n) /* comment */ DELETE n RETURN n",
        "MATCH (n) WITH n FOREACH (x IN [1] | SET n.x = x) RETURN n",
        "MATCH (n) RETURN n //\nCREATE (m) RETURN m",
        "MATCH (n) RETURN n /* 未闭合",
        "RETURN 1",
        "MATCH (n) WHERE n.name = $name",
        "",
    ],
)
def test_destructive_or_malformed_queries_are_rejected(cypher: str) -> None:
    with pytest.raises(UnsafeQueryError):
        validate_read_only_cypher(cypher)


@pytest.mark.parametrize(
    "cypher",
    [
        "MATCH (n) RETURN n",
        "MATCH (n) WHERE n.name = 'DELETE' RETURN n",
        "MATCH (n) WHERE n.name = 'a;b' RETURN n // 注释里的 DELETE 不执行",
        "OPTIONAL MATCH (n) RETURN n",
        "MATCH (n) WITH n WHERE n.name = 'SET' RETURN n",
    ],
)
def test_safe_read_queries_are_accepted(cypher: str) -> None:
    validated = validate_read_only_cypher(cypher)
    assert "//" not in validated
    assert "RETURN" in validated.upper()


def test_comments_are_removed_but_string_literals_preserved() -> None:
    validated = validate_read_only_cypher(
        "MATCH (n) /* 注释 */ WHERE n.name = 'DELETE' RETURN n"
    )
    assert "注释" not in validated
    assert "'DELETE'" in validated
