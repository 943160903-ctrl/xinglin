"""18 类固定问答 + 科室扩展的参数化 Cypher 模板。

模板全部使用 ``$entity_name`` / ``$limit`` 参数，禁止字符串拼接用户输入。
"""

from __future__ import annotations

from typing import NamedTuple

from contexts.medical_qa.domain.intents import Intent

#: (cypher, 结果形态)；形态为 ``list`` 时读取 ``item`` 字段，为 ``value`` 时读取属性。
_QUERIES: dict[Intent, tuple[str, str]] = {
    Intent.DISEASE_SYMPTOM: (
        "MATCH (d:Disease {name: $entity_name})-[:has_symptom]->(s:Symptom) "
        "RETURN DISTINCT s.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.SYMPTOM_DISEASE: (
        "MATCH (d:Disease)-[:has_symptom]->(s:Symptom {name: $entity_name}) "
        "RETURN DISTINCT d.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.DISEASE_CAUSE: (
        "MATCH (d:Disease {name: $entity_name}) RETURN d.cause AS value",
        "value",
    ),
    Intent.DISEASE_PREVENTION: (
        "MATCH (d:Disease {name: $entity_name}) RETURN d.prevent AS value",
        "value",
    ),
    Intent.DISEASE_TREATMENT_PERIOD: (
        "MATCH (d:Disease {name: $entity_name}) RETURN d.cure_lasttime AS value",
        "value",
    ),
    Intent.DISEASE_TREATMENT: (
        "MATCH (d:Disease {name: $entity_name}) RETURN d.cure_way AS value",
        "value",
    ),
    Intent.DISEASE_CURE_INFO: (
        "MATCH (d:Disease {name: $entity_name}) RETURN d.cure_prob AS value",
        "value",
    ),
    Intent.DISEASE_SUSCEPTIBLE: (
        "MATCH (d:Disease {name: $entity_name}) RETURN d.easy_get AS value",
        "value",
    ),
    Intent.DISEASE_DESCRIPTION: (
        "MATCH (d:Disease {name: $entity_name}) RETURN d.desc AS value",
        "value",
    ),
    Intent.DISEASE_COMPLICATION: (
        "MATCH (d:Disease {name: $entity_name})-[:acompany_with]->(other:Disease) "
        "RETURN DISTINCT other.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.DISEASE_FORBIDDEN_FOOD: (
        "MATCH (d:Disease {name: $entity_name})-[:no_eat]->(f:Food) "
        "RETURN DISTINCT f.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.DISEASE_RECOMMENDED_FOOD: (
        "MATCH (d:Disease {name: $entity_name})-[:do_eat|recommand_eat]->(f:Food) "
        "RETURN DISTINCT f.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.FOOD_FORBIDDEN_DISEASE: (
        "MATCH (d:Disease)-[:no_eat]->(f:Food {name: $entity_name}) "
        "RETURN DISTINCT d.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.FOOD_RECOMMENDED_DISEASE: (
        "MATCH (d:Disease)-[:do_eat|recommand_eat]->(f:Food {name: $entity_name}) "
        "RETURN DISTINCT d.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.DISEASE_DRUG: (
        "MATCH (d:Disease {name: $entity_name})-[:recommand_drug|command_drug]->(dr:Drug) "
        "RETURN DISTINCT dr.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.DRUG_DISEASE: (
        "MATCH (d:Disease)-[:recommand_drug|command_drug]->(dr:Drug {name: $entity_name}) "
        "RETURN DISTINCT d.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.DRUG_PRODUCER: (
        "MATCH (d:Drug {name: $entity_name})-[:drugs_of]->(p:Producer) "
        "RETURN DISTINCT p.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.DISEASE_DRUG_PRODUCER: (
        "MATCH (d:Disease {name: $entity_name})"
        "-[:recommand_drug|command_drug]->(dr:Drug)"
        "-[:drugs_of]->(p:Producer) "
        "RETURN DISTINCT dr.name + '（' + p.name + '）' AS item "
        "ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.DISEASE_CHECK: (
        "MATCH (d:Disease {name: $entity_name})-[:need_check]->(c:Check) "
        "RETURN DISTINCT c.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.CHECK_DISEASE: (
        "MATCH (d:Disease)-[:need_check]->(c:Check {name: $entity_name}) "
        "RETURN DISTINCT d.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.DISEASE_DEPARTMENT: (
        "MATCH (d:Disease {name: $entity_name})-[:belongs_to]->(dept:Department) "
        "RETURN DISTINCT dept.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
    Intent.DEPARTMENT_DISEASE: (
        "MATCH (d:Disease)-[:belongs_to]->(dept:Department {name: $entity_name}) "
        "RETURN DISTINCT d.name AS item ORDER BY item LIMIT $limit",
        "list",
    ),
}

#: 属性型意图：结果只有一个 value（或列表）。
ATTRIBUTE_INTENTS = frozenset(
    intent for intent, (_, shape) in _QUERIES.items() if shape == "value"
)

#: 属性意图对应的中文名。
ATTRIBUTE_LABELS: dict[Intent, str] = {
    Intent.DISEASE_CAUSE: "病因",
    Intent.DISEASE_PREVENTION: "预防措施",
    Intent.DISEASE_TREATMENT_PERIOD: "治疗周期",
    Intent.DISEASE_TREATMENT: "治疗方式",
    Intent.DISEASE_CURE_INFO: "治愈情况",
    Intent.DISEASE_SUSCEPTIBLE: "易感人群",
    Intent.DISEASE_DESCRIPTION: "疾病描述",
}


class BuiltQuery(NamedTuple):
    intent: Intent
    cypher: str
    parameters: dict[str, object]
    shape: str


def build_fixed_query(intent: Intent, entity_name: str, *, limit: int = 30) -> BuiltQuery:
    """构造某类固定问答的参数化查询。"""
    try:
        cypher, shape = _QUERIES[intent]
    except KeyError as exc:
        raise ValueError(f"不是固定问答意图: {intent}") from exc
    if not entity_name or not entity_name.strip():
        raise ValueError("实体名称不能为空")
    if not 1 <= limit <= 200:
        raise ValueError("limit 必须在 1..200 之间")
    return BuiltQuery(
        intent=intent,
        cypher=cypher,
        parameters={"entity_name": entity_name.strip(), "limit": limit},
        shape=shape,
    )
