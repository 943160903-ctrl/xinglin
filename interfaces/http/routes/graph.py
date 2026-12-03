"""按实体返回知识图谱子图（只读）。

只返回一个中心实体及其一跳邻居，避免把全量图谱发给前端。
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from neo4j import GraphDatabase

from shared.config import get_settings

router = APIRouter(prefix="/v1/graph", tags=["graph"])

_LABELS = "Disease,Symptom,Drug,Food,Check,Department,Producer"
_ALLOWED_TYPES = {
    "Disease",
    "Symptom",
    "Drug",
    "Food",
    "Check",
    "Department",
    "Producer",
}


def _parse_types(types: str | None) -> list[str]:
    if not types:
        return []
    selected = []
    for item in types.split(","):
        value = item.strip()
        if value and value not in _ALLOWED_TYPES:
            raise ValueError(f"不支持的图谱节点类型: {value}")
        if value and value not in selected:
            selected.append(value)
    return selected


@router.get("/subgraph")
def subgraph(
    entity: str = Query(..., min_length=1, max_length=100),
    limit: int = Query(80, ge=1, le=120),
    types: str | None = Query(None, max_length=120),
) -> dict:
    try:
        selected_types = _parse_types(types)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    settings = get_settings()
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )

    nodes: dict[str, dict] = {}
    links: list[dict] = []
    found = False

    try:
        with driver.session(database=settings.neo4j_database) as session:
            center = session.run(
                """
                MATCH (c)
                WHERE c.name = $name
                  AND labels(c)[0] IN $labels
                RETURN labels(c)[0] AS type, c.name AS name
                LIMIT 1
                """,
                name=entity.strip(),
                labels=_LABELS.split(","),
            ).single()

            if center is not None:
                found = True
                center_id = f"{center['type']}:{center['name']}"

                # 不筛选类型时保留疾病中心；筛选时只看命中的节点类型。
                if not selected_types:
                    nodes[center_id] = {
                        "id": center_id,
                        "name": center["name"],
                        "type": center["type"],
                    }

                rows = session.run(
                    """
                    MATCH (c)
                    WHERE c.name = $name
                      AND labels(c)[0] IN $labels
                    WITH c LIMIT 1
                    MATCH (c)-[r]-(n)
                    WHERE n.name IS NOT NULL
                      AND (size($types) = 0 OR labels(n)[0] IN $types)
                    RETURN type(r) AS rel, labels(n)[0] AS type, n.name AS name
                    LIMIT $limit
                    """,
                    name=entity.strip(),
                    labels=_LABELS.split(","),
                    types=selected_types,
                    limit=limit,
                )

                for row in rows:
                    target_id = f"{row['type']}:{row['name']}"
                    nodes[target_id] = {
                        "id": target_id,
                        "name": row["name"],
                        "type": row["type"],
                    }
                    # 有中心节点时才保留中心到邻居的关系线。
                    if center_id in nodes:
                        link = {
                            "source": center_id,
                            "target": target_id,
                            "type": row["rel"],
                        }
                        if link not in links:
                            links.append(link)
    finally:
        driver.close()

    return {
        "entity": entity.strip(),
        "types": selected_types,
        "found": found,
        "nodes": list(nodes.values()),
        "links": links,
        "node_count": len(nodes),
        "link_count": len(links),
    }
