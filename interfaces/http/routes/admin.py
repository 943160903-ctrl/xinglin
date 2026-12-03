"""管理端只读接口。

约束：
- 不修改现有问答链路的任何业务代码；
- 只读 Neo4j、Milvus 元数据和本地资料目录；
- 通过 X-Admin-Key 保护，密钥从环境变量或项目 .env 读取；
- 不提供任何写操作，避免误改生产知识库。
"""

from __future__ import annotations

import os
import secrets
from datetime import datetime, timezone
from typing import Annotated, Any

from dotenv import dotenv_values
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from neo4j import GraphDatabase

from shared.config import PROJECT_ROOT, get_settings

# 只允许这些标签，避免把用户输入拼进 Cypher。
ENTITY_LABELS: dict[str, str] = {
    "Disease": "Disease",
    "Symptom": "Symptom",
    "Drug": "Drug",
    "Food": "Food",
    "Check": "Check",
    "Department": "Department",
    "Producer": "Producer",
}


def _admin_key() -> str:
    value = os.getenv("ADMIN_API_KEY", "").strip()
    if value:
        return value

    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        return str(dotenv_values(env_file).get("ADMIN_API_KEY") or "").strip()
    return ""


def require_admin(
    x_admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None,
) -> None:
    expected = _admin_key()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="管理接口未配置 ADMIN_API_KEY，请在 .env 或环境变量中设置。",
        )
    if not x_admin_key or not secrets.compare_digest(x_admin_key, expected):
        raise HTTPException(status_code=401, detail="管理接口密钥无效。")


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin)],
)


def _graph_stats() -> dict[str, Any]:
    settings = get_settings()
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    try:
        with driver.session(database=settings.neo4j_database) as session:
            labels = [
                dict(row)
                for row in session.run(
                    """
                    MATCH (n)
                    RETURN labels(n)[0] AS label, count(*) AS count
                    ORDER BY count DESC
                    """
                )
            ]
            relationships = [
                dict(row)
                for row in session.run(
                    """
                    MATCH ()-[r]->()
                    RETURN type(r) AS type, count(*) AS count
                    ORDER BY count DESC
                    """
                )
            ]
            totals = session.run(
                """
                MATCH (n)
                WITH count(n) AS nodes
                MATCH ()-[r]->()
                RETURN nodes, count(r) AS relationships
                """
            ).single()
            total_nodes = int(totals["nodes"]) if totals else 0
            total_relationships = int(totals["relationships"]) if totals else 0
    finally:
        driver.close()

    return {
        "nodes": total_nodes,
        "relationships": total_relationships,
        "labels": labels,
        "relationship_types": relationships,
    }


def _document_files() -> list[dict[str, Any]]:
    settings = get_settings()
    root = settings.data_path
    if not root.exists():
        return []

    files: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".pdf", ".txt", ".md", ".json"}:
            continue
        stat = path.stat()
        files.append(
            {
                "name": path.name,
                "relative_path": str(path.relative_to(root)),
                "size": stat.st_size,
                "modified_at": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).astimezone().isoformat(timespec="seconds"),
            }
        )
    return files


@router.get("/overview")
def overview(request: Request) -> dict[str, Any]:
    """管理端概览：健康状态、图谱规模、向量库和资料文件数量。"""
    container = request.app.state.container
    settings = get_settings()

    try:
        graph = _graph_stats()
        graph_error = None
    except Exception as exc:  # noqa: BLE001 - 管理端只展示状态，不暴露堆栈
        graph = {"nodes": 0, "relationships": 0, "labels": [], "relationship_types": []}
        graph_error = type(exc).__name__

    files = _document_files()
    return {
        "generated_at": _now(),
        "service": {
            "name": settings.app_name,
            "version": settings.app_version,
            "environment": settings.environment,
        },
        "checks": container.health_checks(),
        "graph": {**graph, "error": graph_error},
        "vector_store": {
            "collection": settings.milvus_collection,
            "chunks": container.document_count(),
        },
        "documents": {
            "files": len(files),
            "data_dir": str(settings.data_path),
        },
    }


@router.get("/knowledge/stats")
def knowledge_stats() -> dict[str, Any]:
    """图谱实体与关系类型统计。"""
    return {"generated_at": _now(), **_graph_stats()}


@router.get("/knowledge/search")
def knowledge_search(
    entity_type: str = Query(..., description="Disease / Symptom / Drug / Food / Check ..."),
    q: str = Query("", max_length=200, description="实体名称关键字，可为空"),
    limit: int = Query(20, ge=1, le=50),
) -> dict[str, Any]:
    """按实体类型和名称关键字搜索，只读。"""
    label = ENTITY_LABELS.get(entity_type)
    if not label:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的实体类型：{entity_type}",
        )

    settings = get_settings()
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    try:
        with driver.session(database=settings.neo4j_database) as session:
            rows = [
                dict(row)
                for row in session.run(
                    f"""
                    MATCH (n:`{label}`)
                    WHERE $q = ''
                       OR toLower(coalesce(n.name, '')) CONTAINS toLower($q)
                    RETURN n.name AS name, properties(n) AS properties
                    ORDER BY name
                    LIMIT $limit
                    """,
                    q=q.strip(),
                    limit=limit,
                )
            ]
    finally:
        driver.close()

    items = []
    for row in rows:
        properties = {
            key: value
            for key, value in (row.get("properties") or {}).items()
            if key not in {"embedding", "vector"}
        }
        items.append(
            {
                "name": row.get("name"),
                "properties": properties,
            }
        )

    return {
        "entity_type": entity_type,
        "q": q.strip(),
        "count": len(items),
        "items": items,
    }


@router.get("/documents")
def documents() -> dict[str, Any]:
    """资料目录中的文件清单，只读。"""
    files = _document_files()
    return {"count": len(files), "items": files}


@router.get("/config")
def safe_config() -> dict[str, Any]:
    """脱敏后的运行配置，不返回任何密钥或数据库密码。"""
    settings = get_settings()
    return {
        "app": {
            "name": settings.app_name,
            "version": settings.app_version,
            "environment": settings.environment,
        },
        "graph": {
            "uri": settings.neo4j_uri,
            "database": settings.neo4j_database,
            "user": settings.neo4j_user,
        },
        "vector_store": {
            "collection": settings.milvus_collection,
            "path": settings.milvus_absolute_uri,
            "embedding_dimension": settings.embedding_dimension,
        },
        "llm": {
            "model": settings.deepseek_model,
            "configured": settings.llm_configured,
        },
        "retrieval": {
            "top_k": settings.retrieval_top_k,
            "min_score": settings.retrieval_min_score,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
        "cache": {
            "ttl_seconds": settings.cache_ttl_seconds,
            "max_entries": settings.cache_max_entries,
        },
    }
