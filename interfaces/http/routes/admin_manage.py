"""后台管理写接口：知识图谱节点 CRUD 与 PDF 异步入库。

设计约束：
- 只做节点，不管理关系；
- 删除有关系的节点默认阻止；
- 上传只接受 PDF，后台异步解析、向量化、写入 Milvus；
- 写接口只由 /admin 管理页调用，复用 X-Admin-Key；
- 不改变现有问答接口和主链路。
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from neo4j import GraphDatabase
from pydantic import BaseModel, Field

from interfaces.http.routes.admin import ENTITY_LABELS, require_admin
from shared.config import get_settings
from shared.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(
    prefix="/admin",
    tags=["admin-manage"],
    dependencies=[Depends(require_admin)],
)

_MAX_UPLOAD_BYTES = 80 * 1024 * 1024
_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
_INGEST_LOCK = threading.Lock()


class NodePayload(BaseModel):
    entity_type: str = Field(min_length=1, max_length=40)
    name: str = Field(min_length=1, max_length=200)
    properties: dict[str, Any] = Field(default_factory=dict)
    new_name: str | None = Field(default=None, max_length=200)


# 关系类型 -> (源节点类型, 目标节点类型)
_RELATION_TYPES: dict[str, tuple[str, str]] = {
    "has_symptom": ("Disease", "Symptom"),
    "acompany_with": ("Disease", "Disease"),
    "do_eat": ("Disease", "Food"),
    "recommand_eat": ("Disease", "Food"),
    "no_eat": ("Disease", "Food"),
    "need_check": ("Disease", "Check"),
    "recommand_drug": ("Disease", "Drug"),
    "command_drug": ("Disease", "Drug"),
    "belongs_to": ("Disease", "Department"),
    "drugs_of": ("Drug", "Producer"),
}


class RelationPayload(BaseModel):
    relation_type: str = Field(min_length=1, max_length=40)
    source_type: str = Field(min_length=1, max_length=40)
    source_name: str = Field(min_length=1, max_length=200)
    target_type: str = Field(min_length=1, max_length=40)
    target_name: str = Field(min_length=1, max_length=200)


def _label(entity_type: str) -> str:
    label = ENTITY_LABELS.get(entity_type.strip())
    if not label:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的实体类型：{entity_type}",
        )
    return label


def _clean_properties(properties: dict[str, Any]) -> dict[str, Any]:
    """只保留 Neo4j 支持的标量/标量数组，过滤内部字段。"""
    result: dict[str, Any] = {}
    for key, value in properties.items():
        name = str(key).strip()
        if not name or name in {"name", "embedding", "vector"}:
            continue
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            result[name] = value
            continue
        if isinstance(value, list) and all(
            isinstance(item, (str, int, float, bool)) for item in value
        ):
            result[name] = value
            continue
        raise HTTPException(
            status_code=422,
            detail=f"属性 {name} 必须是字符串、数字、布尔值或这些值的数组。",
        )
    return result


def _relation_spec(relation_type: str) -> tuple[str, str]:
    spec = _RELATION_TYPES.get(relation_type.strip())
    if spec is None:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的关系类型：{relation_type}",
        )
    return spec


def _driver():
    settings = get_settings()
    return GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )


@router.post("/knowledge/nodes")
def create_node(payload: NodePayload) -> dict[str, Any]:
    label = _label(payload.entity_type)
    name = payload.name.strip()
    properties = _clean_properties(payload.properties)

    driver = _driver()
    try:
        with driver.session(database=get_settings().neo4j_database) as session:
            exists = session.run(
                f"MATCH (n:`{label}` {{name: $name}}) RETURN n LIMIT 1",
                name=name,
            ).single()
            if exists is not None:
                raise HTTPException(
                    status_code=409,
                    detail=f"{label}「{name}」已存在。",
                )

            session.run(
                f"CREATE (n:`{label}` {{name: $name}}) "
                "SET n += $properties",
                name=name,
                properties=properties,
            )
    finally:
        driver.close()

    return {
        "entity_type": payload.entity_type,
        "name": name,
        "properties": properties,
        "status": "created",
    }


@router.put("/knowledge/nodes")
def update_node(payload: NodePayload) -> dict[str, Any]:
    label = _label(payload.entity_type)
    name = payload.name.strip()
    new_name = (payload.new_name or "").strip() or None
    properties = _clean_properties(payload.properties)

    driver = _driver()
    try:
        with driver.session(database=get_settings().neo4j_database) as session:
            exists = session.run(
                f"MATCH (n:`{label}` {{name: $name}}) RETURN n LIMIT 1",
                name=name,
            ).single()
            if exists is None:
                raise HTTPException(status_code=404, detail="节点不存在。")

            if new_name and new_name != name:
                duplicate = session.run(
                    f"MATCH (n:`{label}` {{name: $new_name}}) RETURN n LIMIT 1",
                    new_name=new_name,
                ).single()
                if duplicate is not None:
                    raise HTTPException(
                        status_code=409,
                        detail=f"{label}「{new_name}」已存在。",
                    )

            session.run(
                f"MATCH (n:`{label}` {{name: $name}}) "
                "SET n += $properties "
                + ("SET n.name = $new_name" if new_name else ""),
                name=name,
                new_name=new_name,
                properties=properties,
            )
    finally:
        driver.close()

    return {
        "entity_type": payload.entity_type,
        "name": new_name or name,
        "properties": properties,
        "status": "updated",
    }


@router.delete("/knowledge/nodes")
def delete_node(
    entity_type: str = Query(..., description="Disease / Symptom / ..."),
    name: str = Query(..., min_length=1, max_length=200),
) -> dict[str, Any]:
    label = _label(entity_type)
    name = name.strip()

    driver = _driver()
    try:
        with driver.session(database=get_settings().neo4j_database) as session:
            exists = session.run(
                f"MATCH (n:`{label}` {{name: $name}}) RETURN n LIMIT 1",
                name=name,
            ).single()
            if exists is None:
                raise HTTPException(status_code=404, detail="节点不存在。")

            relation_count = session.run(
                f"MATCH (n:`{label}` {{name: $name}})-[r]-() "
                "RETURN count(r) AS count",
                name=name,
            ).single()
            count = int(relation_count["count"]) if relation_count else 0
            if count > 0:
                raise HTTPException(
                    status_code=409,
                    detail=f"节点仍有 {count} 条关系，已阻止删除。",
                )

            session.run(
                f"MATCH (n:`{label}` {{name: $name}}) DELETE n",
                name=name,
            )
    finally:
        driver.close()

    return {
        "entity_type": entity_type,
        "name": name,
        "status": "deleted",
    }


@router.get("/knowledge/relations")
def list_relations(
    relation_type: str = Query("", max_length=40),
    source_name: str = Query("", max_length=200),
    target_name: str = Query("", max_length=200),
    limit: int = Query(50, ge=1, le=100),
) -> dict[str, Any]:
    if relation_type:
        _relation_spec(relation_type)

    driver = _driver()
    try:
        with driver.session(database=get_settings().neo4j_database) as session:
            rows = [
                dict(row)
                for row in session.run(
                    """
                    MATCH (s)-[r]->(t)
                    WHERE ($relation_type = '' OR type(r) = $relation_type)
                      AND ($source_name = '' OR s.name CONTAINS $source_name)
                      AND ($target_name = '' OR t.name CONTAINS $target_name)
                    RETURN elementId(r) AS id,
                           type(r) AS relation_type,
                           labels(s)[0] AS source_type,
                           s.name AS source_name,
                           labels(t)[0] AS target_type,
                           t.name AS target_name
                    ORDER BY relation_type, source_name, target_name
                    LIMIT $limit
                    """,
                    relation_type=relation_type.strip(),
                    source_name=source_name.strip(),
                    target_name=target_name.strip(),
                    limit=limit,
                )
            ]
    finally:
        driver.close()

    return {"count": len(rows), "items": rows}


@router.post("/knowledge/relations")
def create_relation(payload: RelationPayload) -> dict[str, Any]:
    relation_type = payload.relation_type.strip()
    expected_source, expected_target = _relation_spec(relation_type)
    source_label = _label(payload.source_type)
    target_label = _label(payload.target_type)

    if source_label != expected_source or target_label != expected_target:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{relation_type} 只允许 "
                f"{expected_source} → {expected_target}。"
            ),
        )

    source_name = payload.source_name.strip()
    target_name = payload.target_name.strip()
    if source_label == target_label and source_name == target_name:
        raise HTTPException(status_code=400, detail="不能给同一个节点建立自关系。")

    driver = _driver()
    try:
        with driver.session(database=get_settings().neo4j_database) as session:
            exists = session.run(
                f"""
                MATCH (s:`{source_label}` {{name: $source_name}})
                MATCH (t:`{target_label}` {{name: $target_name}})
                RETURN s.name AS source_name, t.name AS target_name
                LIMIT 1
                """,
                source_name=source_name,
                target_name=target_name,
            ).single()
            if exists is None:
                raise HTTPException(
                    status_code=404,
                    detail="源节点或目标节点不存在。",
                )

            duplicate = session.run(
                f"""
                MATCH (s:`{source_label}` {{name: $source_name}})
                      -[r:`{relation_type}`]->
                      (t:`{target_label}` {{name: $target_name}})
                RETURN count(r) AS count
                """,
                source_name=source_name,
                target_name=target_name,
            ).single()
            if duplicate and int(duplicate["count"]) > 0:
                raise HTTPException(status_code=409, detail="这条关系已经存在。")

            session.run(
                f"""
                MATCH (s:`{source_label}` {{name: $source_name}})
                MATCH (t:`{target_label}` {{name: $target_name}})
                CREATE (s)-[:`{relation_type}`]->(t)
                """,
                source_name=source_name,
                target_name=target_name,
            )
    finally:
        driver.close()

    return {
        "relation_type": relation_type,
        "source_type": payload.source_type,
        "source_name": source_name,
        "target_type": payload.target_type,
        "target_name": target_name,
        "status": "created",
    }


@router.delete("/knowledge/relations")
def delete_relation(
    relation_type: str = Query(..., max_length=40),
    source_type: str = Query(..., max_length=40),
    source_name: str = Query(..., max_length=200),
    target_type: str = Query(..., max_length=40),
    target_name: str = Query(..., max_length=200),
) -> dict[str, Any]:
    relation_type = relation_type.strip()
    expected_source, expected_target = _relation_spec(relation_type)
    source_label = _label(source_type)
    target_label = _label(target_type)

    if source_label != expected_source or target_label != expected_target:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{relation_type} 只允许 "
                f"{expected_source} → {expected_target}。"
            ),
        )

    source_name = source_name.strip()
    target_name = target_name.strip()

    driver = _driver()
    try:
        with driver.session(database=get_settings().neo4j_database) as session:
            count_row = session.run(
                f"""
                MATCH (s:`{source_label}` {{name: $source_name}})
                      -[r:`{relation_type}`]->
                      (t:`{target_label}` {{name: $target_name}})
                RETURN count(r) AS count
                """,
                source_name=source_name,
                target_name=target_name,
            ).single()
            count = int(count_row["count"]) if count_row else 0
            if count == 0:
                raise HTTPException(status_code=404, detail="关系不存在。")

            session.run(
                f"""
                MATCH (s:`{source_label}` {{name: $source_name}})
                      -[r:`{relation_type}`]->
                      (t:`{target_label}` {{name: $target_name}})
                DELETE r
                """,
                source_name=source_name,
                target_name=target_name,
            )
    finally:
        driver.close()

    return {
        "relation_type": relation_type,
        "source_name": source_name,
        "target_name": target_name,
        "deleted": count,
        "status": "deleted",
    }


def _job_update(job_id: str, **values: Any) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None:
            job.update(values)


def _run_ingest(job_id: str, path: Path, container) -> None:
    _job_update(job_id, status="running", started_at=datetime.now().isoformat())
    try:
        with _INGEST_LOCK:
            report = container.ingest_pdfs([path], batch_size=8)
        payload = asdict(report)
        failed = any(
            item.get("status") == "failed"
            for item in payload.get("files", [])
        )
        _job_update(
            job_id,
            status="failed" if failed else "succeeded",
            finished_at=datetime.now().isoformat(),
            report=payload,
            error=None if not failed else "部分文件入库失败",
        )
    except Exception as exc:  # noqa: BLE001 - 后台任务失败要保留状态
        logger.warning("上传入库失败 %s: %s", path.name, type(exc).__name__)
        _job_update(
            job_id,
            status="failed",
            finished_at=datetime.now().isoformat(),
            error=str(exc)[:200],
        )


@router.post("/documents/upload", status_code=202)
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    filename = Path(file.filename or "upload.pdf").name
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=415, detail="只支持 PDF 文件。")

    container = request.app.state.container
    if not container.can_ingest:
        raise HTTPException(status_code=503, detail="向量库或向量化服务不可用。")

    settings = get_settings()
    upload_dir = settings.data_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_name = f"{uuid.uuid4().hex[:8]}_{filename}"
    target = upload_dir / safe_name
    size = 0
    try:
        with target.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > _MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="PDF 不能超过 80MB。",
                    )
                output.write(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    job_id = uuid.uuid4().hex
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "filename": filename,
            "saved_name": safe_name,
            "size": size,
            "status": "queued",
            "created_at": datetime.now().isoformat(),
            "started_at": None,
            "finished_at": None,
            "report": None,
            "error": None,
        }

    background_tasks.add_task(_run_ingest, job_id, target, container)
    return {
        "job_id": job_id,
        "filename": filename,
        "size": size,
        "status": "queued",
    }


@router.get("/documents/upload/{job_id}")
def upload_status(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="任务不存在。")
        return dict(job)
