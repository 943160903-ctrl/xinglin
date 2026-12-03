"""大模型驱动的图谱检索（NL2Cypher）。

每个问题都先经过 Neo4j：由 DeepSeek 根据图谱 schema 生成一条只读
Cypher，经过 ``cypher_guard`` 校验后执行，再把结果整理成可供回答使用的
上下文。模型生成的查询不合法、为空或执行失败时返回空结果，由 Agent
回退到模板查询或关键词检索，不影响向量检索链路。
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from contexts.medical_qa.domain.ports import KnowledgeGraphPort, LLMPort
from contexts.medical_qa.domain.services.cypher_guard import (
    validate_read_only_cypher,
)
from shared.errors import AppError
from shared.logging import get_logger

logger = get_logger(__name__)

_MAX_ROWS = 12
_MAX_TEXT_CHARS = 240

_SCHEMA_PROMPT = """你是 Neo4j Cypher 查询生成器。图谱是一个中文医学知识图谱。

节点标签与属性：
- Disease(name, desc, cause, prevent, cure_way, cure_lasttime, cure_prob, easy_get)
- Symptom(name)
- Drug(name)
- Food(name)
- Check(name)
- Department(name)
- Producer(name)

关系：
- (Disease)-[:has_symptom]->(Symptom)
- (Disease)-[:acompany_with]->(Disease)
- (Disease)-[:do_eat|recommand_eat]->(Food)
- (Disease)-[:no_eat]->(Food)
- (Disease)-[:need_check]->(Check)
- (Disease)-[:recommand_drug|command_drug]->(Drug)
- (Disease)-[:belongs_to]->(Department)
- (Drug)-[:drugs_of]->(Producer)

要求：
1. 只生成一条只读 MATCH ... RETURN 查询，禁止 CREATE/MERGE/DELETE/SET/
   REMOVE/CALL/LOAD/UNION/APOC/FOREACH 等任何写操作或存储过程；
2. 只能使用上面列出的标签、属性和关系；
3. 必须包含 LIMIT 并用 LIMIT 12 以内的数字限制结果；
4. 返回字段用有意义的别名（如 name、symptom、department、food）；
5. 用户问题可能与图谱无关，此时返回空字符串；
6. 不要使用单字符 CONTAINS；口语描述先转换为标准症状/疾病名（例如
   “很累”转换为“乏力”“疲劳”，“睡不好”转换为“失眠”）再匹配；
7. 查询应聚焦用户问题，避免返回仅名称中碰巧包含某个字的无关节点；
8. 只输出 JSON：{"cypher": "MATCH ... RETURN ... LIMIT 12"}，不要输出解释。
"""


@dataclass(frozen=True, slots=True)
class GraphQueryResult:
    question: str
    cypher: str = ""
    rows: tuple[dict, ...] = ()
    error: str | None = None

    @property
    def is_empty(self) -> bool:
        return not self.rows


class Nl2CypherService:
    def __init__(
        self,
        llm: LLMPort,
        graph: KnowledgeGraphPort,
        *,
        max_rows: int = _MAX_ROWS,
    ) -> None:
        self._llm = llm
        self._graph = graph
        self._max_rows = max_rows

    def query(self, question: str) -> GraphQueryResult:
        text = (question or "").strip()
        if not text:
            return GraphQueryResult(text)

        try:
            raw = self._llm.generate(
                _SCHEMA_PROMPT,
                f"用户问题：{text}",
                temperature=0.0,
                json_mode=True,
            )
        except AppError as exc:
            logger.warning("NL2Cypher 生成失败: %s", type(exc).__name__)
            return GraphQueryResult(text, error="llm_unavailable")
        except Exception as exc:  # noqa: BLE001
            logger.warning("NL2Cypher 生成异常: %s", type(exc).__name__)
            return GraphQueryResult(text, error="llm_error")

        cypher = _extract_cypher(raw)
        if not cypher:
            return GraphQueryResult(text)

        cypher = _ensure_limit(cypher, self._max_rows)
        try:
            safe_cypher = validate_read_only_cypher(cypher)
        except AppError as exc:
            logger.warning("NL2Cypher 生成的查询被守卫拒绝: %s", type(exc).__name__)
            return GraphQueryResult(text, cypher=cypher, error="unsafe_cypher")

        try:
            rows = self._graph.read(safe_cypher, timeout=10)
        except AppError as exc:
            logger.warning("NL2Cypher 查询执行失败: %s", type(exc).__name__)
            return GraphQueryResult(text, cypher=safe_cypher, error="query_failed")

        compact = tuple(
            _compact_row(row) for row in rows[: self._max_rows] if isinstance(row, dict)
        )
        logger.info("NL2Cypher 命中 %d 行", len(compact))
        return GraphQueryResult(text, cypher=safe_cypher, rows=compact)

    @staticmethod
    def format(result: GraphQueryResult, *, max_rows: int = 8) -> str:
        if result.is_empty:
            return ""
        lines = ["知识图谱查询结果（由大模型生成只读查询）："]
        for index, row in enumerate(result.rows[:max_rows], start=1):
            if not row:
                continue
            parts = [f"{key}={value}" for key, value in row.items() if value not in (None, "")]
            if parts:
                lines.append(f"- 结果{index}：" + "；".join(parts))
        return "\n".join(lines) if len(lines) > 1 else ""


def _extract_cypher(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return ""
    try:
        payload = json.loads(text[start : end + 1])
    except (ValueError, TypeError):
        return ""
    if not isinstance(payload, dict):
        return ""
    cypher = payload.get("cypher")
    return cypher.strip() if isinstance(cypher, str) else ""


def _ensure_limit(cypher: str, max_rows: int) -> str:
    query = cypher.strip().rstrip(";").strip()
    if "limit" not in query.lower():
        query = f"{query} LIMIT {max_rows}"
    return query


def _compact_row(row: dict) -> dict:
    compact: dict = {}
    for key, value in row.items():
        compact[str(key)] = _compact_value(value)
    return compact


def _compact_value(value):
    if isinstance(value, str):
        text = " ".join(value.split())
        return text[:_MAX_TEXT_CHARS] + ("…" if len(text) > _MAX_TEXT_CHARS else "")
    if isinstance(value, (list, tuple)):
        items = [_compact_value(item) for item in value[:8]]
        return "、".join(str(item) for item in items if str(item))
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)[:_MAX_TEXT_CHARS]
    return value
