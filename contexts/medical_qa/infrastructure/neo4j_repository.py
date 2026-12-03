"""Neo4j 只读适配器。

写操作防护有两层：
1. 领域层 ``cypher_guard``（Step 2）在执行前拦截破坏性语句；
2. 这里使用 ``session.execute_read``，由 Neo4j 以只读事务执行，写语句会被服务端拒绝。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from neo4j import Driver, GraphDatabase

from contexts.medical_qa.domain.services.cypher_guard import (
    validate_read_only_cypher,
)
from shared.config import Settings, get_settings
from shared.errors import KnowledgeQueryError
from shared.logging import get_logger

logger = get_logger(__name__)


class Neo4jKnowledgeRepository:
    """实现 ``KnowledgeGraphPort``，只暴露只读查询。"""

    def __init__(self, settings: Settings | None = None, driver: Driver | None = None) -> None:
        self._settings = settings or get_settings()
        self._database = self._settings.neo4j_database
        self._driver = driver or GraphDatabase.driver(
            self._settings.neo4j_uri,
            auth=(self._settings.neo4j_user, self._settings.neo4j_password),
            connection_timeout=10,
        )

    def read(
        self,
        cypher: str,
        parameters: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        safe_cypher = validate_read_only_cypher(cypher)

        def _run(tx: Any) -> list[dict[str, Any]]:
            result = tx.run(safe_cypher, dict(parameters or {}), timeout=timeout)
            return [record.data() for record in result]

        try:
            with self._driver.session(database=self._database) as session:
                return session.execute_read(_run)
        except Exception as exc:  # noqa: BLE001 - 统一转换为应用异常，避免泄漏驱动细节
            logger.warning("Neo4j 查询失败: %s", type(exc).__name__)
            raise KnowledgeQueryError("知识图谱查询失败") from exc

    def healthcheck(self) -> bool:
        try:
            self._driver.verify_connectivity()
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Neo4j 健康检查失败: %s", type(exc).__name__)
            return False

    def close(self) -> None:
        try:
            self._driver.close()
        except Exception:  # noqa: BLE001
            pass
