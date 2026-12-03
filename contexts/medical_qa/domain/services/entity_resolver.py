"""把自然语言问题中的实体对齐到 Neo4j 中的标准名称。

图谱名称是一次性加载到内存的（约 2.6 万个短字符串），之后的匹配不访问
数据库。匹配优先精确名称，其次问题中出现的完整名称，最后对药品做前缀
别名兜底（如“阿莫西林” → “阿莫西林胶囊”）。
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable, Mapping, Sequence

from contexts.medical_qa.domain.intents import EntityType
from contexts.medical_qa.domain.models import ResolvedEntity
from contexts.medical_qa.domain.ports import KnowledgeGraphPort
from shared.logging import get_logger

logger = get_logger(__name__)

ALL_ENTITY_TYPES: tuple[EntityType, ...] = (
    EntityType.DISEASE,
    EntityType.SYMPTOM,
    EntityType.DRUG,
    EntityType.FOOD,
    EntityType.CHECK,
    EntityType.DEPARTMENT,
)


class EntityResolver:
    def __init__(
        self,
        graph: KnowledgeGraphPort | None = None,
        *,
        names: Mapping[EntityType, Sequence[str]] | None = None,
    ) -> None:
        self._graph = graph
        self._explicit_names = names is not None
        self._lock = threading.RLock()
        self._names: dict[EntityType, list[str]] = {
            entity_type: sorted(
                {name for name in values if name}, key=len, reverse=True
            )
            for entity_type, values in (names or {}).items()
        }

    # ---------------------------------------------------------------- 名称表
    def _names_for(self, entity_type: EntityType) -> list[str]:
        with self._lock:
            cached = self._names.get(entity_type)
            if cached is not None:
                return cached
            if self._graph is None:
                if self._explicit_names:
                    # 显式名称表允许只覆盖部分类型（单元测试常用）。
                    self._names[entity_type] = []
                    return []
                raise RuntimeError(f"未提供图谱且缺少 {entity_type.value} 名称数据")
            rows = self._graph.read(
                f"MATCH (n:{entity_type.value}) RETURN n.name AS name"
            )
            names = sorted(
                {row["name"] for row in rows if row.get("name")},
                key=len,
                reverse=True,
            )
            self._names[entity_type] = names
            logger.info("加载 %s 名称 %d 个", entity_type.value, len(names))
            return names

    def warmup(self, entity_types: Iterable[EntityType] = ALL_ENTITY_TYPES) -> None:
        for entity_type in entity_types:
            self._names_for(entity_type)

    def clear_cache(self) -> None:
        with self._lock:
            self._names.clear()

    # ---------------------------------------------------------------- 匹配
    def candidates(
        self,
        question: str,
        entity_types: Iterable[EntityType] = ALL_ENTITY_TYPES,
    ) -> dict[EntityType, ResolvedEntity]:
        """返回每种实体类型的最佳匹配（每种最多一个）。"""
        text = question.strip()
        if not text:
            return {}

        result: dict[EntityType, ResolvedEntity] = {}
        for entity_type in tuple(entity_types):
            best = self._best_contained(text, entity_type)
            if best is None and entity_type in (EntityType.DRUG, EntityType.FOOD):
                best = self._best_prefix_alias(text, entity_type)
            if best is not None:
                result[entity_type] = best
        return result

    def resolve(
        self,
        question: str,
        entity_types: Iterable[EntityType] = ALL_ENTITY_TYPES,
    ) -> ResolvedEntity | None:
        """按给定类型顺序返回第一个匹配。"""
        types = tuple(entity_types)
        candidates = self.candidates(question, types)
        for entity_type in types:
            if entity_type in candidates:
                return candidates[entity_type]
        return None

    def resolve_name(
        self,
        name: str,
        entity_types: Iterable[EntityType] = ALL_ENTITY_TYPES,
    ) -> ResolvedEntity | None:
        """把 LLM 给出的候选名称对齐到图谱标准名。"""
        target = name.strip()
        if not target:
            return None
        types = tuple(entity_types)

        for entity_type in types:
            names = self._names_for(entity_type)
            if target in names:
                return ResolvedEntity(
                    name=target,
                    entity_type=entity_type,
                    matched_text=target,
                    score=len(target) + 1000,
                )

        best: ResolvedEntity | None = None
        for entity_type in types:
            for candidate in self._names_for(entity_type):
                if candidate.startswith(target) or target.startswith(candidate):
                    score = min(len(candidate), len(target))
                    if best is None or score > best.score or (
                        score == best.score and len(candidate) < len(best.name)
                    ):
                        best = ResolvedEntity(
                            name=candidate,
                            entity_type=entity_type,
                            matched_text=target,
                            score=score,
                        )
        return best

    # ---------------------------------------------------------------- 内部
    def _best_contained(self, text: str, entity_type: EntityType) -> ResolvedEntity | None:
        best: ResolvedEntity | None = None
        for name in self._names_for(entity_type):
            if name in text:
                score = len(name) + (1000 if text == name else 0)
                if best is None or score > best.score:
                    best = ResolvedEntity(
                        name=name,
                        entity_type=entity_type,
                        matched_text=name,
                        score=score,
                    )
                continue

            # 食品图谱里存在“红辣椒（辣椒）”这类名称，用户只说“辣椒”时
            # 用括号内别名对齐到标准节点，查询仍使用标准名称。
            if entity_type is EntityType.FOOD:
                for alias in re.findall(r"[（(]([^）)]+)[）)]", name):
                    alias = alias.strip()
                    if alias and alias in text:
                        score = len(alias) + (1000 if text == alias else 0)
                        if best is None or score > best.score:
                            best = ResolvedEntity(
                                name=name,
                                entity_type=entity_type,
                                matched_text=alias,
                                score=score,
                            )
        return best

    def _best_prefix_alias(self, text: str, entity_type: EntityType) -> ResolvedEntity | None:
        """药品简称兜底：用户说“阿莫西林”，图谱里是“阿莫西林胶囊”。"""
        best: ResolvedEntity | None = None
        for name in self._names_for(entity_type):
            max_prefix = min(len(name), 12)
            for length in range(max_prefix, 1, -1):
                prefix = name[:length]
                if prefix in text:
                    score = length
                    if best is None or score > best.score or (
                        score == best.score and len(name) < len(best.name)
                    ):
                        best = ResolvedEntity(
                            name=name,
                            entity_type=entity_type,
                            matched_text=prefix,
                            score=score,
                        )
                    break
        return best
