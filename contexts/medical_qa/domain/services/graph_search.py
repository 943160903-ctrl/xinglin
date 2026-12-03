"""无明确实体时的 Neo4j 关键词检索。

每个健康问题都必须经过图谱检索。已经识别出实体时走固定关系查询；
没有识别出实体时，用问题中的中文 n-gram 在实体名称里做包含匹配，
把命中的节点及少量关系作为图谱检索结果。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from contexts.medical_qa.domain.ports import KnowledgeGraphPort, LLMPort
from shared.errors import AppError
from shared.logging import get_logger

logger = get_logger(__name__)

_CJK_RUN = re.compile(r"[一-鿿]+")
_ALNUM = re.compile(r"[A-Za-z0-9]{2,}")
_STOPWORDS = frozenset(
    {
        "什么", "怎么", "怎样", "如何", "哪些", "哪个", "可以", "应该", "需要",
        "一个", "这个", "那个", "最近", "总是", "感觉", "觉得", "注意", "问题",
        "一下", "是否", "还是", "以及", "因为", "所以", "如果", "但是", "我们",
        "你们", "他们", "自己", "身体", "健康", "情况", "时候", "为什么", "有没",
        "有没", "是不", "不是", "的话", "一下", "一些", "这种", "那种",
        "怎么办", "怎么处理", "缓解", "处理", "治疗", "预防",
    }
)
_MAX_KEYWORDS = 16
_MAX_SUGGESTED = 5

_SUGGEST_SYSTEM_PROMPT = (
    "你是大健康医学实体规范化助手。用户可能使用口语描述身体不适。"
    "请给出最多 5 个最可能对应的标准实体名称（疾病、症状、科室、检查、药品或食物），"
    "用于在医学知识图谱中检索。名称必须是常见标准写法，"
    "例如“很累”对应“乏力”，“睡不好”对应“失眠”。"
    "只输出 JSON 字符串数组，不要输出任何解释，例如：[\"乏力\", \"失眠\"]。"
)

_SEARCH_CYPHER = """
MATCH (n)
WHERE (n:Disease OR n:Symptom OR n:Drug OR n:Food OR n:Check OR n:Department)
  AND any(k IN $keywords WHERE n.name CONTAINS k)
WITH n, size([k IN $keywords WHERE n.name CONTAINS k]) AS hit_count
OPTIONAL MATCH (n)-[r]-(m)
WHERE (m:Disease OR m:Symptom OR m:Drug OR m:Food OR m:Check OR m:Department)
RETURN labels(n)[0] AS label, n.name AS name, hit_count,
       collect(DISTINCT type(r) + '→' + m.name)[0..5] AS relations
ORDER BY hit_count DESC, size(name) ASC
LIMIT $limit
"""


@dataclass(frozen=True, slots=True)
class GraphHit:
    label: str
    name: str
    hit_count: int
    relations: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GraphSearchResult:
    hits: tuple[GraphHit, ...] = ()
    keywords: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.hits


class KnowledgeGraphSearcher:
    def __init__(
        self,
        graph: KnowledgeGraphPort,
        llm: LLMPort | None = None,
    ) -> None:
        self._graph = graph
        self._llm = llm

    def search(self, question: str, *, limit: int = 6) -> GraphSearchResult:
        keywords = extract_keywords(question)
        if not keywords:
            return GraphSearchResult()
        result = self._query(keywords, limit=limit)
        if not result.is_empty or self._llm is None:
            return result

        # 口语描述（“最近总是很累”）通常匹配不到标准实体名，先让 LLM
        # 规范化成常见症状/疾病名，再由 Neo4j 实际校验是否存在。
        suggested = self._suggest_entities(question)
        if not suggested:
            return result
        normalized = self._query(suggested, limit=limit)
        return GraphSearchResult(
            hits=normalized.hits,
            keywords=normalized.keywords or suggested,
        )

    def _query(self, keywords: tuple[str, ...] | list[str], *, limit: int) -> GraphSearchResult:
        try:
            rows = self._graph.read(
                _SEARCH_CYPHER,
                {"keywords": list(keywords), "limit": limit},
                timeout=10,
            )
        except Exception as exc:  # noqa: BLE001 - 图谱检索失败由 Agent 降级
            logger.warning("图谱关键词检索失败: %s", type(exc).__name__)
            return GraphSearchResult(keywords=tuple(keywords))

        hits: list[GraphHit] = []
        for row in rows:
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            relations = tuple(
                str(value) for value in (row.get("relations") or []) if value
            )
            hits.append(
                GraphHit(
                    label=str(row.get("label") or ""),
                    name=name,
                    hit_count=int(row.get("hit_count") or 0),
                    relations=relations[:5],
                )
            )
        logger.info(
            "图谱关键词检索命中 %d 条（关键词 %d 个）",
            len(hits),
            len(keywords),
        )
        return GraphSearchResult(hits=tuple(hits), keywords=tuple(keywords))

    def _suggest_entities(self, question: str) -> tuple[str, ...]:
        if self._llm is None:
            return ()
        try:
            raw = self._llm.generate(
                _SUGGEST_SYSTEM_PROMPT,
                question,
                temperature=0.0,
                json_mode=True,
            )
        except AppError as exc:
            logger.warning("图谱实体规范化失败: %s", type(exc).__name__)
            return ()
        except Exception as exc:  # noqa: BLE001
            logger.warning("图谱实体规范化异常: %s", type(exc).__name__)
            return ()

        names: list[str] = []
        for value in _parse_names(raw):
            name = str(value).strip()
            if name and name not in names:
                names.append(name[:30])
            if len(names) >= _MAX_SUGGESTED:
                break
        return tuple(names)

    @staticmethod
    def format(result: GraphSearchResult, *, max_hits: int = 5) -> str:
        if result.is_empty:
            return ""
        lines = ["知识图谱中找到以下相关条目（仅供参考）："]
        for hit in result.hits[:max_hits]:
            relation_text = "；".join(hit.relations[:4])
            if relation_text:
                lines.append(f"- 【{hit.label}】{hit.name}：{relation_text}")
            else:
                lines.append(f"- 【{hit.label}】{hit.name}")
        return "\n".join(lines)


def _parse_names(raw: str) -> list:
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        payload = json.loads(text[start : end + 1])
    except (ValueError, TypeError):
        return []
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, str)]


def extract_keywords(question: str) -> tuple[str, ...]:
    text = (question or "").strip()
    if not text:
        return ()

    candidates: set[str] = set()
    for token in _ALNUM.findall(text):
        candidates.add(token.lower())
    for run in _CJK_RUN.findall(text):
        # 优先长词，减少“总是/最近”这类无意义二字片段。
        for size in (4, 3, 2):
            if len(run) < size:
                continue
            for start in range(len(run) - size + 1):
                gram = run[start : start + size]
                if gram not in _STOPWORDS:
                    candidates.add(gram)

    ordered = sorted(candidates, key=lambda item: (-len(item), item))
    return tuple(ordered[:_MAX_KEYWORDS])
