"""统一问答 Agent（LangGraph）。

编排原则：**每一个健康问题都同时经过 Neo4j 图谱检索和向量库检索**。
- 有明确实体：图谱执行对应的结构化关系查询；
- 没有实体：图谱按问题关键词检索实体及少量关系；
- 向量库始终检索，并生成带资料引用的回答；
- 两边都有结果时合并，图谱失败或资料失败都不影响另一边；
- 只有寒暄不触发检索。

图谱固定问答和 RAG 开放式问答仍然是两个独立用例，本模块只做编排。
"""

from __future__ import annotations

from dataclasses import replace
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from contexts.medical_qa.application.dto import AnswerResponse
from contexts.medical_qa.application.services.compound_question_planner import (
    CompoundQuestionPlanner,
)
from contexts.medical_qa.application.services.question_guard import QuestionGuard
from contexts.medical_qa.application.use_cases.answer_fixed_question import (
    AnswerFixedQuestionUseCase,
)
from contexts.medical_qa.application.use_cases.answer_open_question import (
    AnswerOpenQuestionUseCase,
)
from contexts.medical_qa.domain.intents import EntityType, Intent
from contexts.medical_qa.domain.models import QuestionUnderstanding
from contexts.medical_qa.domain.retrieval_route import RetrievalRoute
from contexts.medical_qa.domain.ports import IntentClassifierPort
from contexts.medical_qa.domain.services.graph_search import KnowledgeGraphSearcher
from contexts.medical_qa.domain.services.nl2cypher import Nl2CypherService
from shared.logging import get_logger

logger = get_logger(__name__)

_EMPTY_QUESTION_ANSWER = "请输入你想咨询的大健康问题。"
_ALL_FAILED_ANSWER = "问答服务暂时不可用，请稍后再试。"
_DEGRADED_ANSWER = "智能问答服务暂时不可用，请稍后再试。"
_GRAPH_EMPTY_ANSWER = "没有找到与问题匹配的知识图谱信息。"
_CLARIFY_ANSWER = (
    "这个药品问题还不够明确：您是想查询它主要用于哪些疾病，"
    "还是想查询它的生产厂商？请补充一下，我再为您查询。"
)
_SUPPLEMENT_HEADER = "\n\n补充说明：\n"

#: 没有明确固定意图时，按实体类型至少执行一条结构化查询。
_ENTITY_FALLBACK_INTENT: dict[EntityType, Intent] = {
    EntityType.DISEASE: Intent.DISEASE_DESCRIPTION,
    EntityType.SYMPTOM: Intent.SYMPTOM_DISEASE,
    EntityType.DRUG: Intent.DRUG_DISEASE,
    EntityType.FOOD: Intent.FOOD_RECOMMENDED_DISEASE,
    EntityType.CHECK: Intent.CHECK_DISEASE,
    EntityType.DEPARTMENT: Intent.DEPARTMENT_DISEASE,
}

_USABLE_STATUSES = frozenset({"ok", "partial"})

# RAG 正文已经明确说“资料不足”时，即使状态是 ok/partial，也不能拼到图谱答案后面。
_RAG_INSUFFICIENT_MARKERS = (
    "现有资料不足以回答",
    "资料中未",
    "资料未涉及",
    "未提及",
    "无法据此",
    "没有找到足够",
)


def _rag_adds_value(rag: AnswerResponse | None) -> bool:
    """只有真正有依据的 RAG 结果才作为图谱答案的补充。"""
    if rag is None or rag.status not in _USABLE_STATUSES:
        return False
    if not rag.citations:
        return False
    if rag.evidence_status in {"unsupported", "not_checked", "unchecked"}:
        return False
    answer = (rag.answer or "").strip()
    if any(marker in answer for marker in _RAG_INSUFFICIENT_MARKERS):
        return False
    return True


class QAState(TypedDict, total=False):
    question: str
    history: list[dict[str, str]]
    understanding: QuestionUnderstanding
    classification_failed: bool
    retrieval_route: str
    graph_attempted: bool
    rag_attempted: bool
    graph_response: AnswerResponse
    rag_response: AnswerResponse
    final: AnswerResponse


class AnswerQuestionUseCase:
    def __init__(
        self,
        classifier: IntentClassifierPort | None,
        fixed_qa: AnswerFixedQuestionUseCase,
        open_qa: AnswerOpenQuestionUseCase,
        graph_searcher: KnowledgeGraphSearcher,
        nl2cypher: Nl2CypherService | None = None,
        compound_planner: CompoundQuestionPlanner | None = None,
    ) -> None:
        self._classifier = classifier
        self._fixed_qa = fixed_qa
        self._open_qa = open_qa
        self._graph_searcher = graph_searcher
        self._nl2cypher = nl2cypher
        self._compound_planner = compound_planner
        self._graph = self._build_graph()

    def execute(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
    ) -> AnswerResponse:
        text = (question or "").strip()
        if not text:
            return AnswerResponse(
                question=question,
                answer=_EMPTY_QUESTION_ANSWER,
                status="invalid",
            )
        guarded = QuestionGuard().check(text)
        if guarded is not None:
            return guarded

        recent_history = list(history or [])[-8:]

        # 复合问题先由 LLM 拆解，再复用单问题链路；拆解失败则走原链路。
        if self._compound_planner is not None:
            sub_questions = self._compound_planner.plan(text)
            if len(sub_questions) >= 2:
                return self._execute_compound(text, sub_questions, recent_history)

        return self._execute_single(text, recent_history)

    def _execute_single(
        self,
        text: str,
        history: list[dict[str, str]] | None = None,
    ) -> AnswerResponse:
        """执行一个已经拆好的单问题。"""
        guarded = QuestionGuard().check(text)
        if guarded is not None:
            return guarded

        try:
            final_state = self._graph.invoke(
                {"question": text, "history": list(history or [])}
            )
        except Exception as exc:  # noqa: BLE001 - Agent 异常不能直接暴露给用户
            logger.warning("问答编排异常: %s", type(exc).__name__)
            return AnswerResponse(
                question=text,
                answer=_ALL_FAILED_ANSWER,
                status="degraded",
                source="agent",
            )
        final = final_state.get("final")
        if final is None:  # 理论上不会发生
            return AnswerResponse(
                question=text,
                answer=_ALL_FAILED_ANSWER,
                status="degraded",
                source="agent",
            )
        return final

    def _execute_compound(
        self,
        question: str,
        sub_questions: list[str],
        history: list[dict[str, str]] | None = None,
    ) -> AnswerResponse:
        responses = [
            self._execute_single(item, history) for item in sub_questions
        ]

        sections: list[str] = []
        intents: list[str] = []
        citations = []
        seen_citations: set[tuple[str, int | None, str]] = set()
        confidence = 0.0

        for index, (sub_question, response) in enumerate(
            zip(sub_questions, responses), start=1
        ):
            confidence += response.confidence
            for intent in response.intents:
                if intent not in intents:
                    intents.append(intent)
            for citation in response.citations:
                key = (citation.source, citation.page, citation.chunk_id)
                if key not in seen_citations:
                    seen_citations.add(key)
                    citations.append(citation)

            if response.answer.strip():
                label = response.entity or f"问题 {index}"
                sections.append(f"【{label}】\n{response.answer.strip()}")

        if not sections:
            return AnswerResponse(
                question=question,
                answer=_ALL_FAILED_ANSWER,
                status="degraded",
                intents=tuple(intents),
                source="compound",
            )

        statuses = [item.status for item in responses]
        if all(item == "ok" for item in statuses):
            status = "ok"
        elif any(item in ("ok", "partial") for item in statuses):
            status = "partial"
        else:
            status = "degraded"

        return AnswerResponse(
            question=question,
            answer="\n\n".join(sections),
            status=status,
            intents=tuple(intents),
            confidence=confidence / max(len(responses), 1),
            source="compound",
            citations=tuple(citations),
            evidence_status="not_checked",
        )

    # ---------------------------------------------------------------- 图
    def _build_graph(self):
        graph = StateGraph(QAState)
        graph.add_node("classify", self._classify)
        graph.add_node("clarify", self._clarify)
        graph.add_node("degraded", self._degraded)
        graph.add_node("graph", self._run_graph)
        graph.add_node("rag", self._run_rag)
        graph.add_node("compose", self._compose)

        graph.add_edge(START, "classify")
        graph.add_conditional_edges(
            "classify",
            self._route,
            {
                "smalltalk": "compose",
                "clarify": "clarify",
                "degraded": "degraded",
                "graph": "graph",
                "rag": "rag",
                "hybrid": "graph",
            },
        )
        graph.add_conditional_edges(
            "graph",
            self._after_graph,
            {
                "rag": "rag",
                "compose": "compose",
            },
        )
        graph.add_edge("clarify", END)
        graph.add_edge("degraded", END)
        graph.add_edge("rag", "compose")
        graph.add_edge("compose", END)
        return graph.compile()

    # ---------------------------------------------------------------- 节点
    def _classify(self, state: QAState) -> dict:
        if self._classifier is None:
            return {"classification_failed": True}

        try:
            understanding = self._classifier.classify(
                state["question"],
                history=state.get("history"),
            )
        except TypeError:
            understanding = self._classifier.classify(state["question"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("意图识别失败: %s", type(exc).__name__)
            return {"classification_failed": True}

        if understanding is None:
            return {"classification_failed": True}

        route = understanding.retrieval_route
        if route is None:
            return {"classification_failed": True}

        return {
            "understanding": understanding,
            "retrieval_route": route.value,
        }

    @staticmethod
    def _route(state: QAState) -> str:
        if state.get("classification_failed"):
            return "degraded"

        understanding = state["understanding"]
        if understanding.primary_intent is Intent.SMALLTALK:
            return "smalltalk"
        if understanding.primary_intent is Intent.NEEDS_CLARIFICATION:
            return "clarify"

        route = state.get("retrieval_route")
        if route in {
            RetrievalRoute.GRAPH.value,
            RetrievalRoute.RAG.value,
            RetrievalRoute.HYBRID.value,
        }:
            return route
        return "degraded"

    @staticmethod
    def _after_graph(state: QAState) -> str:
        if state.get("retrieval_route") == RetrievalRoute.HYBRID.value:
            return "rag"
        return "compose"

    @staticmethod
    def _degraded(state: QAState) -> dict:
        return {
            "final": AnswerResponse(
                question=state["question"],
                answer=_DEGRADED_ANSWER,
                status="degraded",
                source="agent",
            )
        }

    def _clarify(self, state: QAState) -> dict:
        return {
            "final": AnswerResponse(
                question=state["question"],
                answer=_CLARIFY_ANSWER,
                status="ok",
                intents=(Intent.NEEDS_CLARIFICATION.value,),
                entity=(
                    state["understanding"].entity.name
                    if state["understanding"].entity is not None
                    else None
                ),
                confidence=0.0,
                source="rule",
            )
        }

    def _run_graph(self, state: QAState) -> dict:
        understanding = state["understanding"]
        question = state["question"]

        if understanding.entity is not None:
            target = understanding
            if not target.fixed_intents:
                fallback = _ENTITY_FALLBACK_INTENT.get(target.entity.entity_type)
                if fallback is not None:
                    target = replace(
                        target,
                        intents=(fallback,),
                        source=f"{target.source}+entity",
                    )
            if target.fixed_intents:
                response = self._fixed_qa.answer(target, question=question)
                if response.status == "ok":
                    logger.info(
                        "图谱结构化检索命中 entity=%s intents=%s",
                        response.entity,
                        ",".join(response.intents),
                    )
                    return {"graph_attempted": True, "graph_response": response}

        # 没有实体，或实体没有结构化数据：让大模型生成只读 Cypher 查图谱。
        if self._nl2cypher is not None:
            graph_result = self._nl2cypher.query(question)
            formatted = Nl2CypherService.format(graph_result)
            if formatted:
                return {
                    "graph_attempted": True,
                    "graph_response": AnswerResponse(
                        question=question,
                        answer=formatted,
                        status="partial",
                        intents=("graph_query",),
                        confidence=0.6,
                        source="graph_llm",
                    ),
                }

        # NL2Cypher 无结果时，退回到关键词图谱检索。
        result = self._graph_searcher.search(question)
        if not result.is_empty:
            return {
                "graph_attempted": True,
                "graph_response": AnswerResponse(
                    question=question,
                    answer=KnowledgeGraphSearcher.format(result),
                    status="partial",
                    intents=("graph_search",),
                    confidence=0.5,
                    source="graph_search",
                ),
            }
        return {"graph_attempted": True}

    def _run_rag(self, state: QAState) -> dict:
        graph = state.get("graph_response")
        graph_context = (
            graph.answer
            if graph is not None and graph.source in ("graph_llm", "graph_search")
            else None
        )
        try:
            response = self._open_qa.execute(
                state["question"],
                graph_context=graph_context,
                history=state.get("history"),
            )
        except TypeError:
            # 兼容只接受 question/graph_context 的降级实现。
            response = self._open_qa.execute(
                state["question"],
                graph_context=graph_context,
            )
        return {"rag_attempted": True, "rag_response": response}

    @staticmethod
    def _with_route(response: AnswerResponse, route: RetrievalRoute) -> AnswerResponse:
        return replace(response, retrieval_route=route.value)

    def _compose(self, state: QAState) -> dict:
        route = state.get("retrieval_route")
        question = state["question"]

        understanding = state.get("understanding")
        if (
            understanding is not None
            and understanding.primary_intent is Intent.SMALLTALK
        ):
            return self._compose_hybrid(state)

        # RAG 单路：严格不读取图谱结果，也不补查图谱。
        if route == RetrievalRoute.RAG.value:
            rag = state.get("rag_response")
            if rag is not None:
                return {"final": self._with_route(rag, RetrievalRoute.RAG)}
            return {
                "final": AnswerResponse(
                    question=question,
                    answer=_DEGRADED_ANSWER,
                    status="degraded",
                    source="rag",
                    retrieval_route=RetrievalRoute.RAG.value,
                )
            }

        # 图谱单路：严格不读取 RAG，也不补查向量库。
        if route == RetrievalRoute.GRAPH.value:
            graph = state.get("graph_response")
            if graph is not None and graph.status in _USABLE_STATUSES:
                return {"final": self._with_route(graph, RetrievalRoute.GRAPH)}
            return {
                "final": AnswerResponse(
                    question=question,
                    answer=_GRAPH_EMPTY_ANSWER,
                    status="insufficient",
                    source="graph",
                    retrieval_route=RetrievalRoute.GRAPH.value,
                )
            }

        result = self._compose_hybrid(state)
        final = result.get("final")
        if final is not None:
            result["final"] = self._with_route(
                final,
                RetrievalRoute.HYBRID,
            )
        return result

    def _compose_hybrid(self, state: QAState) -> dict:
        understanding = state["understanding"]
        question = state["question"]

        if understanding.primary_intent is Intent.SMALLTALK:
            return {
                "final": self._fixed_qa.answer(understanding, question=question)
            }

        graph = state.get("graph_response")
        rag = state.get("rag_response")
        graph_usable = graph is not None and graph.status in _USABLE_STATUSES
        rag_usable = rag is not None and rag.status in _USABLE_STATUSES

        if graph_usable:
            if graph.source in ("graph_llm", "graph_search"):
                # 这类图谱结果已经是“检索上下文”，优先采用 RAG 的综合回答；
                # 只有 RAG 不可用时才回退到原始图谱结果，保持开放式问答行为。
                if rag is not None and rag.status in _USABLE_STATUSES:
                    return {
                        "final": AnswerResponse(
                            question=question,
                            answer=rag.answer,
                            status=rag.status,
                            intents=graph.intents,
                            entity=rag.entity,
                            confidence=understanding.confidence,
                            source="hybrid",
                            citations=rag.citations,
                            evidence_status=rag.evidence_status,
                        )
                    }
                return {"final": graph}

            if _rag_adds_value(rag):
                answer = f"{graph.answer}{_SUPPLEMENT_HEADER}{rag.answer}"
                return {
                    "final": AnswerResponse(
                        question=question,
                        answer=answer,
                        status="partial" if rag.status == "partial" else "ok",
                        intents=graph.intents,
                        entity=graph.entity,
                        confidence=understanding.confidence,
                        source="hybrid",
                        citations=rag.citations,
                        evidence_status=rag.evidence_status,
                    )
                }

            # RAG 没有直接依据时，只返回图谱答案，不显示无关文献。
            return {"final": graph}

        if rag_usable:
            return {"final": rag}

        # 两边都没有正面结果时，优先返回 RAG 的资料不足/降级提示。
        if rag is not None:
            return {"final": rag}
        if graph is not None:
            return {"final": graph}

        return {
            "final": AnswerResponse(
                question=question,
                answer=_ALL_FAILED_ANSWER,
                status="degraded",
                source="agent",
            )
        }
