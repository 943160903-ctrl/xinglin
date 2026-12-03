"""开放式问答用例：向量检索 → 资料约束生成 → 依据核验 → 返回引用。

覆盖 FR-021（开放式问答）、FR-023（可靠性提示）、14.8（保留资料来源）。
检索或生成失败时给出明确的降级回答，不伪造信息（FR-026 / 12.6）。
"""

from __future__ import annotations

import re

from contexts.medical_qa.application.dto import AnswerResponse, SourceCitation
from contexts.medical_qa.domain.models import RetrievedDocument
from contexts.medical_qa.domain.ports import (
    DocumentIndexPort,
    EmbeddingPort,
    LLMPort,
)
from contexts.medical_qa.domain.services.evidence_checker import LlmEvidenceChecker
from contexts.medical_qa.domain.services.rag_prompt import SYSTEM_PROMPT, RagPromptBuilder
from shared.errors import AppError
from shared.logging import get_logger

logger = get_logger(__name__)

_INSUFFICIENT_ANSWER = (
    "现有资料不足以回答这个问题。你可以补充更具体的疾病、症状、人群或场景信息；"
    "涉及具体诊疗或用药，请咨询专业医生。"
)
_RETRIEVAL_FAILED_ANSWER = "资料检索暂时不可用，请稍后再试。"
_UNSUPPORTED_NOTICE = (
    "\n\n提示：以上部分内容未能从现有资料中得到直接支持，请谨慎参考，"
    "不要将其作为确定事实。"
)
_FALLBACK_HEADER = "智能总结暂时不可用。以下是与问题相关的资料摘录，供参考：\n\n"
_MAX_FALLBACK_ITEMS = 3
_FALLBACK_CHARS = 220


class AnswerOpenQuestionUseCase:
    def __init__(
        self,
        embeddings: EmbeddingPort,
        index: DocumentIndexPort,
        llm: LLMPort,
        prompt_builder: RagPromptBuilder,
        evidence_checker: LlmEvidenceChecker,
        *,
        top_k: int = 5,
        min_score: float = 0.30,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k 必须大于 0")
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score 必须在 [0, 1] 之间")
        self._embeddings = embeddings
        self._index = index
        self._llm = llm
        self._prompt_builder = prompt_builder
        self._evidence_checker = evidence_checker
        self._top_k = top_k
        self._min_score = min_score

    def execute(
        self,
        question: str,
        *,
        graph_context: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> AnswerResponse:
        text = (question or "").strip()
        if not text:
            return AnswerResponse(
                question=question,
                answer="请输入你想咨询的大健康问题。",
                status="invalid",
            )

        try:
            vector = self._embeddings.embed_query(text)
            hits = self._index.search(vector, limit=self._top_k)
        except AppError as exc:
            logger.warning("开放式问答检索失败: %s", type(exc).__name__)
            return self._with_status(text, _RETRIEVAL_FAILED_ANSWER, "degraded")
        except Exception as exc:  # noqa: BLE001
            logger.warning("开放式问答检索异常: %s", type(exc).__name__)
            return self._with_status(text, _RETRIEVAL_FAILED_ANSWER, "degraded")

        documents = tuple(
            hit
            for hit in hits
            if hit.chunk.text.strip() and hit.score >= self._min_score
        )
        if not documents and not (graph_context and graph_context.strip()):
            logger.info("开放式问答没有达到相似度阈值的资料，图谱也没有返回上下文")
            return self._with_status(text, _INSUFFICIENT_ANSWER, "insufficient")

        citations = self._citations(documents)
        try:
            answer = self._llm.generate(
                SYSTEM_PROMPT,
                self._prompt_builder.build_user_prompt(
                    text,
                    documents,
                    graph_context=graph_context,
                    history=history,
                ),
                temperature=0.2,
            )
        except AppError as exc:
            logger.warning("开放式问答生成失败: %s", type(exc).__name__)
            return AnswerResponse(
                question=text,
                answer=self._fallback_answer(documents, graph_context=graph_context),
                status="degraded",
                citations=citations,
                evidence_status="not_checked",
                source="rag",
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("开放式问答生成异常: %s", type(exc).__name__)
            return AnswerResponse(
                question=text,
                answer=self._fallback_answer(documents, graph_context=graph_context),
                status="degraded",
                citations=citations,
                evidence_status="not_checked",
                source="rag",
            )

        citations = self._citations(documents, answer=answer)
        check = (
            self._evidence_checker.check(answer, documents) if documents else None
        )
        if check is None:
            # 只使用图谱上下文时没有可核验的文献片段，不能宣称已核验。
            status = "ok"
            evidence_status = "unchecked"
        elif check.checked and check.supported:
            status = "ok"
            evidence_status = "supported"
        elif check.checked:
            status = "partial"
            evidence_status = "unsupported"
            answer = f"{answer}{_UNSUPPORTED_NOTICE}"
            logger.info("回答存在 %d 条缺乏直接依据的结论", len(check.unsupported_claims))
        else:
            # 核验失败不能阻断回答，也不能宣称已经核验（12.5）。
            status = "ok"
            evidence_status = "unchecked"

        return AnswerResponse(
            question=text,
            answer=answer,
            status=status,
            citations=citations,
            evidence_status=evidence_status,
            source="rag",
        )

    # ---------------------------------------------------------------- 内部
    def _with_status(self, question: str, answer: str, status: str) -> AnswerResponse:
        return AnswerResponse(
            question=question,
            answer=answer,
            status=status,
            evidence_status="not_checked",
            source="rag",
        )

    def _citations(
        self,
        documents: tuple[RetrievedDocument, ...],
        *,
        answer: str | None = None,
    ) -> tuple[SourceCitation, ...]:
        selected = documents
        if answer:
            indexes = sorted(
                {
                    int(value)
                    for value in re.findall(r"\[(\d+)\]", answer)
                    if 1 <= int(value) <= len(documents)
                }
            )
            if indexes:
                selected = tuple(documents[index - 1] for index in indexes)
        return tuple(
            SourceCitation(
                source=item.chunk.source,
                page=item.chunk.page,
                chunk_id=item.chunk.chunk_id,
            )
            for item in selected
        )

    def _fallback_answer(
        self,
        documents: tuple[RetrievedDocument, ...],
        *,
        graph_context: str | None = None,
    ) -> str:
        if graph_context and graph_context.strip():
            header = "智能总结暂时不可用。以下是知识图谱检索到的相关信息：\n\n"
            return f"{header}{graph_context.strip()}"
        lines: list[str] = []
        for index, item in enumerate(documents[:_MAX_FALLBACK_ITEMS], start=1):
            chunk = item.chunk
            location = (
                f"{chunk.source}（第 {chunk.page} 页）"
                if chunk.page is not None
                else chunk.source
            )
            snippet = " ".join(chunk.text.split())
            if len(snippet) > _FALLBACK_CHARS:
                snippet = snippet[:_FALLBACK_CHARS] + "…"
            lines.append(f"【{index}】{location}：{snippet}")
        return _FALLBACK_HEADER + "\n\n".join(lines)
