"""开放式问答的提示词构造。

提示词属于领域规则：它规定了"只能依据资料回答、必须标注来源、资料不足要
说明、不能给诊断或处方"等大健康问答边界，与技术实现无关。
"""

from __future__ import annotations

from collections.abc import Sequence

from contexts.medical_qa.domain.models import RetrievedDocument

_MAX_SOURCE_CHARS = 700

SYSTEM_PROMPT = (
    "你是杏林大健康信息咨询助手，面向企业咨询人员提供健康信息参考。"
    "请严格遵守以下规则：\n"
    "1. 只能依据<资料>和<知识图谱>中的内容回答，不得补充之外的事实或数据；\n"
    "2. 引用医学资料中的关键结论时，用 [编号] 标注资料编号；\n"
    "3. 知识图谱是结构化医学知识，可直接使用，不需要标注编号；\n"
    "4. 资料或图谱不足以回答时，明确说明“现有资料不足以回答该问题”，不要猜测；\n"
    "5. 用中文自然表达，条理清晰，控制在 400 字以内；\n"
    "6. 不给出诊断结论、处方或用药剂量，必要时提示咨询专业医生；\n"
    "7. 不要提及系统、模型、检索、向量库、Cypher 等技术细节；\n"
    "8. <最近对话>只用于理解指代，不作为事实依据；回答仍以资料/图谱为准。"
)


class RagPromptBuilder:
    def build_user_prompt(
        self,
        question: str,
        documents: Sequence[RetrievedDocument],
        graph_context: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        blocks: list[str] = []
        for index, item in enumerate(documents, start=1):
            chunk = item.chunk
            location = _location(chunk.source, chunk.page)
            text = _truncate(chunk.text.strip(), _MAX_SOURCE_CHARS)
            blocks.append(f"[{index}] 来源：{location}\n{text}")
        sources = "\n\n".join(blocks) if blocks else "（无可用资料）"

        sections: list[str] = []
        history_text = _format_history(history)
        if history_text:
            sections.append(f"<最近对话>\n{history_text}\n</最近对话>")
        if graph_context and graph_context.strip():
            sections.append(f"<知识图谱>\n{graph_context.strip()}\n</知识图谱>")
        sections.append(f"<资料>\n{sources}\n</资料>")
        sections.append(f"问题：{question.strip()}")
        return "\n\n".join(sections)


def _format_history(history: list[dict[str, str]] | None) -> str:
    if not history:
        return ""
    lines: list[str] = []
    for item in history[-8:]:
        role = "用户" if item.get("role") == "user" else "助手"
        content = " ".join(str(item.get("content") or "").split())
        if content:
            lines.append(f"{role}：{content[:300]}")
    return "\n".join(lines)


def _location(source: str, page: int | None) -> str:
    return f"{source}（第 {page} 页）" if page is not None else source


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"
