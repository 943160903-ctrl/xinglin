from contexts.medical_qa.domain.models import DocumentChunk, RetrievedDocument
from contexts.medical_qa.domain.services.rag_prompt import RagPromptBuilder


def _hit(text: str, *, page: int | None = 2) -> RetrievedDocument:
    return RetrievedDocument(
        chunk=DocumentChunk("c1", text, "资料.pdf", page),
        score=0.9,
    )


def test_prompt_contains_numbered_sources_and_question() -> None:
    prompt = RagPromptBuilder().build_user_prompt(
        "高血压饮食要注意什么？",
        [_hit("限制食盐摄入。"), _hit("多吃蔬菜。", page=None)],
    )

    assert "[1] 来源：资料.pdf（第 2 页）" in prompt
    assert "[2] 来源：资料.pdf" in prompt
    assert "限制食盐摄入。" in prompt
    assert "问题：高血压饮食要注意什么？" in prompt


def test_long_source_is_truncated() -> None:
    prompt = RagPromptBuilder().build_user_prompt("问题", [_hit("甲" * 900)])

    assert "甲" * 700 + "…" in prompt
    assert "甲" * 701 not in prompt


def test_empty_documents_still_builds_prompt() -> None:
    prompt = RagPromptBuilder().build_user_prompt("问题", [])

    assert "（无可用资料）" in prompt
    assert "问题：问题" in prompt


def test_graph_context_is_included_before_documents() -> None:
    prompt = RagPromptBuilder().build_user_prompt(
        "最近总是很累",
        [_hit("资料内容")],
        graph_context="乏力 → 慢性疲劳综合征",
    )

    assert "<知识图谱>" in prompt
    assert "乏力 → 慢性疲劳综合征" in prompt
    assert prompt.index("<知识图谱>") < prompt.index("<资料>")
