"""LLM 复合问题拆解。

只判断“是否包含多个独立健康查询”，不负责具体意图识别。
拆解失败或返回无效时返回空列表，由原单问题链路兜底。
"""

from __future__ import annotations

import json

from contexts.medical_qa.domain.ports import LLMPort

_SYSTEM_PROMPT = """你是健康问答系统的问题拆解器。

判断用户问题是否包含两个或以上彼此独立的健康查询对象。
只有“多个不同实体/多个独立问题”才拆分；
同一个实体的多个属性不要拆，例如“高血压的症状和用药”不要拆。

只输出 JSON：
{
  "compound": true,
  "questions": ["子问题1", "子问题2"]
}

如果只有一个查询对象：
{"compound": false, "questions": []}

示例：
问题：百日咳和苯中毒的症状
输出：{"compound": true, "questions": ["百日咳有哪些症状？", "苯中毒有哪些症状？"]}

问题：高血压有什么症状？
输出：{"compound": false, "questions": []}

问题：高血压的症状和用药
输出：{"compound": false, "questions": []}
"""


class CompoundQuestionPlanner:
    def __init__(self, llm: LLMPort, *, max_questions: int = 4) -> None:
        self._llm = llm
        self._max_questions = max_questions

    def plan(self, question: str) -> list[str]:
        text = (question or "").strip()
        if not text:
            return []
        try:
            raw = self._llm.generate(
                _SYSTEM_PROMPT,
                text,
                temperature=0.0,
                json_mode=True,
            )
        except Exception:  # noqa: BLE001 - 拆解失败回退单问题
            return []

        data = _extract_json(raw)
        if not isinstance(data, dict) or not data.get("compound"):
            return []

        raw_questions = data.get("questions")
        if not isinstance(raw_questions, list):
            return []

        questions: list[str] = []
        for item in raw_questions:
            value = str(item).strip()
            if value and value not in questions:
                questions.append(value)
            if len(questions) >= self._max_questions:
                break

        return questions if len(questions) >= 2 else []


def _extract_json(text: str) -> dict | None:
    content = (text or "").strip()
    if content.startswith("```"):
        lines = content.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        content = "\n".join(lines).strip()

    start = content.find("{")
    end = content.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(content[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
