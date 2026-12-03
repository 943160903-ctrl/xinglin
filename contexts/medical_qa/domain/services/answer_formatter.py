"""把结构化图谱结果格式化为用户可读的中文回答。

这是确定性模板回答，不依赖 LLM，因此 LLM 不可用时仍能返回基础答案
（FR-026 / ACC-012）。
"""

from __future__ import annotations

from contexts.medical_qa.domain.intents import INTENT_LABELS, Intent
from contexts.medical_qa.domain.models import FixedQuestionResult, IntentResult

_MAX_ITEMS = 8
_MAX_CHARS = 300

_MEDICAL_ADVICE_INTENTS = frozenset(
    {
        Intent.DISEASE_DRUG,
        Intent.DRUG_DISEASE,
        Intent.DISEASE_TREATMENT,
        Intent.DISEASE_CURE_INFO,
        Intent.DISEASE_TREATMENT_PERIOD,
    }
)

_DISCLAIMER = "提示：以上为健康信息参考，不构成诊断或处方；如有不适请咨询专业医生。"


class FixedAnswerFormatter:
    def format(self, result: FixedQuestionResult) -> str:
        if not result.results:
            return "暂时无法从知识库生成回答。"

        multiple = len(result.results) > 1
        sections: list[str] = []
        for item in result.results:
            text = self._format_one(item)
            if multiple:
                text = f"【{INTENT_LABELS[item.intent]}】{text}"
            sections.append(text)

        answer = "\n".join(sections)
        if any(item.intent in _MEDICAL_ADVICE_INTENTS for item in result.results):
            answer = f"{answer}\n\n{_DISCLAIMER}"
        return answer

    # ---------------------------------------------------------------- 单条
    def _format_one(self, result: IntentResult) -> str:
        entity = result.entity.name
        if result.is_empty:
            label = INTENT_LABELS[result.intent]
            return f"知识库中暂未找到与「{entity}」相关的{label}信息。"

        items = _join_items(result.values)
        value = _truncate(result.values[0]) if result.values else ""
        intent = result.intent

        if intent is Intent.DISEASE_SYMPTOM:
            return f"{entity}的常见症状包括：{items}。"
        if intent is Intent.SYMPTOM_DISEASE:
            return f"若出现「{entity}」，可考虑以下相关疾病：{items}。"
        if intent is Intent.DISEASE_CAUSE:
            return f"{entity}的常见病因：{value}"
        if intent is Intent.DISEASE_PREVENTION:
            return f"{entity}的预防措施：{value}"
        if intent is Intent.DISEASE_TREATMENT_PERIOD:
            return f"{entity}的常见治疗周期约为：{value}。"
        if intent is Intent.DISEASE_TREATMENT:
            return f"{entity}的常见治疗方式包括：{items}。"
        if intent is Intent.DISEASE_CURE_INFO:
            return f"{entity}的治愈相关信息：{value}。"
        if intent is Intent.DISEASE_SUSCEPTIBLE:
            return f"{entity}的易感人群：{value}。"
        if intent is Intent.DISEASE_DESCRIPTION:
            return f"{entity}的基本描述：{value}"
        if intent is Intent.DISEASE_COMPLICATION:
            return f"{entity}可能出现的并发症包括：{items}。"
        if intent is Intent.DISEASE_FORBIDDEN_FOOD:
            return f"{entity}患者建议避免或少吃：{items}。"
        if intent is Intent.DISEASE_RECOMMENDED_FOOD:
            return f"{entity}患者可适当多吃：{items}。"
        if intent is Intent.FOOD_FORBIDDEN_DISEASE:
            return f"「{entity}」在以下疾病中通常建议限制：{items}。"
        if intent is Intent.FOOD_RECOMMENDED_DISEASE:
            return f"「{entity}」在以下疾病中通常被推荐：{items}。"
        if intent is Intent.DISEASE_DRUG:
            return f"{entity}相关药品包括：{items}。药品使用请遵医嘱。"
        if intent is Intent.DRUG_DISEASE:
            return f"「{entity}」常用于以下疾病：{items}。"
        if intent is Intent.DRUG_PRODUCER:
            return f"「{entity}」的生产厂商包括：{items}。"
        if intent is Intent.DISEASE_DRUG_PRODUCER:
            return f"{entity}相关药品及生产厂商包括：{items}。"
        if intent is Intent.DISEASE_CHECK:
            return f"{entity}相关检查项目包括：{items}。"
        if intent is Intent.CHECK_DISEASE:
            return f"「{entity}」可能涉及以下疾病：{items}。"
        if intent is Intent.DISEASE_DEPARTMENT:
            return f"{entity}通常可就诊科室：{items}。具体以医院分诊为准。"
        if intent is Intent.DEPARTMENT_DISEASE:
            return f"「{entity}」可诊治的疾病包括：{items}。"
        return f"{entity}：{items}"


def _join_items(values: tuple[str, ...]) -> str:
    shown = [_truncate(item, 60) for item in values[:_MAX_ITEMS]]
    text = "、".join(shown)
    if len(values) > _MAX_ITEMS:
        text += f" 等 {len(values)} 项"
    return text


def _truncate(text: str, limit: int = _MAX_CHARS) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[:limit] + "……"
