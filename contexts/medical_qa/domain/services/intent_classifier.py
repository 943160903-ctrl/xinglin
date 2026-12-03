"""问题理解：规则分类 + LLM 结构化分类 + 混合策略。

规则层负责高频、明确的固定问法；LLM 层负责同义表达、开放式问题和规则
未命中的情况。LLM 失败时永远回退规则，不阻断问答（需求 12.x）。
"""

from __future__ import annotations

import json
import re
from typing import Any

from contexts.medical_qa.domain.intents import (
    FIXED_INTENTS,
    INTENT_DESCRIPTIONS,
    INTENT_ENTITY_TYPE,
    EntityType,
    Intent,
)
from contexts.medical_qa.domain.models import QuestionUnderstanding, ResolvedEntity
from contexts.medical_qa.domain.retrieval_route import RetrievalRoute
from contexts.medical_qa.domain.ports import LLMPort
from contexts.medical_qa.domain.services.entity_resolver import (
    ALL_ENTITY_TYPES,
    EntityResolver,
)
from shared.errors import AppError
from shared.logging import get_logger

logger = get_logger(__name__)


def _compile(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(patterns), re.IGNORECASE)


# ---------------------------------------------------------------- 规则模式
_SMALLTALK = _compile(r"^\s*(你好|您好|hi|hello|在吗|谢谢|再见|拜拜)[!！。.\s]*$")

_SYMPTOM_TO_DISEASE = _compile(
    r"可能.{0,4}(什么|哪些)(病|疾病)", r"是什么(病|疾病)", r"哪些(病|疾病)",
    r"对应.{0,4}(病|疾病)", r"怎么回事",
)
_DRUG_TO_DISEASE = _compile(
    r"(主要)?(治疗|治|用于|主治|对应|能治).{0,6}(什么|哪些)(病|疾病)",
    r"主治什么", r"能治什么",
)
_CHECK_TO_DISEASE = _compile(
    r"(检查|化验|检测).{0,6}(什么|哪些)(病|疾病)", r"查出.{0,4}(什么|哪些)(病|疾病)",
    r"对应.{0,4}(疾病|病)",
)
_FOOD_TO_DISEASE = _compile(
    r"(食品|食物)?.{0,4}(哪些|什么)(病|疾病)", r"与.{0,4}(病|疾病).{0,4}关系",
    r"不能和什么(一起)?吃",
)
_FOOD_RESTRICTION = _compile(
    r"不能", r"不宜", r"忌", r"避免", r"少食", r"禁忌", r"限制"
)

_FORBIDDEN_FOOD = _compile(
    r"不能吃(?!.{0,3}药)", r"忌吃(?!.{0,3}药)", r"不可以吃(?!.{0,3}药)",
    r"不宜吃(?!.{0,3}药)", r"不适合吃(?!.{0,3}药)", r"避免吃",
    r"少吃", r"忌口", r"禁忌", r"不要吃",
)
_DRUG = _compile(r"药", r"服用", r"抗生素", r"中成药")
_RECOMMENDED_FOOD = _compile(
    r"吃什么(?!药)", r"适合吃", r"推荐吃", r"宜吃", r"多吃", r"可以吃",
    r"饮食", r"食谱", r"食物", r"吃些",
)
_CHECK = _compile(r"检查", r"化验", r"检测", r"体检", r"检验", r"查什么")
_DISEASE_TO_DEPARTMENT = _compile(
    r"(挂|看|去|就诊|属于|归属|归|哪个|哪一个|什么).{0,4}(科|科室)",
    r"(科|科室).{0,2}(挂号|就诊|门诊)",
)
_DEPARTMENT_TO_DISEASE = _compile(
    r"(科|科室).{0,6}(看|治|查|诊治|负责|治疗).{0,4}(什么|哪些)(病|疾病)",
    r"(什么|哪些)(病|疾病).{0,4}(科|科室)",
)
_SYMPTOM = _compile(r"症状", r"表现", r"征兆", r"不舒服")
# “发烧了怎么办/怎么处理”不是“症状→疾病”查询，应走开放式健康建议。
_SYMPTOM_ADVICE = _compile(
    r"怎么办", r"怎么处理", r"如何处理", r"怎么缓解", r"如何缓解",
    r"怎么应对", r"如何应对", r"该注意什么", r"要注意什么", r"如何处理",
)
_COMPLICATION = _compile(r"并发症", r"合并症", r"会引发", r"会引起", r"导致什么")
_CAUSE = _compile(r"病因", r"原因", r"为什么", r"怎么引起", r"什么引起", r"诱发")
_PREVENTION = _compile(r"预防", r"防止", r"怎么避免", r"如何避免")
_TREATMENT_PERIOD = _compile(
    r"治疗周期", r"多久能好", r"多长时间", r"要多久", r"疗程", r"多久治愈",
    r"治疗多久",
)
_CURE_INFO = _compile(r"治愈率", r"能治好吗", r"可以治愈", r"治愈", r"治好", r"痊愈")
_TREATMENT = _compile(
    r"怎么治", r"如何治", r"治疗方式", r"治疗方法", r"治疗方案", r"如何治疗",
    r"怎么治疗",
)
_SUSCEPTIBLE = _compile(
    r"易感", r"哪些人", r"高发人群", r"容易得", r"易患", r"好发人群", r"什么人群",
)
_DESCRIPTION = _compile(r"是什么", r"什么是", r"介绍", r"概述", r"简介", r"基本.{0,2}信息")

_DISEASE_SPECIFIC = _compile(
    r"症状|表现|征兆", r"药", r"检查|化验|检测|体检", r"吃什么|适合吃|推荐吃|宜吃|饮食|食谱",
    r"病因|原因|怎么引起", r"预防|防止", r"治疗|多久|疗程", r"治愈|治好|痊愈",
    r"并发症|合并症", r"哪些人|易感|高发人群", r"检查",
)

#: 固定问答的模式顺序就是多意图的返回顺序。
_DISEASE_INTENT_PATTERNS: tuple[tuple[Intent, re.Pattern[str]], ...] = (
    (Intent.DISEASE_FORBIDDEN_FOOD, _FORBIDDEN_FOOD),
    (Intent.DISEASE_DRUG, _DRUG),
    (Intent.DISEASE_RECOMMENDED_FOOD, _RECOMMENDED_FOOD),
    (Intent.DISEASE_CHECK, _CHECK),
    (Intent.DISEASE_SYMPTOM, _SYMPTOM),
    (Intent.DISEASE_COMPLICATION, _COMPLICATION),
    (Intent.DISEASE_CAUSE, _CAUSE),
    (Intent.DISEASE_PREVENTION, _PREVENTION),
    (Intent.DISEASE_TREATMENT_PERIOD, _TREATMENT_PERIOD),
    (Intent.DISEASE_CURE_INFO, _CURE_INFO),
    (Intent.DISEASE_TREATMENT, _TREATMENT),
    (Intent.DISEASE_SUSCEPTIBLE, _SUSCEPTIBLE),
    (Intent.DISEASE_DEPARTMENT, _DISEASE_TO_DEPARTMENT),
    (Intent.DISEASE_DESCRIPTION, _DESCRIPTION),
)


class RuleBasedIntentClassifier:
    """基于实体类型 + 关键词的高置信度规则分类器。"""

    def __init__(self, resolver: EntityResolver) -> None:
        self._resolver = resolver

    def classify(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
    ) -> QuestionUnderstanding:
        # 规则分类不依赖历史；保留参数以兼容统一端口。
        text = question.strip()
        if not text:
            return QuestionUnderstanding(
                question=question,
                intents=(Intent.OPEN_QUESTION,),
                confidence=0.0,
                source="rule",
            )

        candidates = self._resolver.candidates(text, ALL_ENTITY_TYPES)
        entity, intents, keyword_hit = self._select(text, candidates)

        if not intents:
            if not candidates and _SMALLTALK.match(text):
                intents = [Intent.SMALLTALK]
                keyword_hit = True
            else:
                intents = [Intent.OPEN_QUESTION]
                keyword_hit = False

        if entity is not None:
            confidence = 0.9 if keyword_hit else 0.75
        elif intents == [Intent.SMALLTALK]:
            confidence = 0.9
        else:
            confidence = 0.2

        return QuestionUnderstanding(
            question=question,
            intents=tuple(dict.fromkeys(intents)),
            entity=entity,
            confidence=confidence,
            source="rule",
        )

    # ---------------------------------------------------------------- 选择
    def _select(
        self,
        text: str,
        candidates: dict[EntityType, ResolvedEntity],
    ) -> tuple[ResolvedEntity | None, list[Intent], bool]:
        disease = candidates.get(EntityType.DISEASE)
        symptom = candidates.get(EntityType.SYMPTOM)
        drug = candidates.get(EntityType.DRUG)
        food = candidates.get(EntityType.FOOD)
        check = candidates.get(EntityType.CHECK)
        department = candidates.get(EntityType.DEPARTMENT)

        # 症状 + “怎么办/怎么处理”优先走开放式健康建议，避免只返回疾病名单。
        if symptom is not None and _SYMPTOM_ADVICE.search(text):
            return symptom, [Intent.OPEN_QUESTION], True

        # 症状 → 疾病：即使“咳嗽”同时也是疾病名，也优先按症状理解
        if symptom is not None and _SYMPTOM_TO_DISEASE.search(text):
            return symptom, [Intent.SYMPTOM_DISEASE], True

        # 药品 → 疾病：仅在“治什么/用于/主治”等明确问法下
        if drug is not None and _DRUG_TO_DISEASE.search(text):
            return drug, [Intent.DRUG_DISEASE], True

        # 科室 → 疾病（“心内科看什么病” / 裸科室名）
        if department is not None and (
            text == department.name or _DEPARTMENT_TO_DISEASE.search(text)
        ):
            return (
                department,
                [Intent.DEPARTMENT_DISEASE],
                bool(_DEPARTMENT_TO_DISEASE.search(text)),
            )

        # 检查 → 疾病
        if check is not None and disease is None and _CHECK_TO_DISEASE.search(text):
            return check, [Intent.CHECK_DISEASE], True

        # 食品 → 疾病
        if food is not None and disease is None and _FOOD_TO_DISEASE.search(text):
            restricted = _FORBIDDEN_FOOD.search(text) or _FOOD_RESTRICTION.search(text)
            intent = (
                Intent.FOOD_FORBIDDEN_DISEASE
                if restricted
                else Intent.FOOD_RECOMMENDED_DISEASE
            )
            return food, [intent], True

        # 只给症状名（需求 10.2：优先返回相关疾病）。
        # “咳嗽”在图中同时是疾病和症状，这里优先按症状理解。
        if (
            symptom is not None
            and text == symptom.name
            and not _DISEASE_SPECIFIC.search(text)
        ):
            return symptom, [Intent.SYMPTOM_DISEASE], True

        if disease is not None:
            intents = [
                intent
                for intent, pattern in _DISEASE_INTENT_PATTERNS
                if pattern.search(text)
            ]
            # “不能吃什么”已经命中忌吃时，不要再追加“宜吃”。
            if Intent.DISEASE_FORBIDDEN_FOOD in intents:
                intents = [
                    intent
                    for intent in intents
                    if intent is not Intent.DISEASE_RECOMMENDED_FOOD
                ]

            # “是什么”是弱信号：只要命中了更具体的意图，就不要再加疾病描述。
            if len(intents) > 1 and Intent.DISEASE_DESCRIPTION in intents:
                intents = [
                    intent
                    for intent in intents
                    if intent is not Intent.DISEASE_DESCRIPTION
                ]
            keyword_hit = bool(intents)
            if not intents:
                intents = [Intent.DISEASE_DESCRIPTION]
            return disease, intents, keyword_hit

        if symptom is not None:
            return symptom, [Intent.SYMPTOM_DISEASE], False

        if drug is not None:
            return drug, [Intent.DRUG_DISEASE], False
        if food is not None:
            intent = (
                Intent.FOOD_FORBIDDEN_DISEASE
                if _FORBIDDEN_FOOD.search(text)
                else Intent.FOOD_RECOMMENDED_DISEASE
            )
            return food, [intent], False
        # 检查项在句中只是被提到（例如“睡眠不好会影响血压吗”）时，不能
        # 当成“检查→疾病”；只有裸检查名或明确问法才走固定问答。
        if check is not None and text == check.name:
            return check, [Intent.CHECK_DISEASE], False

        return None, [], False


class LLMIntentClassifier:
    """调用 DeepSeek 做结构化意图识别；任何失败都返回 ``None``。"""

    def __init__(self, llm: LLMPort, resolver: EntityResolver) -> None:
        self._llm = llm
        self._resolver = resolver

    def classify(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
    ) -> QuestionUnderstanding | None:
        system_prompt = self._system_prompt()
        user_prompt = question
        history_text = _format_history(history)
        if history_text:
            user_prompt = (
                "<最近对话>\n"
                f"{history_text}\n"
                "</最近对话>\n\n"
                f"当前问题：{question}"
            )
        try:
            raw = self._llm.generate(
                system_prompt,
                user_prompt,
                temperature=0.0,
                json_mode=True,
            )
        except AppError as exc:
            logger.warning("LLM 意图识别不可用: %s", type(exc).__name__)
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM 意图识别异常: %s", type(exc).__name__)
            return None

        data = _extract_json(raw)
        if data is None:
            logger.warning("LLM 意图识别返回了非 JSON 内容")
            return None
        return self._to_understanding(question, data)

    def _to_understanding(
        self,
        question: str,
        data: dict[str, Any],
    ) -> QuestionUnderstanding | None:
        raw_intents = data.get("intents")
        if not isinstance(raw_intents, list):
            return None

        try:
            route = RetrievalRoute(str(data.get("route") or "").strip())
        except ValueError:
            # 没有合法 route 时视为 LLM 结果无效，由编排层降级；
            # 绝不在这里用规则兜底选路。
            return None

        intents: list[Intent] = []
        for value in raw_intents:
            try:
                intent = Intent(str(value))
            except ValueError:
                continue
            if intent not in intents:
                intents.append(intent)
        if not intents:
            return None

        entity = self._parse_entity(question, data.get("entity"))
        fixed = [intent for intent in intents if intent in FIXED_INTENTS]
        non_fixed = [intent for intent in intents if intent not in FIXED_INTENTS]

        if entity is not None:
            fixed = [
                intent
                for intent in fixed
                if INTENT_ENTITY_TYPE[intent] == entity.entity_type
            ]
        else:
            fixed = []

        final_intents = fixed + non_fixed
        if not final_intents:
            return None

        try:
            confidence = float(data.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = min(max(confidence, 0.0), 1.0)

        return QuestionUnderstanding(
            question=question,
            intents=tuple(final_intents),
            entity=entity,
            confidence=confidence,
            source="llm",
            retrieval_route=route,
        )

    def _parse_entity(
        self,
        question: str,
        raw: Any,
    ) -> ResolvedEntity | None:
        if not isinstance(raw, dict):
            return None
        name = str(raw.get("name") or "").strip()
        type_value = str(raw.get("type") or "").strip()
        if not name or not type_value:
            return None
        try:
            entity_type = EntityType(type_value)
        except ValueError:
            return None

        resolved = self._resolver.resolve_name(name, [entity_type])
        if resolved is None:
            resolved = self._resolver.resolve(question, [entity_type])
        return resolved

    @staticmethod
    def _system_prompt() -> str:
        intent_lines = "\n".join(
            f"- {intent.value}: {description}"
            for intent, description in INTENT_DESCRIPTIONS.items()
        )
        return (
            "你是「杏林大健康 AI 问答系统」的问题理解器。"
            "请把用户问题转换为严格的 JSON，不要输出 JSON 以外的任何文字。\n"
            "可选意图如下：\n"
            f"{intent_lines}\n"
            "实体类型只能是 Disease / Symptom / Drug / Food / Check / Department 之一。"
            "实体名称必须是用户问题中明确提到的名称，禁止编造。\n"
            "如果提供了<最近对话>，只用于理解‘它/这个/那’等指代，"
            "不要回答历史问题；实体可以从最近对话中继承。\n"
            "当用户询问某药品的厂商、厂家、生产商、生产企业时，"
            "intents 必须使用 [\"drug_producer\"]，不要使用 [\"drug_disease\"]。\n"
            "当用户同时询问某疾病的药品和这些药品的厂家时，"
            "intents 使用 [\"disease_drug_producer\"]。\n"
            "必须同时给出 route，且只能是 graph / rag / hybrid 之一：\n"
            "- graph：问题有明确实体，且问的是图谱中可直接查到的结构化关系，"
            "例如症状、药品、食品、检查、科室、厂商、并发症；\n"
            "- rag：没有明确实体，或问题需要解释、建议、比较、总结、资料性回答；\n"
            "- hybrid：既有明确实体，又需要解释/补充，或你无法确定时。\n"
            "route 必须由你根据问题语义判断，不能依赖关键词映射。\n"
            "示例：问题“滋补生发片的厂商是哪些”，输出 "
            '{"intents": ["drug_producer"], '
            '"entity": {"name": "滋补生发片", "type": "Drug"}, '
            '"route": "graph", "confidence": 0.95}\n'
            "示例：问题“感冒吃什么药，这些药分别属于哪个厂家”，输出 "
            '{"intents": ["disease_drug_producer"], '
            '"entity": {"name": "感冒", "type": "Disease"}, '
            '"route": "graph", "confidence": 0.95}\n'
            "示例：问题“最近总是睡不好应该注意什么”，输出 "
            '{"intents": ["open_question"], "entity": null, '
            '"route": "rag", "confidence": 0.9}\n'
            "如果问题无法归入固定类型，intents 使用 [\"open_question\"]；"
            "问候寒暄使用 [\"smalltalk\"]。\n"
            "输出格式示例："
            '{"intents": ["disease_symptom"], '
            '"entity": {"name": "感冒", "type": "Disease"}, '
            '"route": "graph", "confidence": 0.9}\n'
            "没有实体时 entity 为 null，但 route 仍然必须给出。"
        )


class HybridIntentClassifier:
    """LLM 优先识别意图；LLM 不可用或结果无效时才回退规则。"""

    def __init__(
        self,
        rule_classifier: RuleBasedIntentClassifier,
        llm_classifier: LLMIntentClassifier | None = None,
    ) -> None:
        self._rule = rule_classifier
        self._llm = llm_classifier

    def classify(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
    ) -> QuestionUnderstanding:
        # 第一优先：所有问题先交给 LLM 做意图识别。
        if self._llm is not None:
            llm_result = self._llm.classify(question, history=history)
            if llm_result is not None and (
                llm_result.entity is not None
                or llm_result.primary_intent in (Intent.OPEN_QUESTION, Intent.SMALLTALK)
            ):
                return llm_result

        # 兜底：只有 LLM 不可用或返回无效结果时才使用规则。
        rule_result = self._rule.classify(question)

        # 药品问题在规则层只能兜底成“药品→疾病”；低置信度时要求澄清。
        if (
            rule_result.primary_intent is Intent.DRUG_DISEASE
            and rule_result.confidence < 0.85
        ):
            return QuestionUnderstanding(
                question=question,
                intents=(Intent.NEEDS_CLARIFICATION,),
                entity=rule_result.entity,
                confidence=0.0,
                source="rule",
            )

        return rule_result


def _format_history(history: list[dict[str, str]] | None) -> str:
    if not history:
        return ""
    lines: list[str] = []
    for item in history[-8:]:
        role = "用户" if item.get("role") == "user" else "助手"
        content = " ".join(str(item.get("content") or "").split())
        if content:
            lines.append(f"{role}：{content[:400]}")
    return "\n".join(lines)


def _extract_json(text: str) -> dict[str, Any] | None:
    content = text.strip()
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
