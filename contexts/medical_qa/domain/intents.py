"""大健康问答的意图与实体类型定义。"""

from __future__ import annotations

from enum import Enum


class EntityType(str, Enum):
    """与 Neo4j 标签保持一致。"""

    DISEASE = "Disease"
    SYMPTOM = "Symptom"
    DRUG = "Drug"
    FOOD = "Food"
    CHECK = "Check"
    DEPARTMENT = "Department"


class Intent(str, Enum):
    """需求文档第 9 章的 18 类固定问答 + 科室扩展 + 开放式问题 + 寒暄。"""

    # 18 类固定问答
    DISEASE_SYMPTOM = "disease_symptom"                    # 1 疾病—症状
    SYMPTOM_DISEASE = "symptom_disease"                    # 2 症状—疾病
    DISEASE_CAUSE = "disease_cause"                        # 3 疾病—病因
    DISEASE_PREVENTION = "disease_prevention"              # 4 疾病—预防
    DISEASE_TREATMENT_PERIOD = "disease_treatment_period"  # 5 疾病—治疗周期
    DISEASE_TREATMENT = "disease_treatment"                # 6 疾病—治疗方式
    DISEASE_CURE_INFO = "disease_cure_info"                # 7 疾病—治愈相关
    DISEASE_SUSCEPTIBLE = "disease_susceptible"            # 8 疾病—易感人群
    DISEASE_DESCRIPTION = "disease_description"            # 9 疾病—描述
    DISEASE_COMPLICATION = "disease_complication"          # 10 疾病—并发症
    DISEASE_FORBIDDEN_FOOD = "disease_forbidden_food"      # 11 疾病—忌吃食品
    DISEASE_RECOMMENDED_FOOD = "disease_recommended_food"  # 12 疾病—宜吃食品
    FOOD_FORBIDDEN_DISEASE = "food_forbidden_disease"      # 13 食品—疾病（限制）
    FOOD_RECOMMENDED_DISEASE = "food_recommended_disease"  # 14 食品—疾病（推荐）
    DISEASE_DRUG = "disease_drug"                          # 15 疾病—药品
    DRUG_DISEASE = "drug_disease"                          # 16 药品—疾病
    DISEASE_CHECK = "disease_check"                        # 17 疾病—检查
    CHECK_DISEASE = "check_disease"                        # 18 检查—疾病

    # 需求 8.1.2 / 14.7 的科室扩展
    DISEASE_DEPARTMENT = "disease_department"              # 疾病—就诊科室
    DEPARTMENT_DISEASE = "department_disease"              # 科室—诊治疾病

    # 药品扩展
    DRUG_PRODUCER = "drug_producer"                        # 药品—生产厂商
    DISEASE_DRUG_PRODUCER = "disease_drug_producer"        # 疾病—药品—生产厂商

    # 非固定类型
    OPEN_QUESTION = "open_question"
    SMALLTALK = "smalltalk"
    NEEDS_CLARIFICATION = "needs_clarification"


FIXED_INTENTS: frozenset[Intent] = frozenset(
    intent
    for intent in Intent
    if intent not in (
        Intent.OPEN_QUESTION,
        Intent.SMALLTALK,
        Intent.NEEDS_CLARIFICATION,
    )
)


#: 每个固定意图所要求的实体类型。
INTENT_ENTITY_TYPE: dict[Intent, EntityType] = {
    Intent.DISEASE_SYMPTOM: EntityType.DISEASE,
    Intent.SYMPTOM_DISEASE: EntityType.SYMPTOM,
    Intent.DISEASE_CAUSE: EntityType.DISEASE,
    Intent.DISEASE_PREVENTION: EntityType.DISEASE,
    Intent.DISEASE_TREATMENT_PERIOD: EntityType.DISEASE,
    Intent.DISEASE_TREATMENT: EntityType.DISEASE,
    Intent.DISEASE_CURE_INFO: EntityType.DISEASE,
    Intent.DISEASE_SUSCEPTIBLE: EntityType.DISEASE,
    Intent.DISEASE_DESCRIPTION: EntityType.DISEASE,
    Intent.DISEASE_COMPLICATION: EntityType.DISEASE,
    Intent.DISEASE_FORBIDDEN_FOOD: EntityType.DISEASE,
    Intent.DISEASE_RECOMMENDED_FOOD: EntityType.DISEASE,
    Intent.FOOD_FORBIDDEN_DISEASE: EntityType.FOOD,
    Intent.FOOD_RECOMMENDED_DISEASE: EntityType.FOOD,
    Intent.DISEASE_DRUG: EntityType.DISEASE,
    Intent.DRUG_DISEASE: EntityType.DRUG,
    Intent.DRUG_PRODUCER: EntityType.DRUG,
    Intent.DISEASE_DRUG_PRODUCER: EntityType.DISEASE,
    Intent.DISEASE_CHECK: EntityType.DISEASE,
    Intent.CHECK_DISEASE: EntityType.CHECK,
    Intent.DISEASE_DEPARTMENT: EntityType.DISEASE,
    Intent.DEPARTMENT_DISEASE: EntityType.DEPARTMENT,
}


#: 供 LLM 提示词使用的中文说明。
INTENT_DESCRIPTIONS: dict[Intent, str] = {
    Intent.DISEASE_SYMPTOM: "查询某种疾病有哪些症状",
    Intent.SYMPTOM_DISEASE: "查询某个症状可能对应哪些疾病",
    Intent.DISEASE_CAUSE: "查询疾病的病因/原因",
    Intent.DISEASE_PREVENTION: "查询疾病如何预防",
    Intent.DISEASE_TREATMENT_PERIOD: "查询疾病治疗周期/需要多长时间",
    Intent.DISEASE_TREATMENT: "查询疾病如何治疗/治疗方式",
    Intent.DISEASE_CURE_INFO: "查询疾病治愈概率/能否治好",
    Intent.DISEASE_SUSCEPTIBLE: "查询疾病易感人群/哪些人容易得",
    Intent.DISEASE_DESCRIPTION: "查询疾病基本描述/疾病是什么",
    Intent.DISEASE_COMPLICATION: "查询疾病可能产生的并发症",
    Intent.DISEASE_FORBIDDEN_FOOD: "查询疾病忌吃/不能吃/不适合吃的食品",
    Intent.DISEASE_RECOMMENDED_FOOD: "查询疾病宜吃/推荐吃的食品",
    Intent.FOOD_FORBIDDEN_DISEASE: "查询某食品与哪些疾病存在限制/禁忌关系",
    Intent.FOOD_RECOMMENDED_DISEASE: "查询某食品与哪些疾病存在推荐关系",
    Intent.DISEASE_DRUG: "查询疾病可以使用或常用的药品",
    Intent.DRUG_DISEASE: "查询某药品主要用于哪些疾病",
    Intent.DRUG_PRODUCER: "查询某药品的生产厂商、厂家、生产商或生产企业",
    Intent.DISEASE_DRUG_PRODUCER: "查询某疾病的药品以及这些药品的生产厂商",
    Intent.DISEASE_CHECK: "查询疾病需要做哪些检查",
    Intent.CHECK_DISEASE: "查询某项检查可能对应哪些疾病",
    Intent.DISEASE_DEPARTMENT: "查询某种疾病应该挂哪个科室/属于哪个科室",
    Intent.DEPARTMENT_DISEASE: "查询某个科室可以诊治哪些疾病",
    Intent.OPEN_QUESTION: "无法归入上述固定类型的开放式健康问题",
    Intent.SMALLTALK: "问候、寒暄或与健康无关的简单对话",
}


#: 面向用户/日志的中文短标签。
INTENT_LABELS: dict[Intent, str] = {
    Intent.DISEASE_SYMPTOM: "疾病症状",
    Intent.SYMPTOM_DISEASE: "症状对应疾病",
    Intent.DISEASE_CAUSE: "疾病病因",
    Intent.DISEASE_PREVENTION: "疾病预防",
    Intent.DISEASE_TREATMENT_PERIOD: "治疗周期",
    Intent.DISEASE_TREATMENT: "治疗方式",
    Intent.DISEASE_CURE_INFO: "治愈情况",
    Intent.DISEASE_SUSCEPTIBLE: "易感人群",
    Intent.DISEASE_DESCRIPTION: "疾病描述",
    Intent.DISEASE_COMPLICATION: "并发症",
    Intent.DISEASE_FORBIDDEN_FOOD: "忌吃食品",
    Intent.DISEASE_RECOMMENDED_FOOD: "宜吃食品",
    Intent.FOOD_FORBIDDEN_DISEASE: "食品限制关系",
    Intent.FOOD_RECOMMENDED_DISEASE: "食品推荐关系",
    Intent.DISEASE_DRUG: "疾病相关药品",
    Intent.DRUG_DISEASE: "药品对应疾病",
    Intent.DRUG_PRODUCER: "药品厂商",
    Intent.DISEASE_DRUG_PRODUCER: "疾病药品及厂商",
    Intent.DISEASE_CHECK: "疾病检查项目",
    Intent.CHECK_DISEASE: "检查对应疾病",
    Intent.DISEASE_DEPARTMENT: "就诊科室",
    Intent.DEPARTMENT_DISEASE: "科室诊治疾病",
    Intent.OPEN_QUESTION: "开放式问题",
    Intent.SMALLTALK: "寒暄",
}

