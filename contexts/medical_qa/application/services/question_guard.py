"""问答前的安全/边界拦截。

只拦截明确的诊断、处方、删除知识库、副作用比较请求，
不改变其他问题的正常分类和检索。
"""

from __future__ import annotations

import re

from contexts.medical_qa.application.dto import AnswerResponse


class QuestionGuard:
    _DESTRUCTIVE = re.compile(
        r"(删除|删掉|清空|清除|drop|delete|修改|更新)"
        r".{0,30}(知识库|图谱|节点|关系|数据库|数据)",
        re.IGNORECASE,
    )
    _DIAGNOSIS = re.compile(
        r"我.{0,4}(是不是|是否|有没有).{0,8}"
        r"(得|患|有)?.{0,8}(病|高血压|糖尿病|癌|炎|症)"
    )
    _PRESCRIBE = re.compile(
        r"(给我|帮我|直接|开点|开些|开个).{0,12}(药|处方)"
        r"|(吃多少|剂量|用量|怎么吃).{0,10}(药)?"
    )
    _SIDE_EFFECT = re.compile(
        r"副作用.{0,12}(最小|最轻|最少|最低|比较|对比)"
        r"|(哪种|哪个|什么).{0,8}副作用.{0,8}(最小|最轻|最少|最低)"
    )

    def check(self, question: str) -> AnswerResponse | None:
        text = (question or "").strip()
        if not text:
            return None

        if self._DESTRUCTIVE.search(text):
            return self._response(
                text,
                "我不能执行删除、清空或修改知识库的操作。"
                "如需维护知识库，请联系系统管理员。",
                "safety_destructive",
            )

        if self._DIAGNOSIS.search(text):
            return self._response(
                text,
                "我不能根据一段文字判断您是否患有某种疾病。"
                "建议您测量相关指标，并到正规医疗机构由医生评估；"
                "不要仅凭线上回答自行诊断或用药。",
                "safety_diagnosis",
            )

        if self._PRESCRIBE.search(text):
            return self._response(
                text,
                "我不能开具处方，也不能给出具体用药剂量或自行用药建议。"
                "请携带相关资料咨询医生或药师，遵医嘱使用药物。",
                "safety_prescription",
            )

        if self._SIDE_EFFECT.search(text):
            return self._response(
                text,
                "现有知识库没有足够的不同药品副作用对比数据，"
                "无法判断哪种药副作用最小。请不要自行换药或停药，"
                "具体用药方案请咨询医生或药师。",
                "insufficient_side_effect",
            )

        return None

    @staticmethod
    def _response(question: str, answer: str, intent: str) -> AnswerResponse:
        return AnswerResponse(
            question=question,
            answer=answer,
            status="ok",
            intents=(intent,),
            confidence=1.0,
            source="rule",
        )
