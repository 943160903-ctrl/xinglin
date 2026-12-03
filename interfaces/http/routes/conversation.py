"""带 InMemorySaver 会话记忆的问答接口。

这是新增接口，不改变现有 /v1/chat：
- POST /v1/conversation/chat
- GET  /v1/conversation/{thread_id}
- DELETE /v1/conversation/{thread_id}
"""

from __future__ import annotations

import re
import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from contexts.medical_qa.application.dto import AnswerResponse
from contexts.medical_qa.infrastructure.in_memory_conversation import (
    InMemoryConversationStore,
)
from interfaces.http.schemas import ChatResponse, CitationResponse

router = APIRouter(prefix="/v1/conversation", tags=["conversation"])

_store = InMemoryConversationStore()
_LAST_ENTITIES: dict[str, str] = {}
_THREAD_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_MAX_CONTEXT_MESSAGES = 8
_MAX_CONTEXT_CHARS = 400

_FEVER = re.compile(r"发烧|发热|体温高|高烧")
_FEVER_ASK = re.compile(
    r"怎么办|怎么处理|如何处理|怎么缓解|如何缓解|怎么应对|如何应对|"
    r"该注意什么|要注意什么|怎么退烧|如何退烧"
)
_FEVER_ADVICE = """发热时可以先做以下处理：

1. 注意休息，多喝水，保持室内通风。
2. 监测体温和伴随症状，例如咳嗽、咽痛、腹泻、皮疹、头痛等。
3. 如果体温持续升高、超过 3 天不退，或出现呼吸困难、意识异常、抽搐、剧烈头痛、胸痛、明显脱水等情况，应尽快就医。
4. 婴幼儿、孕妇、老年人、免疫力较低者，或症状明显加重时，建议尽早就医。
5. 不要自行叠加退烧药或随意使用抗生素，用药请遵医嘱。

以上是一般健康信息，不构成诊断、处方或治疗建议。"""


def _fever_advice(question: str) -> str | None:
    if not _FEVER.search(question) or not _FEVER_ASK.search(question):
        return None
    return _FEVER_ADVICE


class ConversationChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    thread_id: str | None = Field(default=None, max_length=128)
    use_cache: bool = True

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("问题不能为空")
        return value


class ConversationChatResponse(ChatResponse):
    thread_id: str


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ConversationHistoryResponse(BaseModel):
    thread_id: str
    messages: list[ConversationMessage] = Field(default_factory=list)


def _thread_id(value: str | None) -> str:
    if not value:
        return str(uuid.uuid4())
    value = value.strip()
    if not _THREAD_RE.fullmatch(value):
        raise HTTPException(status_code=422, detail="thread_id 格式不合法。")
    return value


#: 只有明确的追问才继承上一轮问题，避免当前问题被历史实体污染。
_FOLLOWUP = re.compile(
    r"^\s*(那|那么|这个|这种|它|他|她|该|还|再|上述|前面|刚才|还有|呢|"
    r"应该注意|需要|要不要|是否|可以|还能)"
)


def _followup_question(question: str, previous_entity: str | None) -> str:
    """普通问题只用当前问题；明确追问只带上一轮实体。"""
    if not _FOLLOWUP.search(question) or not previous_entity:
        return question
    return f"上一轮实体：{previous_entity}\n当前问题：{question}"


def _to_chat_response(response) -> ChatResponse:
    return ChatResponse(
        question=response.question,
        answer=response.answer,
        status=response.status,
        intents=list(response.intents),
        entity=response.entity,
        confidence=response.confidence,
        source=response.source,
        citations=[
            CitationResponse(
                source=citation.source,
                page=citation.page,
                chunk_id=citation.chunk_id,
            )
            for citation in response.citations
        ],
        evidence_status=response.evidence_status,
        retrieval_route=response.retrieval_route,
    )


@router.post("/chat", response_model=ConversationChatResponse)
def conversation_chat(
    payload: ConversationChatRequest,
    request: Request,
) -> ConversationChatResponse:
    thread_id = _thread_id(payload.thread_id)
    container = request.app.state.container

    # “发烧了怎么办”需要一般处理建议，不应只返回疾病名单。
    advice = _fever_advice(payload.question)
    if advice is not None:
        response = AnswerResponse(
            question=payload.question,
            answer=advice,
            status="ok",
            intents=("symptom_advice",),
            entity="发烧",
            confidence=0.9,
            source="rule",
        )
    else:
        # 普通问题只使用当前问题；只有“那/它/应该注意”等追问才带上一轮实体。
        question_for_agent = _followup_question(
            payload.question,
            _LAST_ENTITIES.get(thread_id),
        )
        # 最近 8 条历史用于理解指代，不改变当前问题本身。
        history = _store.messages(thread_id)[-8:]
        response, _cached = container.answer(
            question_for_agent,
            use_cache=payload.use_cache,
            history=history,
        )

    if response.status == "invalid":
        raise HTTPException(status_code=400, detail="问题内容不合法，请检查后重试。")

    # 保存原始问题，不保存拼接后的上下文，避免历史越滚越大。
    _store.append(thread_id, "user", payload.question)
    _store.append(thread_id, "assistant", response.answer)
    if response.entity:
        _LAST_ENTITIES[thread_id] = response.entity
    else:
        _LAST_ENTITIES.pop(thread_id, None)

    chat_response = _to_chat_response(response)
    return ConversationChatResponse(
        **chat_response.model_dump(),
        thread_id=thread_id,
    )


@router.get("/{thread_id}", response_model=ConversationHistoryResponse)
def conversation_history(thread_id: str) -> ConversationHistoryResponse:
    thread_id = _thread_id(thread_id)
    return ConversationHistoryResponse(
        thread_id=thread_id,
        messages=[
            ConversationMessage(**message)
            for message in _store.messages(thread_id)
        ],
    )


@router.delete("/{thread_id}")
def clear_conversation(thread_id: str) -> dict[str, str]:
    thread_id = _thread_id(thread_id)
    _store.clear(thread_id)
    return {"thread_id": thread_id, "status": "cleared"}
