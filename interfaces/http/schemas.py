"""HTTP 接口的请求/响应模型。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """健康检查响应。``checks`` 只暴露状态，不暴露内部地址或异常堆栈。"""

    status: Literal["ok", "degraded"] = "ok"
    service: str
    version: str
    environment: str
    checks: dict[str, str] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    """问答请求（14.13.1）。"""

    question: str = Field(min_length=1, max_length=1000)
    use_cache: bool = True

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("问题不能为空")
        return value


class CitationResponse(BaseModel):
    """回答引用的资料定位信息。"""

    source: str
    page: int | None = None
    chunk_id: str = ""


class ChatResponse(BaseModel):
    """问答响应（14.13.2）。"""

    question: str
    answer: str
    status: str
    intents: list[str] = Field(default_factory=list)
    entity: str | None = None
    confidence: float = 0.0
    source: str = "agent"
    citations: list[CitationResponse] = Field(default_factory=list)
    evidence_status: str = "not_checked"
    retrieval_route: str | None = None
    cached: bool = False


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody
