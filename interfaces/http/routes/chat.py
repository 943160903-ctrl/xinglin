"""问答接口（FR-001 / 14.13）。"""

from __future__ import annotations

from fastapi import APIRouter, Request

from interfaces.http.schemas import ChatRequest, ChatResponse, CitationResponse
from shared.errors import InvalidRequestError

router = APIRouter(prefix="/v1", tags=["qa"])


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    container = request.app.state.container
    response, cached = container.answer(
        payload.question,
        use_cache=payload.use_cache,
    )
    if response.status == "invalid":
        raise InvalidRequestError()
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
        cached=cached,
    )
