"""服务健康检查接口（FR-030 / 14.14）。"""

from __future__ import annotations

from fastapi import APIRouter, Request

from interfaces.http.schemas import HealthResponse
from shared.config import get_settings

router = APIRouter(tags=["system"])

_CRITICAL_CHECKS = ("knowledge_graph", "vector_store", "llm")


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    settings = get_settings()
    checks = request.app.state.container.health_checks()
    status = (
        "ok"
        if all(checks.get(name) == "ok" for name in _CRITICAL_CHECKS)
        else "degraded"
    )
    return HealthResponse(
        status=status,
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        checks=checks,
    )
