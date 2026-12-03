"""FastAPI 组合根。

只有这里允许同时 import 各层并完成依赖注入；domain 层不感知 Web 框架。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from interfaces.http.container import build_container
from interfaces.http.routes.admin import router as admin_router
from interfaces.http.routes.admin_manage import router as admin_manage_router
from interfaces.http.routes.chat import router as chat_router
from interfaces.http.routes.conversation import router as conversation_router
from interfaces.http.routes.graph import router as graph_router
from interfaces.http.routes.health import router as health_router
from shared.config import get_settings
from shared.errors import AppError, InvalidRequestError, NotFoundError
from shared.logging import configure_logging, get_logger

logger = get_logger(__name__)

ContainerFactory = Callable[[Any], Any]


def create_app(container_factory: ContainerFactory | None = None) -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    factory = container_factory or build_container

    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = factory(get_settings())
        try:
            yield
        finally:
            app.state.container.close()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        docs_url="/docs",
        redoc_url=None,
        lifespan=lifespan,
    )

    _register_error_handlers(app)
    app.include_router(health_router)
    app.include_router(chat_router)
    app.include_router(conversation_router)
    app.include_router(graph_router)
    app.include_router(admin_router)
    app.include_router(admin_manage_router)
    return app


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "invalid_request",
                    "message": "问题内容不合法，请检查后重试。",
                }
            },
        )

    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError):
        if isinstance(exc, InvalidRequestError):
            status_code = 400
        elif isinstance(exc, NotFoundError):
            status_code = 404
        else:
            status_code = 503
        return JSONResponse(
            status_code=status_code,
            content={"error": {"code": exc.code, "message": exc.user_message}},
        )

    @app.exception_handler(Exception)
    async def _unexpected_error(request: Request, exc: Exception):
        # 服务端保留堆栈，客户端只看到通用提示（NFR-USE-04 / ACC-031）。
        logger.exception("未处理的接口异常")
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "服务暂时不可用，请稍后再试。",
                }
            },
        )


app = create_app()
