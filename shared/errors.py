"""跨层通用异常。

这些异常不携带内部堆栈信息，接口层可以直接把它们转换为对用户友好的
错误响应，避免把技术细节暴露给用户（NFR-USE-04 / ACC-031）。
"""

from __future__ import annotations


class AppError(Exception):
    """应用可预期错误的基类。"""

    code = "app_error"
    user_message = "服务暂时无法处理该请求，请稍后再试。"

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or self.user_message)
        self.detail = message or self.user_message


class InvalidRequestError(AppError):
    code = "invalid_request"
    user_message = "请求内容不合法，请检查后重试。"


class NotFoundError(AppError):
    code = "not_found"
    user_message = "未找到相关信息。"


class UpstreamUnavailableError(AppError):
    code = "upstream_unavailable"
    user_message = "部分知识服务暂时不可用，请稍后再试。"


class UnsafeQueryError(AppError):
    code = "unsafe_query"
    user_message = "该请求无法执行。"


class KnowledgeQueryError(AppError):
    code = "knowledge_query_failed"
    user_message = "知识查询暂时失败，请稍后再试。"


class VectorStoreError(AppError):
    code = "vector_store_failed"
    user_message = "资料检索暂时不可用，请稍后再试。"


class EmbeddingError(AppError):
    code = "embedding_failed"
    user_message = "资料检索暂时不可用，请稍后再试。"


class LLMNotConfiguredError(AppError):
    code = "llm_not_configured"
    user_message = "智能回答能力尚未配置。"

