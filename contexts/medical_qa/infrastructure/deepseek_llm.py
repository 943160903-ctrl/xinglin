"""DeepSeek 大模型适配器（OpenAI 兼容接口）。"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from shared.config import Settings, get_settings
from shared.errors import AppError, LLMNotConfiguredError, UpstreamUnavailableError
from shared.logging import get_logger

logger = get_logger(__name__)


class DeepSeekLLM:
    """实现 ``LLMPort``。

    只记录异常类型，不记录 API Key、请求地址或完整响应内容。
    """

    def __init__(self, settings: Settings | None = None, client: Any | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = client
        if self._client is None and self._settings.llm_configured:
            from langchain_openai import ChatOpenAI

            self._client = ChatOpenAI(
                model_name=self._settings.deepseek_model,
                openai_api_key=self._settings.deepseek_api_key,
                openai_api_base=self._settings.deepseek_base_url,
                temperature=0.2,
                timeout=self._settings.llm_timeout_seconds,
                max_retries=1,
            )

    @property
    def configured(self) -> bool:
        return self._client is not None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        if self._client is None:
            raise LLMNotConfiguredError()

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        kwargs: dict[str, Any] = {"temperature": temperature}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self._client.bind(**kwargs).invoke(messages)
        except AppError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM 调用失败: %s", type(exc).__name__)
            raise UpstreamUnavailableError("智能回答服务暂时不可用") from exc

        text = _content_to_text(response.content)
        if not text:
            logger.warning("LLM 返回空内容")
            raise UpstreamUnavailableError("智能回答服务返回为空")
        return text

    def healthcheck(self) -> bool:
        if self._client is None:
            return False
        try:
            self.generate("你是健康咨询助手。", "只回复 OK", temperature=0.0)
            return True
        except AppError:
            return False


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts).strip()
    return str(content).strip() if content is not None else ""
