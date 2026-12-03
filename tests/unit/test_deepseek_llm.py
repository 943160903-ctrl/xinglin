import pytest

from contexts.medical_qa.infrastructure.deepseek_llm import DeepSeekLLM
from shared.config import Settings
from shared.errors import LLMNotConfiguredError, UpstreamUnavailableError


class FakeResponse:
    def __init__(self, content: object) -> None:
        self.content = content


class FakeClient:
    def __init__(self, content: object = "OK", error: Exception | None = None) -> None:
        self.content = content
        self.error = error
        self.bound: dict = {}
        self.messages: list = []

    def bind(self, **kwargs: object) -> "FakeClient":
        self.bound = kwargs
        return self

    def invoke(self, messages: list) -> FakeResponse:
        self.messages = messages
        if self.error is not None:
            raise self.error
        return FakeResponse(self.content)


def test_missing_key_raises_clear_error() -> None:
    llm = DeepSeekLLM(settings=Settings(deepseek_api_key=""), client=None)

    assert llm.configured is False
    assert llm.healthcheck() is False
    with pytest.raises(LLMNotConfiguredError):
        llm.generate("system", "user")


def test_generate_builds_messages_and_returns_text() -> None:
    client = FakeClient(content="  感冒常见症状包括咳嗽。 ")
    llm = DeepSeekLLM(settings=Settings(deepseek_api_key="sk-test"), client=client)

    text = llm.generate("你是助手", "感冒有什么症状？", temperature=0.1)

    assert text == "感冒常见症状包括咳嗽。"
    assert client.bound["temperature"] == 0.1
    assert "response_format" not in client.bound
    assert client.messages[0].content == "你是助手"
    assert client.messages[1].content == "感冒有什么症状？"


def test_json_mode_sets_response_format() -> None:
    client = FakeClient(content='{"intent": "disease_symptom"}')
    llm = DeepSeekLLM(settings=Settings(deepseek_api_key="sk-test"), client=client)

    llm.generate("system", "返回 JSON", json_mode=True)

    assert client.bound["response_format"] == {"type": "json_object"}


def test_list_content_is_flattened() -> None:
    client = FakeClient(content=[{"type": "text", "text": "你好"}, "，世界"])
    llm = DeepSeekLLM(settings=Settings(deepseek_api_key="sk-test"), client=client)

    assert llm.generate("s", "u") == "你好，世界"


def test_upstream_error_is_wrapped_without_leaking_details() -> None:
    client = FakeClient(error=RuntimeError("secret endpoint sk-xxx"))
    llm = DeepSeekLLM(settings=Settings(deepseek_api_key="sk-test"), client=client)

    with pytest.raises(UpstreamUnavailableError) as exc_info:
        llm.generate("s", "u")

    assert "sk-xxx" not in str(exc_info.value)
