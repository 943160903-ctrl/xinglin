import pytest

from contexts.medical_qa.infrastructure.deepseek_llm import DeepSeekLLM
from shared.config import Settings

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def llm() -> DeepSeekLLM:
    settings = Settings()
    if not settings.llm_configured:
        pytest.skip("DEEPSEEK_API_KEY 未配置")
    return DeepSeekLLM(settings=settings)


def test_live_generate_returns_text(llm: DeepSeekLLM) -> None:
    text = llm.generate("你是健康咨询助手。", "只回复 OK", temperature=0.0)

    assert text.strip()
    assert llm.healthcheck() is True
