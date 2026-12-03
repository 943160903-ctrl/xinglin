from contexts.medical_qa.domain.models import DocumentChunk, RetrievedDocument
from contexts.medical_qa.domain.services.evidence_checker import LlmEvidenceChecker
from shared.errors import UpstreamUnavailableError


class FakeLLM:
    def __init__(self, output: str = "", error: Exception | None = None) -> None:
        self.output = output
        self.error = error
        self.prompts: list[str] = []

    def generate(self, system_prompt, user_prompt, *, temperature=0.2, json_mode=False):
        self.prompts.append(user_prompt)
        if self.error:
            raise self.error
        return self.output

    def healthcheck(self) -> bool:
        return True


def _docs() -> list[RetrievedDocument]:
    return [
        RetrievedDocument(
            chunk=DocumentChunk("c1", "高血压患者应限制食盐摄入。", "doc.pdf", 2),
            score=0.8,
        )
    ]


def test_supported_answer_passes() -> None:
    llm = FakeLLM('{"supported": true, "unsupported_claims": []}')

    check = LlmEvidenceChecker(llm).check("应限制食盐摄入[1]。", _docs())

    assert check.checked is True
    assert check.supported is True
    assert check.unsupported_claims == ()
    assert "doc.pdf" in llm.prompts[0]


def test_fenced_json_is_parsed() -> None:
    llm = FakeLLM('```json\n{"supported": true}\n```')

    check = LlmEvidenceChecker(llm).check("回答", _docs())

    assert check.checked is True
    assert check.supported is True


def test_unsupported_claims_mark_answer_unsupported() -> None:
    llm = FakeLLM(
        '{"supported": false, "unsupported_claims": ["每天必须喝 8 杯水", '
        '"可以自行停药", "无需就医", "第四条"]}'
    )

    check = LlmEvidenceChecker(llm).check("回答", _docs())

    assert check.checked is True
    assert check.supported is False
    assert len(check.unsupported_claims) == 3


def test_supported_true_with_claims_is_treated_as_unsupported() -> None:
    llm = FakeLLM('{"supported": true, "unsupported_claims": ["缺少依据的结论"]}')

    check = LlmEvidenceChecker(llm).check("回答", _docs())

    assert check.supported is False
    assert check.unsupported_claims == ("缺少依据的结论",)


def test_invalid_json_does_not_block() -> None:
    check = LlmEvidenceChecker(FakeLLM("不是 JSON")).check("回答", _docs())

    assert check.checked is False
    assert "无法解析" in (check.reason or "")


def test_llm_failure_does_not_block() -> None:
    check = LlmEvidenceChecker(
        FakeLLM(error=UpstreamUnavailableError("down"))
    ).check("回答", _docs())

    assert check.checked is False
    assert "未完成" in (check.reason or "")


def test_empty_answer_is_not_checked() -> None:
    check = LlmEvidenceChecker(FakeLLM('{"supported": true}')).check("   ", _docs())

    assert check.checked is False
