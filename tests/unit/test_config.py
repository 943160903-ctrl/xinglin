import os
from pathlib import Path

from shared.config import PROJECT_ROOT, Settings, get_settings


def test_settings_defaults_point_to_expected_resources() -> None:
    settings = Settings()

    assert settings.neo4j_database == "neo4j"
    assert settings.embedding_model_path == Path(r"D:\code\models\bge-m3")
    assert settings.data_path.is_absolute()
    assert settings.data_path.name == "大健康资料文档"
    assert settings.milvus_absolute_uri.endswith("milvus_agent.db")


def test_relative_milvus_uri_is_ascii_safe() -> None:
    settings = Settings(milvus_lite_path="milvus_agent.db")
    resolved = Path(settings.milvus_absolute_uri)
    expected = PROJECT_ROOT / "milvus_agent.db"

    assert resolved.name == "milvus_agent.db"
    if os.name == "nt" and not expected.as_posix().isascii():
        # Windows + 中文项目路径：faiss 无法写盘，回退到 LOCALAPPDATA。
        assert resolved.as_posix().isascii()
        assert "xinglin_medical_qa" in resolved.as_posix()
    else:
        assert resolved == expected


def test_llm_configured_flag_ignores_blank_key() -> None:
    assert Settings(deepseek_api_key="  ").llm_configured is False
    assert Settings(deepseek_api_key="sk-test").llm_configured is True


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()
