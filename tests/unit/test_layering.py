"""分层依赖方向守卫。

规则（来自项目开发指导）：
- domain 不能 import application / interfaces / infrastructure，也不能 import
  任何第三方技术 SDK（Neo4j、LangChain、FastAPI、Milvus 等）。
- application 不能 import interfaces / infrastructure。
- infrastructure 只能实现 domain 定义的端口，不能反向依赖 application。

这些测试很便宜，但能在增量开发中第一时间发现分层腐化。
"""

from __future__ import annotations

import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONTEXTS_ROOT = PROJECT_ROOT / "contexts"

FORBIDDEN_IN_DOMAIN = {
    "fastapi",
    "starlette",
    "neo4j",
    "openai",
    "langchain",
    "langchain_core",
    "langchain_openai",
    "langchain_milvus",
    "langchain_huggingface",
    "langgraph",
    "pymilvus",
    "milvus_lite",
    "sentence_transformers",
    "redis",
    "uvicorn",
    "httpx",
}

FORBIDDEN_DOMAIN_PACKAGES = ("application", "interfaces", "infrastructure")
FORBIDDEN_APPLICATION_PACKAGES = ("interfaces", "infrastructure")


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _matches(module: str, roots: tuple[str, ...]) -> bool:
    return any(module == root or module.startswith(root + ".") for root in roots)


def _python_files(subdir: str) -> list[Path]:
    return sorted((CONTEXTS_ROOT).glob(f"*/{subdir}/**/*.py"))


def test_domain_does_not_import_frameworks_or_outer_layers() -> None:
    violations: list[str] = []
    for path in _python_files("domain"):
        for module in _imported_modules(path):
            top = module.split(".")[0]
            if top in FORBIDDEN_IN_DOMAIN:
                violations.append(f"{path.relative_to(PROJECT_ROOT)} imports {module}")
            for forbidden in FORBIDDEN_DOMAIN_PACKAGES:
                if f".{forbidden}" in module or module.startswith(forbidden):
                    violations.append(f"{path.relative_to(PROJECT_ROOT)} imports {module}")
    assert not violations, "domain 层依赖违规:\n" + "\n".join(violations)


def test_application_does_not_import_interfaces_or_infrastructure() -> None:
    violations: list[str] = []
    for path in _python_files("application"):
        for module in _imported_modules(path):
            if _matches(module, FORBIDDEN_APPLICATION_PACKAGES) or any(
                f".{forbidden}" in module for forbidden in FORBIDDEN_APPLICATION_PACKAGES
            ):
                violations.append(f"{path.relative_to(PROJECT_ROOT)} imports {module}")
    assert not violations, "application 层依赖违规:\n" + "\n".join(violations)
