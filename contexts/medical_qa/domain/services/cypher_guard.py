"""只读 Cypher 守卫（需求 13.1 / 13.2 / ACC-028）。

防护策略：
1. 去掉注释、屏蔽字符串字面量后再做关键字检查，避免 ``'DELETE'`` 这种
   字符串误杀，也避免用注释/字符串隐藏破坏性语句；
2. 只允许单条 MATCH / OPTIONAL MATCH 开头且包含 RETURN 的语句；
3. 拒绝破坏性/管理类关键字（CREATE、MERGE、DELETE、SET、CALL、LOAD、
   DROP、CREATE INDEX 等）；
4. 执行端仍使用 Neo4j 只读事务，形成第二道防线。
"""

from __future__ import annotations

import re

from shared.errors import UnsafeQueryError

_FORBIDDEN_KEYWORDS = (
    "CREATE",
    "MERGE",
    "DELETE",
    "DETACH",
    "SET",
    "REMOVE",
    "DROP",
    "ALTER",
    "LOAD",
    "CALL",
    "UNION",
    "FOREACH",
    "GRANT",
    "DENY",
    "REVOKE",
    "TERMINATE",
    "KILL",
    "APOC",
    "DBMS",
    "GDS",
    "CONSTRAINT",
    "INDEX",
    "DATABASE",
    "PROCEDURE",
    "PERIODIC",
    "EXPLAIN",
    "PROFILE",
)

_FORBIDDEN_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(word) for word in _FORBIDDEN_KEYWORDS) + r")\b",
    re.IGNORECASE,
)

_START_PATTERN = re.compile(r"^\s*(MATCH|OPTIONAL\s+MATCH)\b", re.IGNORECASE)
_RETURN_PATTERN = re.compile(r"\bRETURN\b", re.IGNORECASE)


def _strip_comments(cypher: str) -> str:
    """移除 ``//`` 与 ``/* */`` 注释，但保留字符串字面量原样。"""
    out: list[str] = []
    i = 0
    length = len(cypher)
    while i < length:
        char = cypher[i]
        if char in ("'", '"', "`"):
            quote = char
            out.append(char)
            i += 1
            while i < length:
                current = cypher[i]
                out.append(current)
                if current == "\\" and i + 1 < length:
                    out.append(cypher[i + 1])
                    i += 2
                    continue
                if current == quote:
                    i += 1
                    break
                i += 1
            continue
        if char == "/" and i + 1 < length and cypher[i + 1] == "/":
            i += 2
            while i < length and cypher[i] not in "\r\n":
                i += 1
            continue
        if char == "/" and i + 1 < length and cypher[i + 1] == "*":
            end = cypher.find("*/", i + 2)
            if end == -1:
                raise UnsafeQueryError("Cypher 注释未闭合")
            i = end + 2
            continue
        out.append(char)
        i += 1
    return "".join(out)


def _mask_literals(code: str) -> str:
    """把字符串/反引号内容替换为空格，仅用于关键字扫描。"""
    out: list[str] = []
    i = 0
    length = len(code)
    while i < length:
        char = code[i]
        if char in ("'", '"', "`"):
            quote = char
            out.append(" ")
            i += 1
            while i < length:
                current = code[i]
                if current == "\\" and i + 1 < length:
                    i += 2
                    continue
                if current == quote:
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        out.append(char)
        i += 1
    return "".join(out)


def validate_read_only_cypher(cypher: str) -> str:
    """校验并返回去掉注释后的 Cypher；不安全时抛出 ``UnsafeQueryError``。"""
    if not cypher or not cypher.strip():
        raise UnsafeQueryError("Cypher 不能为空")

    code = _strip_comments(cypher)
    masked = _mask_literals(code)

    if ";" in masked:
        raise UnsafeQueryError("不允许执行多条 Cypher 语句")
    if not _START_PATTERN.match(masked):
        raise UnsafeQueryError("只允许以 MATCH / OPTIONAL MATCH 开头的只读查询")
    if not _RETURN_PATTERN.search(masked):
        raise UnsafeQueryError("只读查询必须包含 RETURN")

    match = _FORBIDDEN_PATTERN.search(masked)
    if match:
        raise UnsafeQueryError(f"查询包含不允许的关键字: {match.group(1)}")

    return code.strip()
