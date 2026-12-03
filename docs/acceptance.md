# 验收标准追踪（ACC-001～ACC-035）

验收编号与《杏林大健康智能平台需求规格说明书》第 16 章一致。
自动化测试分层：

- `tests/unit`：不依赖外部服务，验证领域规则、路由与降级；
- `tests/integration`：真实 Neo4j / Milvus / BGE-M3 / DeepSeek；
- `tests/acceptance`：通过真实 FastAPI 组合根做端到端验收。

| 编号 | 验收项 | 实现位置 | 自动化验证 |
|---|---|---|---|
| ACC-001 | 自然语言提问并获得回答 | `interfaces/http/routes/chat.py`、`AnswerQuestionUseCase` | `test_acceptance_live.py::test_acc001_fixed_question_is_answered` |
| ACC-002 | 疾病基本信息查询 | 18 类固定问答（DISEASE_DESCRIPTION） | `test_fixed_qa.py` |
| ACC-003 | 疾病症状 / 症状对应疾病 | `DISEASE_SYMPTOM`、`SYMPTOM_DISEASE` | `test_fixed_qa.py` |
| ACC-004 | 病因查询 | `DISEASE_CAUSE` | `test_fixed_qa.py` |
| ACC-005 | 预防查询 | `DISEASE_PREVENTION` | `test_fixed_qa.py` |
| ACC-006 | 治疗相关查询 | `DISEASE_TREATMENT`、`DISEASE_TREATMENT_PERIOD`、`DISEASE_CURE_INFO` | `test_fixed_qa.py` |
| ACC-007 | 药品查询 | `DISEASE_DRUG`、`DRUG_DISEASE` | `test_fixed_qa.py` |
| ACC-008 | 推荐 / 限制食品 | `DISEASE_RECOMMENDED_FOOD`、`DISEASE_FORBIDDEN_FOOD` | `test_fixed_qa.py` |
| ACC-009 | 检查查询 | `DISEASE_CHECK`、`CHECK_DISEASE` | `test_fixed_qa.py` |
| ACC-010 | 并发症查询 | `DISEASE_COMPLICATION` | `test_fixed_qa.py` |
| ACC-011 | 开放式问答 | `AnswerOpenQuestionUseCase` | `test_acceptance_live.py::test_acc011_open_question_answers_from_documents` |
| ACC-012 | 兜底回答 | 固定问答降级、RAG 摘录式兜底、Agent 降级 | `test_answer_open_question.py`、`test_answer_question_graph.py` |
| ACC-013 | 问题理解 | `intent_classifier.py`（规则 + LLM） | `test_rule_intent_classifier.py`、`test_llm_intent_classifier.py` |
| ACC-014 | 自动选择信息来源 | `AnswerQuestionUseCase`：每个健康问题同时查 Neo4j（实体查询 / NL2Cypher）与向量库 | `test_answer_question_graph.py`、`test_nl2cypher.py` |
| ACC-015 | 多来源综合回答 | 图谱结果 + RAG 合并为 hybrid | `test_answer_question_graph.py` |
| ACC-016 | 多次查询 | 固定为空 → RAG；RAG 不足 → 结构化回退 | `test_answer_question_graph.py` |
| ACC-017 | 简单问题直接回答 | 寒暄 / 固定问答不触发检索 | `test_answer_question_graph.py` |
| ACC-018 | 回答依据检查 | `LlmEvidenceChecker` | `test_evidence_checker.py`、`test_acceptance_live.py` |
| ACC-019 | 依据不足提示 | `_UNSUPPORTED_NOTICE` | `test_answer_open_question.py` |
| ACC-020 | 禁止虚构 | 资料不足返回固定提示、无资料不调用 LLM | `test_answer_open_question.py` |
| ACC-021 | 不确定性表达 | 依据不足提示 + 系统提示词约束 | `test_answer_open_question.py`、`test_evidence_checker.py` |
| ACC-022 | 知识服务故障 | Neo4j 失败 → RAG；Agent 单链路降级 | `test_answer_question_graph.py` |
| ACC-023 | 查询失败备用处理 | 检索失败 → degraded；固定为空 → RAG | `test_answer_open_question.py`、`test_answer_question_graph.py` |
| ACC-024 | 缓存故障不影响问答 | `CachedQuestionAnswerer` 捕获缓存异常 | `test_question_cache.py`、`test_acceptance_live.py` |
| ACC-025 | 回答生成失败 | 生成失败返回资料摘录 | `test_answer_open_question.py` |
| ACC-026 | 空结果不虚构 | 无相关片段直接返回资料不足 | `test_answer_open_question.py` |
| ACC-027 | 接口异常返回可识别错误 | `interfaces/http/main.py` 异常处理器 | `test_chat_api.py` |
| ACC-028 | 非法查询拦截 | `cypher_guard.py` + 只读事务 | `test_cypher_guard.py`、`test_neo4j_repository.py` |
| ACC-029 | 普通用户不能修改知识 | 只读端口 + `execute_read` | `test_neo4j_repository.py` |
| ACC-030 | 敏感信息不返回 | 健康检查与错误响应只含状态/通用提示 | `test_health.py`、`test_chat_api.py` |
| ACC-031 | 内部错误隐藏 | 统一异常处理器，客户端不见堆栈 | `test_chat_api.py::test_unexpected_error_is_hidden` |
| ACC-032 | 自然表达 | 规则 + LLM 意图识别 | `test_rule_intent_classifier.py`、`test_llm_intent_classifier.py` |
| ACC-033 | 回答可读性 | 固定问答模板、分点与长度控制 | `test_answer_formatter.py` |
| ACC-034 | 信息不足提示 | 资料不足 / 空结果提示 | `test_answer_open_question.py` |
| ACC-035 | 健康咨询边界提示 | 药品/治疗类免责声明 | `test_answer_formatter.py`、`test_acceptance_live.py` |

## 运行方式

```bash
# 单元
.venv/Scripts/python -m pytest tests/unit

# 集成（需要 Neo4j / 已构建索引 / BGE-M3 / DeepSeek）
.venv/Scripts/python -m pytest tests/integration

# 验收（真实 HTTP 接口）
.venv/Scripts/python -m pytest tests/acceptance
```

## 已知边界

- 18 类固定问答之外，已补充 2 类科室查询（疾病→就诊科室、科室→诊治疾病），对应需求 8.1.2 / 14.7。
- 图谱中的 `Producer` 节点名称混合了产品/厂商（如“万邦德制药氯霉素滴眼液”），
  缺乏结构化的生产厂商字段，本期不提供独立的厂商查询。
- 当前版本不做用户账号与权限体系（需求 6.2 / 17 明确不在范围内）。
- Redis 为可选缓存；未配置时使用进程内 TTL 缓存，行为一致。
