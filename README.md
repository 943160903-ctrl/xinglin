# 杏林大健康 AI 问答系统

面向大健康健康咨询场景的智能问答系统，采用 **DDD 限界上下文 + 四层架构
（interfaces → application → domain → infrastructure）**，技术栈为
Python 3 / FastAPI / LangChain / LangGraph / Neo4j / Milvus Lite / BGE-M3 / DeepSeek。

本期交付范围：`contexts/medical_qa`（大健康问答）。`contexts/sales_assistant` 预留。

## 目录结构

```
contexts/
  medical_qa/           # 限界上下文：大健康问答
    domain/             # 实体、值对象、端口、领域服务（不依赖任何 SDK）
    application/        # 用例编排、LangGraph 状态机
    infrastructure/     # Neo4j / Milvus / DeepSeek / BGE-M3 / 缓存适配器
    interfaces/         # CLI 等入口
  sales_assistant/      # 预留（本期不实现）
main.py                 # 主程序入口（解析参数并启动 uvicorn）
shared/                 # 共享内核：配置、日志、通用异常
interfaces/http/        # FastAPI 组合根（create_app / app）
tests/                  # unit / integration / acceptance
data/大健康资料文档/      # 待向量化的医学 PDF
scripts/                # 构建索引、冒烟测试等脚本
```

依赖方向：`interfaces → application → domain`；`infrastructure` 实现
`domain` 定义的端口，只能由组合根注入。`tests/unit/test_layering.py` 会强制检查。

## 关键实现说明

### BGE-M3 为什么放在独立子进程

在 Windows 上，同一进程内先加载 torch / sentence-transformers 后再操作
milvus-lite，Milvus 查询会永久阻塞（faiss 后台索引线程与 OpenMP 运行时冲突）。
验证过 `KMP_DUPLICATE_LIB_OK` / 单线程 OpenMP、以及调整 import 顺序均无效，
最终采用**进程隔离**：

- 主进程：FastAPI + Neo4j + Milvus，不 import torch；
- 子进程：`embedding_worker` 只加载 BGE-M3，通过 `Pipe` 接收文本、返回向量。

生产代码应使用 `ProcessBgeEmbeddings`（实现 `EmbeddingPort`），而不是在
主进程直接 new `BgeM3Embeddings`。

### Milvus Lite 3.x 的存储形态

milvus-lite 3.2.2 在给定路径上维护一个**目录**（`collections/`、`databases/`、
`LOCK` 等），不是旧版的单文件。项目根目录的 `milvus_agent.db` 目录可以直接
作为数据库路径，适配器不会删除它。

### Windows 中文路径限制

faiss 在 Windows 上无法向**非 ASCII 路径**写索引文件（会报
`could not open ... No such file or directory`）。本项目位于 `D:\杏林`，
因此 `Settings.milvus_absolute_uri` 会在检测到非 ASCII 路径时，自动把
Milvus Lite 数据库放到 `%LOCALAPPDATA%\xinglin_medical_qa\milvus_agent.db`。
也可以显式配置一个 ASCII 绝对路径：

```env
MILVUS_LITE_PATH=D:/xinglin_data/milvus_agent.db
```

### 文档索引（Step 3）

`data/大健康资料文档/` 下的 PDF 通过离线脚本写入 Milvus Lite：

```bash
# 全量重建（先清空集合）
.venv/Scripts/python -m scripts.build_index --reset

# 只解析、分块，不向量化、不写库
.venv/Scripts/python -m scripts.build_index --dry-run

# 只处理某个文件
.venv/Scripts/python -m scripts.build_index --file 某某.pdf --reset

# 语义检索冒烟
.venv/Scripts/python -m scripts.search_docs "高血压患者饮食要注意什么？"
```

入库流程：`PdfDocumentLoader`（pypdf 按页提取）→ `DocumentQualityAssessor`
（剔除乱码 / 无文本层）→ `TextChunker`（按页、700 字、100 重叠、优先句末
断开）→ `ProcessBgeEmbeddings`（子进程 BGE-M3）→ `MilvusLiteDocumentIndex`。
乱码文件不会污染索引，脚本会在汇总里列出每个跳过原因；内容相同的重复
PDF 只索引一次。片段保留 `source` / `page`，供后续回答标注资料依据。

### 问答编排（Step 4～6）

`AnswerQuestionUseCase` 用 LangGraph 编排，**每个健康问题都同时经过
Neo4j 和向量库**：

- **Neo4j**：识别出实体时走参数化 Cypher；没有标准实体时，由 DeepSeek
  根据图谱 schema 生成只读 Cypher（NL2Cypher），经 `cypher_guard` 校验后
  执行；再退回关键词图谱检索；
- **向量库**：BGE-M3 检索医学资料 → 资料约束生成 → 引用标注 → LLM 依据核验；
- 两条链路都可用时合并为 hybrid 回答，并保留资料页码；
- 单条链路失败不影响另一条，寒暄类问题不触发检索；
- `POST /v1/chat` 外层套 TTL 缓存与相同问题单飞，缓存故障自动旁路。
- 大模型一次返回 `intents + entity + route`，路由只允许 `graph / rag / hybrid`；
  规则分类器不参与在线选路。单路模式严格只查对应通道，LLM 无法给出合法
  route 时返回降级提示。

### 会话持久化

`/v1/conversation/chat` 的会话仍由 LangGraph `InMemorySaver` 作为活跃记忆，
同时把消息镜像到 Redis：

- `REDIS_URL` 留空时默认连接 `redis://127.0.0.1:6379/0`；
- Redis 可用时，后端重启后按 `thread_id` 自动回填会话；
- 每次请求把最近 8 条消息作为上下文交给意图识别和 RAG；
- Redis 不可用时自动退化为进程内记忆，不阻断问答；
- Redis key 形如 `xinglin:conversation:{thread_id}`，默认保留 30 天。

### 后台管理

独立管理前端：

```text
D:\杏林\admin-frontend
http://127.0.0.1:5174
```

功能：

- 知识图谱节点增删改查（删除有关系的节点会被阻止）
- PDF 上传后异步入库，追加写入 Milvus
- 运行概览

鉴权使用 `X-Admin-Key`，密钥配置在 `.env` 的 `ADMIN_API_KEY`。

`tests/acceptance/test_acceptance_live.py` 覆盖真实 HTTP 链路；
`docs/acceptance.md` 给出 ACC-001～ACC-035 的实现与测试追踪。

## 快速开始

```bash
# 1. 环境（复用系统已安装的 torch，避免重复下载约 4GB）
python -m venv .venv --system-site-packages
.venv/Scripts/python -m pip install -r requirements.txt

# 2. 配置
copy .env.example .env
# 编辑 .env，填写 DEEPSEEK_API_KEY

# 3. 启动（主入口 main.py）
.venv/Scripts/python main.py
# 或开发模式
.venv/Scripts/python main.py --reload --port 8000
# 等价写法
.venv/Scripts/python -m uvicorn interfaces.http.main:app --reload --port 8000

# 4. 健康检查
curl http://127.0.0.1:8000/health

# 5. 问答
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"感冒有什么症状？"}'
```

`/v1/chat` 返回 `answer`、`status`、`citations`（资料名/页码）、
`evidence_status`（supported / unsupported / unchecked）和 `cached`。
`status` 取值：`ok`、`partial`（部分内容缺乏直接依据）、`insufficient`
（资料不足）、`degraded`（依赖暂时不可用）、`smalltalk`、`invalid`。

## 开发进度

- [x] Step 0：项目骨架、配置、`/health`、分层守卫测试
- [x] Step 1：基础设施适配器（Neo4j / DeepSeek / BGE-M3 / Milvus Lite / 缓存）
- [x] Step 2：18 类固定问答 + 科室查询扩展、规则 + LLM 意图识别、只读 Cypher 守卫
- [x] Step 3：PDF → 清洗 / 分块 / BGE-M3 → Milvus Lite 索引
- [x] Step 4：RAG 开放式问答、资料引用、回答依据检查
- [x] Step 5：LangGraph Agent 编排、多跳回退与降级
- [x] Step 6：FastAPI `/v1/chat`、缓存、错误处理、依赖健康检查
- [ ] Step 7：`sales_assistant`（本期不做）
- [x] Step 8：验收测试与需求追踪文档

## 运行测试

```bash
.venv/Scripts/python -m pytest
```
