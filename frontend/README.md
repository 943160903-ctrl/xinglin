# 杏林大健康 · 健康咨询助手前端

Vue 3 + Vite + Element Plus 的对话页面。

## 启动

```powershell
cd D:\杏林\frontend
npm install
npm run dev
```

打开：

```text
http://127.0.0.1:5173
```

## 后端接口

前端默认请求同源 `/api`，由 Vite 代理到：

```text
http://127.0.0.1:8000
```

使用接口：

- `POST /v1/conversation/chat`
- `GET /v1/conversation/{thread_id}`
- `DELETE /v1/conversation/{thread_id}`
- `GET /v1/graph/subgraph?entity=...`（按实体返回子图）

会话上下文由后端 `InMemorySaver` 保存，并同步镜像到 Redis；前端同时把
每次对话保存在浏览器 `localStorage` 中，因此新建对话不会删除旧对话。

说明：

- 前端刷新后仍能看到历史对话；
- 配置并启动 Redis 后，后端进程重启会从 Redis 回填会话；
- Redis 不可用时自动退化为纯 `InMemorySaver`，重启后上下文会清空；
- 每次请求会把最近 8 条消息作为上下文传给模型。

## 构建

```powershell
npm run build
npm run preview
```

预览地址：

```text
http://127.0.0.1:4173
```

生产部署时，把 `/api` 反向代理到 FastAPI 即可；也可通过 `VITE_API_BASE`
指定同源代理前缀。

## 功能

- 三栏工作台：左侧历史对话、中间对话、右侧知识图谱
- 症状与疾病问答
- 多轮会话上下文
- 每次对话独立保存到 localStorage，新建对话不会删除旧对话
- 历史对话切换、删除
- 刷新页面后恢复当前会话和历史列表
- 参考依据折叠展示
- 逐字打字输出（后端当前返回完整 JSON，前端模拟流式效果）
- 可展开的“处理过程”面板
- Markdown 回答渲染
- 复制回答
- “发烧了怎么办”返回一般处理建议，不返回疾病名单
- 右侧知识图谱按当前实体和问题类型查询子图，不加载全量图谱
- 统一暖橙色节点，名称写在圆圈里，长名称悬停看全名
- 无查询时显示简洁空状态

## 知识图谱

右侧图谱调用：

```text
GET /v1/graph/subgraph?entity=高血压&types=Symptom&limit=30
```

只返回当前实体、当前问题类型对应的一跳节点，例如：

```text
问症状  → types=Symptom
问药品  → types=Drug
问食品  → types=Food
问检查  → types=Check
问科室  → types=Department
```

右侧不再把疾病、药品、食品等所有类型一起放进图里。

独立页面 `/knowledge-graph` 仍保留，使用静态快照，仅用于演示。

## 边界

- 不包含管理后台
- 不包含登录、注册、个人健康档案
- 对话持久化依赖 Redis；未配置 Redis 时只保留进程内记忆
- 不包含诊断、处方
