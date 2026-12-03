# 杏林大健康 · 后台管理

独立于智能体前端的管理页面。

## 启动

```powershell
cd D:\杏林\admin-frontend
npm install
npm run dev
```

打开：

```text
http://127.0.0.1:5174
```

智能体仍运行在：

```text
http://127.0.0.1:5173
```

## 鉴权

进入后台需要输入后端 `.env` 中的：

```text
ADMIN_API_KEY
```

前端只把密钥保存在当前浏览器的 `sessionStorage`，请求头使用：

```text
X-Admin-Key
```

## 功能

### 图谱节点

- 按类型浏览
- 名称搜索
- 新增节点
- 编辑名称 / JSON 属性
- 删除节点
- 删除有关系的节点会被后端阻止，并提示关系数量

### 关系管理

支持图谱关系建立和删除：

```text
疾病 → 症状        has_symptom
疾病 → 并发症      acompany_with
疾病 → 宜吃食品    do_eat
疾病 → 推荐食品    recommand_eat
疾病 → 忌吃食品    no_eat
疾病 → 检查        need_check
疾病 → 推荐药品    recommand_drug
疾病 → 常用药品    command_drug
疾病 → 科室        belongs_to
药品 → 生产厂商    drugs_of
```

建立关系时源节点/目标节点必须已存在，名称必须完全一致；方向由关系类型固定。
关系列表可按类型筛选，并逐条删除。

### 文件入库

- 只接受 PDF
- 最大 80MB
- 上传后异步解析、分块、BGE-M3 向量化
- 追加写入 Milvus，不清空已有资料
- 页面轮询任务状态和入库报告

## 与智能体的隔离

后台与智能体使用不同端口：

```text
/admin-frontend  → 5174
/frontend        → 5173
```

后台只调用 `/admin/*` 写接口，不修改 `/v1/chat` 或 `/v1/conversation/chat`。
