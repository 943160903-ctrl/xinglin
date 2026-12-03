<script setup>
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'

const KEY_STORAGE = 'xinglin_admin_key'
const API_BASE = '/api'

const adminKey = ref(sessionStorage.getItem(KEY_STORAGE) || '')
const authed = ref(false)
const active = ref('graph')
const loginLoading = ref(false)

const overview = ref(null)
const overviewLoading = ref(false)

const entityTypes = [
  { value: 'Disease', label: '疾病' },
  { value: 'Symptom', label: '症状' },
  { value: 'Drug', label: '药品' },
  { value: 'Food', label: '食品' },
  { value: 'Check', label: '检查' },
  { value: 'Department', label: '科室' },
  { value: 'Producer', label: '生产厂商' },
]

const relationTypes = [
  { value: 'has_symptom', label: '疾病 → 症状', source: 'Disease', target: 'Symptom' },
  { value: 'acompany_with', label: '疾病 → 并发症', source: 'Disease', target: 'Disease' },
  { value: 'do_eat', label: '疾病 → 宜吃食品', source: 'Disease', target: 'Food' },
  { value: 'recommand_eat', label: '疾病 → 推荐食品', source: 'Disease', target: 'Food' },
  { value: 'no_eat', label: '疾病 → 忌吃食品', source: 'Disease', target: 'Food' },
  { value: 'need_check', label: '疾病 → 检查', source: 'Disease', target: 'Check' },
  { value: 'recommand_drug', label: '疾病 → 推荐药品', source: 'Disease', target: 'Drug' },
  { value: 'command_drug', label: '疾病 → 常用药品', source: 'Disease', target: 'Drug' },
  { value: 'belongs_to', label: '疾病 → 科室', source: 'Disease', target: 'Department' },
  { value: 'drugs_of', label: '药品 → 生产厂商', source: 'Drug', target: 'Producer' },
]

const relationType = ref('has_symptom')
const relationSourceType = ref('Disease')
const relationTargetType = ref('Symptom')
const relationSourceName = ref('')
const relationTargetName = ref('')
const relationFilter = ref('')
const relations = ref([])
const relationsLoading = ref(false)

const selectedType = ref('Disease')
const keyword = ref('')
const nodes = ref([])
const nodesLoading = ref(false)
const nodeDialog = ref(false)
const nodeSaving = ref(false)
const editing = ref(false)
const form = reactive({
  entity_type: 'Disease',
  name: '',
  new_name: '',
  propertiesText: '{}',
})

const fileInput = ref(null)
const selectedFile = ref(null)
const uploadJob = ref(null)
const uploadLoading = ref(false)
let pollTimer = null

const typeLabel = (value) =>
  entityTypes.find((item) => item.value === value)?.label || value

const propsText = (node) => {
  const properties = node?.properties || {}
  const clean = Object.fromEntries(
    Object.entries(properties).filter(
      ([key]) => !['name', 'embedding', 'vector'].includes(key),
    ),
  )
  return JSON.stringify(clean, null, 2)
}

async function api(path, options = {}) {
  const headers = {
    'X-Admin-Key': adminKey.value,
    ...(options.headers || {}),
  }
  if (!(options.body instanceof FormData) && options.body !== undefined) {
    headers['Content-Type'] = 'application/json'
  }

  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  })
  const text = await response.text()
  let payload = null
  try {
    payload = text ? JSON.parse(text) : null
  } catch {
    payload = null
  }

  if (!response.ok) {
    const message =
      payload?.detail?.[0]?.msg ||
      (typeof payload?.detail === 'string' ? payload.detail : null) ||
      payload?.error?.message ||
      payload?.message ||
      `请求失败（HTTP ${response.status}）`
    throw new Error(message)
  }
  return payload
}

const login = async () => {
  if (!adminKey.value.trim()) {
    ElMessage.warning('请输入后台管理密钥。')
    return
  }
  loginLoading.value = true
  try {
    await api('/admin/overview')
    sessionStorage.setItem(KEY_STORAGE, adminKey.value.trim())
    adminKey.value = adminKey.value.trim()
    authed.value = true
    // 概览统计可能较慢，不要阻塞节点列表首屏。
    loadOverview()
    await loadNodes()
    ElMessage.success('后台管理已连接。')
  } catch (error) {
    authed.value = false
    ElMessage.error(error.message)
  } finally {
    loginLoading.value = false
  }
}

const logout = () => {
  authed.value = false
  sessionStorage.removeItem(KEY_STORAGE)
  overview.value = null
  nodes.value = []
}

const loadOverview = async () => {
  if (!adminKey.value) return
  overviewLoading.value = true
  try {
    overview.value = await api('/admin/overview')
  } catch (error) {
    ElMessage.error(error.message)
  } finally {
    overviewLoading.value = false
  }
}

const loadNodes = async () => {
  if (!adminKey.value) return
  nodesLoading.value = true
  try {
    const params = new URLSearchParams({
      entity_type: selectedType.value,
      q: keyword.value.trim(),
      limit: '50',
    })
    const data = await api(`/admin/knowledge/search?${params}`)
    nodes.value = data.items || []
  } catch (error) {
    ElMessage.error(error.message)
  } finally {
    nodesLoading.value = false
  }
}

const relationSpec = computed(
  () => relationTypes.find((item) => item.value === relationType.value),
)

const relationLabel = (value) =>
  relationTypes.find((item) => item.value === value)?.label || value

const onRelationTypeChange = () => {
  const spec = relationSpec.value
  if (!spec) return
  relationSourceType.value = spec.source
  relationTargetType.value = spec.target
  relationSourceName.value = ''
  relationTargetName.value = ''
}

const loadRelations = async () => {
  if (!adminKey.value) return
  relationsLoading.value = true
  try {
    const params = new URLSearchParams({
      relation_type: relationFilter.value,
      limit: '50',
    })
    const data = await api(`/admin/knowledge/relations?${params}`)
    relations.value = data.items || []
  } catch (error) {
    ElMessage.error(error.message)
  } finally {
    relationsLoading.value = false
  }
}

const createRelation = async () => {
  if (!relationSourceName.value.trim() || !relationTargetName.value.trim()) {
    ElMessage.warning('请填写源节点和目标节点名称。')
    return
  }
  try {
    await api('/admin/knowledge/relations', {
      method: 'POST',
      body: JSON.stringify({
        relation_type: relationType.value,
        source_type: relationSourceType.value,
        source_name: relationSourceName.value.trim(),
        target_type: relationTargetType.value,
        target_name: relationTargetName.value.trim(),
      }),
    })
    ElMessage.success('关系已建立。')
    relationSourceName.value = ''
    relationTargetName.value = ''
    await loadRelations()
  } catch (error) {
    ElMessage.error(error.message)
  }
}

const deleteRelation = async (row) => {
  try {
    await ElMessageBox.confirm(
      `确定删除 ${relationLabel(row.relation_type)}：${row.source_name} → ${row.target_name} 吗？`,
      '删除关系',
      {
        confirmButtonText: '删除',
        cancelButtonText: '取消',
        type: 'warning',
      },
    )
  } catch {
    return
  }

  try {
    const params = new URLSearchParams({
      relation_type: row.relation_type,
      source_type: row.source_type,
      source_name: row.source_name,
      target_type: row.target_type,
      target_name: row.target_name,
    })
    await api(`/admin/knowledge/relations?${params}`, { method: 'DELETE' })
    ElMessage.success('关系已删除。')
    await loadRelations()
  } catch (error) {
    ElMessage.error(error.message)
  }
}

const changeTab = async (name) => {
  active.value = name
  if (name === 'overview') await loadOverview()
  if (name === 'graph') await loadNodes()
  if (name === 'relations') await loadRelations()
}

const parseProperties = () => {
  let value
  try {
    value = JSON.parse(form.propertiesText || '{}')
  } catch {
    throw new Error('属性必须是合法 JSON。')
  }
  if (!value || Array.isArray(value) || typeof value !== 'object') {
    throw new Error('属性必须是 JSON 对象。')
  }
  return value
}

const openCreate = () => {
  editing.value = false
  form.entity_type = selectedType.value
  form.name = ''
  form.new_name = ''
  form.propertiesText = '{}'
  nodeDialog.value = true
}

const openEdit = (node) => {
  editing.value = true
  form.entity_type = selectedType.value
  form.name = node.name || ''
  form.new_name = node.name || ''
  form.propertiesText = propsText(node)
  nodeDialog.value = true
}

const saveNode = async () => {
  if (!form.name.trim()) {
    ElMessage.warning('节点名称不能为空。')
    return
  }
  let properties
  try {
    properties = parseProperties()
  } catch (error) {
    ElMessage.error(error.message)
    return
  }

  nodeSaving.value = true
  try {
    const body = {
      entity_type: form.entity_type,
      name: form.name.trim(),
      new_name: editing.value ? form.new_name.trim() || null : null,
      properties,
    }
    if (editing.value) {
      await api('/admin/knowledge/nodes', {
        method: 'PUT',
        body: JSON.stringify(body),
      })
      ElMessage.success('节点已更新。')
    } else {
      await api('/admin/knowledge/nodes', {
        method: 'POST',
        body: JSON.stringify(body),
      })
      ElMessage.success('节点已创建。')
    }
    nodeDialog.value = false
    await loadNodes()
    await loadOverview()
  } catch (error) {
    ElMessage.error(error.message)
  } finally {
    nodeSaving.value = false
  }
}

const deleteNode = async (node) => {
  try {
    await ElMessageBox.confirm(
      `确定删除「${node.name}」吗？仍有关系的节点会被后端阻止。`,
      '删除节点',
      {
        confirmButtonText: '删除',
        cancelButtonText: '取消',
        type: 'warning',
      },
    )
  } catch {
    return
  }

  try {
    const params = new URLSearchParams({
      entity_type: selectedType.value,
      name: node.name,
    })
    await api(`/admin/knowledge/nodes?${params}`, { method: 'DELETE' })
    ElMessage.success('节点已删除。')
    await loadNodes()
    await loadOverview()
  } catch (error) {
    ElMessage.error(error.message)
  }
}

const chooseFile = () => fileInput.value?.click()

const onFileChange = (event) => {
  const file = event.target.files?.[0]
  if (!file) return
  if (!file.name.toLowerCase().endsWith('.pdf')) {
    ElMessage.warning('只支持 PDF 文件。')
    event.target.value = ''
    return
  }
  if (file.size > 80 * 1024 * 1024) {
    ElMessage.warning('PDF 不能超过 80MB。')
    event.target.value = ''
    return
  }
  selectedFile.value = file
  uploadJob.value = null
  event.target.value = ''
}

const stopPolling = () => {
  if (pollTimer) {
    clearTimeout(pollTimer)
    pollTimer = null
  }
}

const pollJob = async (jobId) => {
  try {
    const job = await api(`/admin/documents/upload/${jobId}`)
    uploadJob.value = job
    if (job.status === 'succeeded' || job.status === 'failed') {
      uploadLoading.value = false
      stopPolling()
      if (job.status === 'succeeded') {
        ElMessage.success('文件已入库。')
        await loadOverview()
      } else {
        ElMessage.error(job.error || '文件入库失败。')
      }
      return
    }
    pollTimer = setTimeout(() => pollJob(jobId), 1200)
  } catch (error) {
    uploadLoading.value = false
    stopPolling()
    ElMessage.error(error.message)
  }
}

const startUpload = async () => {
  if (!selectedFile.value || uploadLoading.value) return
  uploadLoading.value = true
  uploadJob.value = null

  const body = new FormData()
  body.append('file', selectedFile.value)
  try {
    const data = await api('/admin/documents/upload', {
      method: 'POST',
      body,
    })
    uploadJob.value = data
    pollJob(data.job_id)
  } catch (error) {
    uploadLoading.value = false
    ElMessage.error(error.message)
  }
}

const reportSummary = computed(() => {
  const report = uploadJob.value?.report
  if (!report) return null
  const files = report.files || []
  return {
    files: files.length,
    indexed: report.indexed_chunks ?? 0,
    duration: report.duration_seconds ?? 0,
    skipped: files.filter((item) => item.status === 'skipped').length,
    failed: files.filter((item) => item.status === 'failed').length,
  }
})

onMounted(async () => {
  if (adminKey.value) {
    await login()
  }
})

onBeforeUnmount(stopPolling)
</script>

<template>
  <div class="admin-shell">
    <header class="admin-header">
      <div class="admin-brand">
        <div class="admin-mark">杏</div>
        <div>
          <div class="admin-title">杏林大健康 · 后台管理</div>
          <div class="admin-sub">知识图谱维护与资料入库</div>
        </div>
      </div>
      <div class="admin-header-actions">
        <a href="http://127.0.0.1:5173" target="_blank" rel="noreferrer">
          打开智能体
        </a>
        <el-button v-if="authed" text @click="logout">退出</el-button>
      </div>
    </header>

    <main v-if="!authed" class="admin-login">
      <section class="login-card">
        <p class="login-eyebrow">ADMIN CONSOLE</p>
        <h1>进入后台管理</h1>
        <p class="login-copy">
          使用后端 `.env` 中配置的 `ADMIN_API_KEY`。后台与智能体页面独立运行。
        </p>
        <el-input
          v-model="adminKey"
          type="password"
          show-password
          size="large"
          placeholder="X-Admin-Key"
          @keyup.enter="login"
        />
        <el-button
          type="primary"
          size="large"
          class="login-button"
          :loading="loginLoading"
          @click="login"
        >
          连接后台
        </el-button>
      </section>
    </main>

    <main v-else class="admin-layout">
      <aside class="admin-sidebar">
        <button
          class="admin-nav-item"
          :class="{ active: active === 'graph' }"
          type="button"
          @click="changeTab('graph')"
        >
          <span>图谱节点</span>
          <small>增删改查</small>
        </button>
        <button
          class="admin-nav-item"
          :class="{ active: active === 'relations' }"
          type="button"
          @click="changeTab('relations')"
        >
          <span>关系管理</span>
          <small>建立 / 删除</small>
        </button>
        <button
          class="admin-nav-item"
          :class="{ active: active === 'upload' }"
          type="button"
          @click="changeTab('upload')"
        >
          <span>文件入库</span>
          <small>PDF → 向量库</small>
        </button>
        <button
          class="admin-nav-item"
          :class="{ active: active === 'overview' }"
          type="button"
          @click="changeTab('overview')"
        >
          <span>运行概览</span>
          <small>图谱 / 向量库</small>
        </button>
        <div class="admin-sidebar-note">
          写操作只影响管理端，不改变智能体接口。
        </div>
      </aside>

      <section class="admin-content">
        <template v-if="active === 'graph'">
          <div class="page-heading">
            <div>
              <p class="page-eyebrow">KNOWLEDGE GRAPH</p>
              <h2>图谱节点</h2>
            </div>
            <el-button type="primary" @click="openCreate">新增节点</el-button>
          </div>

          <div class="toolbar">
            <el-select v-model="selectedType" style="width: 160px" @change="loadNodes">
              <el-option
                v-for="item in entityTypes"
                :key="item.value"
                :label="item.label"
                :value="item.value"
              />
            </el-select>
            <el-input
              v-model="keyword"
              clearable
              placeholder="按名称搜索"
              style="max-width: 280px"
              @keyup.enter="loadNodes"
            />
            <el-button @click="loadNodes">查询</el-button>
            <span class="toolbar-count">{{ nodes.length }} 条</span>
          </div>

          <el-table v-loading="nodesLoading" :data="nodes" class="node-table">
            <el-table-column prop="name" label="名称" min-width="180" />
            <el-table-column label="类型" width="110">
              <template #default="{ row }">
                <el-tag size="small" effect="plain">{{ typeLabel(selectedType) }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column label="属性" min-width="300">
              <template #default="{ row }">
                <code class="property-preview">{{ propsText(row).replace(/\s+/g, ' ').slice(0, 180) }}</code>
              </template>
            </el-table-column>
            <el-table-column label="操作" width="150" fixed="right">
              <template #default="{ row }">
                <el-button link type="primary" @click="openEdit(row)">编辑</el-button>
                <el-button link type="danger" @click="deleteNode(row)">删除</el-button>
              </template>
            </el-table-column>
          </el-table>
        </template>

        <template v-else-if="active === 'relations'">
          <div class="page-heading">
            <div>
              <p class="page-eyebrow">RELATION MANAGEMENT</p>
              <h2>关系管理</h2>
            </div>
          </div>

          <section class="relation-create-card">
            <div class="relation-form-grid">
              <label>
                <span>关系类型</span>
                <el-select v-model="relationType" style="width: 100%" @change="onRelationTypeChange">
                  <el-option
                    v-for="item in relationTypes"
                    :key="item.value"
                    :label="item.label"
                    :value="item.value"
                  />
                </el-select>
              </label>
              <label>
                <span>源节点</span>
                <div class="relation-type-tag">{{ typeLabel(relationSourceType) }}</div>
                <el-input v-model="relationSourceName" placeholder="输入精确节点名称" />
              </label>
              <label>
                <span>目标节点</span>
                <div class="relation-type-tag">{{ typeLabel(relationTargetType) }}</div>
                <el-input v-model="relationTargetName" placeholder="输入精确节点名称" />
              </label>
              <div class="relation-submit">
                <el-button type="primary" @click="createRelation">建立关系</el-button>
              </div>
            </div>
            <p class="relation-tip">
              节点名称必须与图谱中已有名称完全一致；关系方向由关系类型决定。
            </p>
          </section>

          <div class="toolbar relation-toolbar">
            <el-select
              v-model="relationFilter"
              clearable
              placeholder="全部关系类型"
              style="width: 220px"
              @change="loadRelations"
            >
              <el-option
                v-for="item in relationTypes"
                :key="item.value"
                :label="item.label"
                :value="item.value"
              />
            </el-select>
            <el-button @click="loadRelations">刷新关系列表</el-button>
            <span class="toolbar-count">{{ relations.length }} 条</span>
          </div>

          <el-table v-loading="relationsLoading" :data="relations" class="node-table">
            <el-table-column label="关系" min-width="190">
              <template #default="{ row }">
                <el-tag size="small" effect="plain">{{ relationLabel(row.relation_type) }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column label="源节点" min-width="180">
              <template #default="{ row }">{{ row.source_name }}</template>
            </el-table-column>
            <el-table-column label="方向" width="60" align="center">
              <template #default>→</template>
            </el-table-column>
            <el-table-column label="目标节点" min-width="180">
              <template #default="{ row }">{{ row.target_name }}</template>
            </el-table-column>
            <el-table-column label="操作" width="90" fixed="right">
              <template #default="{ row }">
                <el-button link type="danger" @click="deleteRelation(row)">删除</el-button>
              </template>
            </el-table-column>
          </el-table>
        </template>

        <template v-else-if="active === 'upload'">
          <div class="page-heading">
            <div>
              <p class="page-eyebrow">DOCUMENT INGESTION</p>
              <h2>文件入库</h2>
            </div>
          </div>

          <section class="upload-card">
            <div class="upload-icon">PDF</div>
            <h3>上传医学资料 PDF</h3>
            <p>上传后在后台异步解析、分块、向量化并追加到 Milvus，不清空已有资料。</p>
            <input
              ref="fileInput"
              type="file"
              accept="application/pdf,.pdf"
              hidden
              @change="onFileChange"
            />
            <div class="upload-actions">
              <el-button @click="chooseFile">选择 PDF</el-button>
              <el-button
                type="primary"
                :disabled="!selectedFile || uploadLoading"
                :loading="uploadLoading"
                @click="startUpload"
              >
                开始入库
              </el-button>
            </div>
            <p v-if="selectedFile" class="selected-file">
              已选择：{{ selectedFile.name }}（{{ (selectedFile.size / 1024 / 1024).toFixed(2) }} MB）
            </p>
          </section>

          <section v-if="uploadJob" class="job-card">
            <div class="job-head">
              <strong>任务状态</strong>
              <el-tag
                :type="uploadJob.status === 'succeeded' ? 'success' : uploadJob.status === 'failed' ? 'danger' : 'warning'"
              >
                {{ uploadJob.status }}
              </el-tag>
            </div>
            <p>任务 ID：{{ uploadJob.job_id }}</p>
            <p>文件：{{ uploadJob.filename }}</p>
            <p v-if="uploadJob.error" class="job-error">{{ uploadJob.error }}</p>
            <div v-if="reportSummary" class="job-report">
              <span>文件 {{ reportSummary.files }}</span>
              <span>写入片段 {{ reportSummary.indexed }}</span>
              <span>跳过 {{ reportSummary.skipped }}</span>
              <span>失败 {{ reportSummary.failed }}</span>
              <span>用时 {{ reportSummary.duration.toFixed(1) }}s</span>
            </div>
          </section>
        </template>

        <template v-else>
          <div class="page-heading">
            <div>
              <p class="page-eyebrow">RUNTIME OVERVIEW</p>
              <h2>运行概览</h2>
            </div>
            <el-button :loading="overviewLoading" @click="loadOverview">刷新</el-button>
          </div>

          <div v-if="overview" class="overview-grid">
            <div class="overview-card">
              <span>图谱节点</span>
              <strong>{{ overview.graph?.nodes ?? 0 }}</strong>
            </div>
            <div class="overview-card">
              <span>图谱关系</span>
              <strong>{{ overview.graph?.relationships ?? 0 }}</strong>
            </div>
            <div class="overview-card">
              <span>向量片段</span>
              <strong>{{ overview.vector_store?.chunks ?? 0 }}</strong>
            </div>
            <div class="overview-card">
              <span>资料文件</span>
              <strong>{{ overview.documents?.files ?? 0 }}</strong>
            </div>
          </div>

          <div v-if="overview" class="overview-checks">
            <div class="check-row">
              <span>Neo4j</span>
              <b>{{ overview.graph?.error ? '异常' : '正常' }}</b>
            </div>
            <div class="check-row">
              <span>向量库</span>
              <b>{{ overview.checks?.vector_store || '未知' }}</b>
            </div>
            <div class="check-row">
              <span>LLM</span>
              <b>{{ overview.checks?.llm || '未知' }}</b>
            </div>
          </div>
        </template>
      </section>
    </main>

    <el-dialog
      v-model="nodeDialog"
      :title="editing ? '编辑节点' : '新增节点'"
      width="560px"
    >
      <el-form label-position="top">
        <el-form-item label="实体类型">
          <el-select v-model="form.entity_type" style="width: 100%" :disabled="editing">
            <el-option
              v-for="item in entityTypes"
              :key="item.value"
              :label="item.label"
              :value="item.value"
            />
          </el-select>
        </el-form-item>
        <el-form-item label="名称">
          <el-input v-model="form.name" placeholder="例如：高血压" />
        </el-form-item>
        <el-form-item v-if="editing" label="新名称（可选）">
          <el-input v-model="form.new_name" placeholder="不修改名称时保持原名" />
        </el-form-item>
        <el-form-item label="属性 JSON">
          <el-input
            v-model="form.propertiesText"
            type="textarea"
            :rows="8"
            placeholder='{"description": "..."}'
          />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="nodeDialog = false">取消</el-button>
        <el-button type="primary" :loading="nodeSaving" @click="saveNode">
          保存
        </el-button>
      </template>
    </el-dialog>
  </div>
</template>
