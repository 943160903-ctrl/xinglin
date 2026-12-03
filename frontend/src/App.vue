<script setup>
import { computed, nextTick, onMounted, reactive, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import DOMPurify from 'dompurify'
import { marked } from 'marked'
import GraphPanel from './components/GraphPanel.vue'
import { askConversation, clearConversation } from './api'

const HISTORY_KEY = 'xinglin_conversations_v1'
const CURRENT_KEY = 'xinglin_current_thread'

const threadId = ref('')
const messages = ref([])
const conversations = ref([])
const input = ref('')
const loading = ref(false)
const mainRef = ref(null)
let seed = 0

const graphEntity = computed(() => {
  const message = [...messages.value]
    .reverse()
    .find((item) => item.role === 'assistant' && item.entity)
  return message?.entity || ''
})

const graphTypes = computed(() => {
  const message = [...messages.value]
    .reverse()
    .find((item) => item.role === 'assistant' && item.entity)
  return message?.graphTypes || []
})

const graphTypesFor = (data) => {
  const types = []
  for (const intent of data?.intents || []) {
    for (const type of GRAPH_TYPES_BY_INTENT[intent] || []) {
      if (!types.includes(type)) types.push(type)
    }
  }
  return types
}

const suggestions = [
  '发烧了怎么办？',
  '高血压有什么症状？',
  '最近总感觉累、睡不好，应该注意什么？',
]

const GRAPH_TYPES_BY_INTENT = {
  disease_symptom: ['Symptom'],
  symptom_disease: ['Disease'],
  disease_complication: ['Disease'],
  disease_forbidden_food: ['Food'],
  disease_recommended_food: ['Food'],
  food_forbidden_disease: ['Disease'],
  food_recommended_disease: ['Disease'],
  disease_drug: ['Drug'],
  drug_disease: ['Disease'],
  disease_check: ['Check'],
  check_disease: ['Disease'],
  disease_department: ['Department'],
  department_disease: ['Disease'],
  drug_producer: ['Producer'],
  disease_drug_producer: ['Drug'],
  symptom_advice: ['Symptom'],
}

const makeId = () => {
  if (window.crypto?.randomUUID) return window.crypto.randomUUID()
  return `thread-${Date.now()}-${Math.random().toString(16).slice(2)}`
}

const now = () =>
  new Date().toLocaleTimeString('zh-CN', {
    hour: '2-digit',
    minute: '2-digit',
  })

const nextId = () => {
  seed += 1
  return seed
}

const renderAnswer = (text) => {
  if (!text) return ''
  return DOMPurify.sanitize(
    marked.parse(text, {
      breaks: true,
      gfm: true,
    }),
  )
}

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

const streamAssistant = async (assistant, text) => {
  // 后端当前返回完整 JSON，没有 SSE；这里用逐字渲染模拟流式输出。
  assistant.streaming = true
  const chars = Array.from(text)
  for (let index = 0; index < chars.length; index += 2) {
    assistant.text = chars.slice(0, index + 2).join('')
    await delay(14)
    if (index % 20 === 0) {
      scrollToBottom()
    }
  }
  assistant.text = text
  assistant.streaming = false
  scrollToBottom()
}

const buildSteps = (data) => {
  const source = data?.source || ''
  const intents = data?.intents || []
  const routeLabels = {
    graph: '知识图谱单路',
    rag: 'RAG 单路',
    hybrid: '双路召回',
  }
  const steps = [{ label: '理解问题', detail: '大模型识别意图、实体与路径', status: 'done' }]

  if (data?.retrieval_route) {
    steps.push({
      label: `检索路径：${routeLabels[data.retrieval_route] || data.retrieval_route}`,
      detail: '由大模型判断',
      status: 'done',
    })
  }

  if (source === 'compound') {
    steps.push({ label: '拆解复合问题', detail: '分别处理多个健康问题', status: 'done' })
  }

  if (source === 'rule') {
    steps.push({
      label: intents.includes('symptom_advice') ? '匹配健康建议规则' : '应用安全/固定规则',
      detail: '命中确定性策略',
      status: 'done',
    })
  } else {
    const route = data?.retrieval_route
    if (route === 'graph') {
      steps.push({ label: '检索知识图谱', detail: '仅 Neo4j 单路', status: 'done' })
    } else if (route === 'rag') {
      steps.push({ label: '检索医学资料', detail: '仅 Milvus 单路', status: 'done' })
    } else {
      steps.push({ label: '检索知识图谱', detail: 'Neo4j 实体与关系', status: 'done' })
      steps.push({ label: '检索医学资料', detail: 'Milvus 向量召回', status: 'done' })
      if (route === 'hybrid' || source === 'hybrid' || source === 'compound') {
        steps.push({ label: '融合多路结果', detail: '图谱 + 文献', status: 'done' })
      }
    }
  }

  steps.push({
    label: '校验与组织回答',
    detail: data?.evidence_status === 'supported' ? '依据已检查' : '生成最终回答',
    status: 'done',
  })
  return steps
}

const scrollToBottom = async () => {
  await nextTick()
  if (mainRef.value) {
    mainRef.value.scrollTop = mainRef.value.scrollHeight
  }
}

const nowIso = () => new Date().toISOString()

const formatConversationTime = (value) => {
  if (!value) return ''
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return ''
  return date.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

const titleFromConversation = (items) => {
  const firstUser = items.find((item) => item.role === 'user' && item.text)
  if (!firstUser) return '新对话'
  const text = String(firstUser.text).replace(/\s+/g, ' ').trim()
  return text.length > 28 ? `${text.slice(0, 28)}…` : text
}

const persistConversations = () => {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(conversations.value))
  } catch {
    // 浏览器存储满/不可用时不影响当前对话。
  }
}

const createConversation = () => {
  const conversation = {
    id: makeId(),
    title: '新对话',
    createdAt: nowIso(),
    updatedAt: nowIso(),
    messages: [],
  }
  conversations.value.unshift(conversation)
  threadId.value = conversation.id
  messages.value = []
  localStorage.setItem(CURRENT_KEY, conversation.id)
  persistConversations()
  return conversation
}

const saveCurrentConversation = () => {
  const conversation = conversations.value.find(
    (item) => item.id === threadId.value,
  )
  if (!conversation) return
  conversation.messages = JSON.parse(JSON.stringify(messages.value))
  conversation.title = titleFromConversation(conversation.messages)
  conversation.updatedAt = nowIso()
  persistConversations()
}

const initConversations = () => {
  try {
    const stored = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]')
    if (Array.isArray(stored)) conversations.value = stored
  } catch {
    conversations.value = []
  }

  const currentId = localStorage.getItem(CURRENT_KEY)
  const current = conversations.value.find((item) => item.id === currentId)

  if (current) {
    threadId.value = current.id
    messages.value = current.messages || []
    return
  }

  // 兼容旧版本 sessionStorage 中的 thread_id。
  const legacyId = sessionStorage.getItem('xinglin_conversation_thread')
  if (legacyId) {
    const legacy = {
      id: legacyId,
      title: '历史对话',
      createdAt: nowIso(),
      updatedAt: nowIso(),
      messages: [],
    }
    conversations.value.unshift(legacy)
    threadId.value = legacy.id
    messages.value = []
    localStorage.setItem(CURRENT_KEY, legacy.id)
    persistConversations()
    return
  }

  createConversation()
}

const send = async (override) => {
  const question = String(override ?? input.value).trim()
  if (!question || loading.value) return
  if (question.length > 1000) {
    ElMessage.warning('问题不能超过 1000 个字符。')
    return
  }

  input.value = ''
  messages.value.push({
    id: nextId(),
    role: 'user',
    text: question,
    time: now(),
  })
  saveCurrentConversation()

  const assistant = reactive({
    id: nextId(),
    role: 'assistant',
    text: '',
    time: now(),
    loading: true,
    streaming: false,
    error: false,
    citations: [],
    entity: null,
    graphTypes: [],
    steps: [{ label: '理解问题', detail: '正在识别意图与实体', status: 'running' }],
    showSteps: false,
  })
  messages.value.push(assistant)
  loading.value = true
  scrollToBottom()

  try {
    const data = await askConversation(question, threadId.value)
    const answer = data?.answer?.trim() || '服务没有返回回答。'

    assistant.loading = false
    assistant.steps = buildSteps(data)
    assistant.citations = data?.citations || []
    assistant.entity = data?.entity || null
    assistant.graphTypes = graphTypesFor(data)
    if (data?.thread_id && data.thread_id !== threadId.value) {
      threadId.value = data.thread_id
      localStorage.setItem(CURRENT_KEY, threadId.value)
    }

    // 逐字输出，形成实时打字效果。
    await streamAssistant(assistant, answer)
    saveCurrentConversation()
  } catch (error) {
    assistant.loading = false
    assistant.error = true
    assistant.steps = [
      { label: '处理请求', detail: '请求失败', status: 'error' },
    ]
    assistant.text = error.message || '请求失败，请稍后重试。'
    saveCurrentConversation()
  } finally {
    loading.value = false
    scrollToBottom()
  }
}

const newThread = () => {
  if (loading.value) return
  saveCurrentConversation()
  createConversation()
  input.value = ''
}

const switchConversation = async (conversation) => {
  if (loading.value || conversation.id === threadId.value) return
  saveCurrentConversation()
  threadId.value = conversation.id
  messages.value = JSON.parse(JSON.stringify(conversation.messages || []))
  localStorage.setItem(CURRENT_KEY, conversation.id)
  await scrollToBottom()
}

const deleteConversation = async (conversation) => {
  try {
    await ElMessageBox.confirm(
      `确定删除「${conversation.title}」吗？`,
      '删除对话',
      {
        confirmButtonText: '删除',
        cancelButtonText: '取消',
        type: 'warning',
      },
    )
  } catch {
    return
  }

  conversations.value = conversations.value.filter(
    (item) => item.id !== conversation.id,
  )

  // 同步清理后端 InMemorySaver 中的会话；失败不影响前端删除。
  clearConversation(conversation.id).catch(() => {})

  if (conversation.id === threadId.value) {
    messages.value = []
    if (!conversations.value.length) {
      createConversation()
    } else {
      const next = conversations.value[0]
      threadId.value = next.id
      messages.value = JSON.parse(JSON.stringify(next.messages || []))
      localStorage.setItem(CURRENT_KEY, next.id)
    }
  }

  persistConversations()
  await scrollToBottom()
}

const clearCurrent = async () => {
  if (!messages.value.length) return
  try {
    await ElMessageBox.confirm('确定清空当前对话吗？', '清空对话', {
      confirmButtonText: '清空',
      cancelButtonText: '取消',
      type: 'warning',
    })
    await clearConversation(threadId.value)
    messages.value = []
    saveCurrentConversation()
  } catch {
    // 用户取消
  }
}

const copyAnswer = async (message) => {
  try {
    await navigator.clipboard.writeText(message.text || '')
    ElMessage.success('回答已复制。')
  } catch {
    ElMessage.error('复制失败，请手动选择文本。')
  }
}

const onEnter = (event) => {
  if (event.isComposing) return
  event.preventDefault()
  send()
}

onMounted(async () => {
  initConversations()
  await scrollToBottom()
})
</script>

<template>
  <div class="workspace-shell">
    <aside class="history-sidebar">
      <div class="history-brand">
        <div class="conversation-mark">杏</div>
        <div>
          <div class="conversation-name">杏林大健康</div>
          <div class="conversation-sub">健康咨询助手</div>
        </div>
      </div>

      <button class="sidebar-new-button" type="button" @click="newThread">
        <span>＋</span>
        新对话
      </button>

      <div class="sidebar-section-label">
        历史对话
        <span>{{ conversations.length }}</span>
      </div>

      <div class="sidebar-history-list">
        <button
          v-for="conversation in conversations"
          :key="conversation.id"
          class="sidebar-history-item"
          :class="{ active: conversation.id === threadId }"
          type="button"
          @click="switchConversation(conversation)"
        >
          <span class="sidebar-history-title">{{ conversation.title }}</span>
          <span class="sidebar-history-meta">
            {{ formatConversationTime(conversation.updatedAt) }}
          </span>
          <span
            class="sidebar-history-delete"
            title="删除对话"
            @click.stop="deleteConversation(conversation)"
          >×</span>
        </button>

        <p v-if="!conversations.length" class="sidebar-empty">还没有历史对话</p>
      </div>

      <div class="sidebar-bottom">
        <p>对话记录保存在本地</p>
        <p class="sidebar-bottom-muted">仅提供健康信息参考</p>
      </div>
    </aside>

    <section class="chat-workspace">
      <header class="conversation-header chat-header">
        <div>
          <div class="workspace-kicker">CONSULTATION</div>
          <h1>健康咨询</h1>
        </div>
        <div class="conversation-actions">
          <el-button text @click="clearCurrent">清空对话</el-button>
        </div>
      </header>

      <main ref="mainRef" class="conversation-main">
        <div class="conversation-column">
          <section v-if="!messages.length" class="conversation-welcome">
            <p class="welcome-eyebrow">HEALTH CONSULTATION</p>
            <h1>今天想咨询什么？</h1>
            <p class="welcome-copy">
              描述你的情况，我会结合知识图谱和医学资料给出参考信息。
            </p>

            <div class="suggestion-list">
              <button
                v-for="item in suggestions"
                :key="item"
                class="suggestion"
                type="button"
                @click="send(item)"
              >
                <span>{{ item }}</span>
                <span class="suggestion-arrow">↗</span>
              </button>
            </div>

            <p class="welcome-disclaimer">
              本助手仅提供健康信息参考，不构成诊断、处方或治疗建议。
            </p>
          </section>

          <article
            v-for="message in messages"
            :key="message.id"
            class="message"
            :class="message.role"
          >
            <div class="message-role">
              {{ message.role === 'user' ? '你' : '杏林助手' }}
              <span v-if="message.time">{{ message.time }}</span>
            </div>

            <div
              class="message-bubble"
              :class="{ 'message-error': message.error }"
            >
              <div
                v-if="message.role === 'assistant' && message.steps?.length"
                class="process-panel"
              >
                <button
                  class="process-toggle"
                  type="button"
                  @click="message.showSteps = !message.showSteps"
                >
                  <span class="process-title">
                    <span class="process-pulse"></span>
                    处理过程
                  </span>
                  <span class="process-meta">
                    {{ message.steps.length }} 步
                    <span class="process-chevron">{{ message.showSteps ? '⌃' : '⌄' }}</span>
                  </span>
                </button>

                <div v-if="message.showSteps" class="process-body">
                  <div
                    v-for="(step, index) in message.steps"
                    :key="`${message.id}-${index}`"
                    class="process-step"
                    :class="step.status"
                  >
                    <span class="process-dot"></span>
                    <div>
                      <strong>{{ step.label }}</strong>
                      <small v-if="step.detail">{{ step.detail }}</small>
                    </div>
                  </div>
                </div>
              </div>

              <div v-if="message.loading" class="thinking">
                <span></span><span></span><span></span>
                <em>正在整理回答</em>
              </div>

              <template v-else-if="message.role === 'assistant' && !message.error">
                <div
                  class="answer-body"
                  :class="{ 'answer-streaming': message.streaming }"
                  v-html="renderAnswer(message.text)"
                ></div>

                <details
                  v-if="message.citations?.length"
                  class="answer-sources"
                >
                  <summary>参考依据（{{ message.citations.length }}）</summary>
                  <div
                    v-for="(citation, index) in message.citations"
                    :key="`${citation.source}-${citation.page}-${citation.chunk_id}`"
                    class="source-row"
                  >
                    <span class="source-index">[{{ index + 1 }}]</span>
                    <span>{{ citation.source }}</span>
                    <span v-if="citation.page">· 第 {{ citation.page }} 页</span>
                  </div>
                </details>

                <button
                  class="copy-button"
                  type="button"
                  @click="copyAnswer(message)"
                >
                  复制
                </button>
              </template>

              <p v-else class="plain-answer">{{ message.text }}</p>
            </div>
          </article>
        </div>
      </main>

      <footer class="conversation-composer">
        <div class="composer-inner">
          <el-input
            v-model="input"
            type="textarea"
            :rows="2"
            resize="none"
            maxlength="1000"
            placeholder="描述你的问题，例如：发烧了怎么办？"
            @keydown.enter.exact="onEnter"
          />
          <div class="composer-bottom">
            <span>Enter 发送 · Shift + Enter 换行</span>
            <el-button
              type="primary"
              :loading="loading"
              :disabled="!input.trim()"
              @click="send()"
            >
              发送
            </el-button>
          </div>
        </div>
        <p class="composer-disclaimer">
          健康信息仅供参考，不构成诊断、处方或治疗建议。
        </p>
      </footer>
    </section>

    <aside class="graph-sidebar">
      <GraphPanel :entity="graphEntity" :types="graphTypes" />
    </aside>
  </div>
</template>
