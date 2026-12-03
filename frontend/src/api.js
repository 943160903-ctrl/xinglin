// 后端接口封装。
// 开发环境由 Vite 代理 /api -> http://127.0.0.1:8000。
// 生产环境可以用 VITE_API_BASE 指向同源反向代理的 /api 前缀。
const API_BASE = (import.meta.env.VITE_API_BASE || '/api').replace(/\/+$/, '')

async function request(path, options = {}) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), options.timeout ?? 60000)

  try {
    const response = await fetch(`${API_BASE}${path}`, {
      ...options,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...(options.headers || {}),
      },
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
        payload?.error?.message ||
        payload?.detail?.[0]?.msg ||
        (typeof payload?.detail === 'string' ? payload.detail : null) ||
        payload?.message ||
        `请求失败（HTTP ${response.status}）`
      throw new Error(message)
    }

    return payload
  } catch (error) {
    if (error.name === 'AbortError') {
      throw new Error('请求超时，请稍后重试。')
    }
    throw error
  } finally {
    clearTimeout(timer)
  }
}

export function getHealth() {
  return request('/health', { method: 'GET', timeout: 8000 })
}

export function askQuestion(question, useCache = true) {
  return request('/v1/chat', {
    method: 'POST',
    body: JSON.stringify({
      question,
      use_cache: useCache,
    }),
  })
}

export function askConversation(question, threadId, useCache = true) {
  return request('/v1/conversation/chat', {
    method: 'POST',
    body: JSON.stringify({
      question,
      thread_id: threadId,
      use_cache: useCache,
    }),
  })
}

export function getConversationHistory(threadId) {
  return request(`/v1/conversation/${encodeURIComponent(threadId)}`, {
    method: 'GET',
  })
}

export function clearConversation(threadId) {
  return request(`/v1/conversation/${encodeURIComponent(threadId)}`, {
    method: 'DELETE',
  })
}

export function getGraphSubgraph(entity, types = [], limit = 30) {
  const params = `entity=${encodeURIComponent(entity)}&limit=${limit}`
  const typeQuery = types?.length
    ? `&types=${encodeURIComponent(types.join(','))}`
    : ''
  return request(`/v1/graph/subgraph?${params}${typeQuery}`, {
    method: 'GET',
  })
}
