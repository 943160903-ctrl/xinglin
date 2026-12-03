<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import React from 'react'
import { createRoot } from 'react-dom/client'
import GraphReact from './GraphReact.jsx'

const container = ref(null)
const loading = ref(true)
const error = ref('')
const graphData = ref({ nodes: [], links: [] })
const meta = ref(null)
const selected = ref(null)
let root = null

const typeLabels = {
  Disease: '疾病',
  Symptom: '症状',
  Drug: '药品',
  Food: '食品',
  Check: '检查',
  Department: '科室',
  Producer: '厂商',
}

const selectedDegree = computed(() => {
  if (!selected.value) return 0
  return graphData.value.links.filter((link) => {
    const source = typeof link.source === 'object' ? link.source.id : link.source
    const target = typeof link.target === 'object' ? link.target.id : link.target
    return source === selected.value.id || target === selected.value.id
  }).length
})

const typeCounts = computed(() => {
  const counts = {}
  for (const node of graphData.value.nodes) {
    counts[node.type] = (counts[node.type] || 0) + 1
  }
  return counts
})

const renderGraph = () => {
  if (!container.value) return
  if (!root) root = createRoot(container.value)
  root.render(
    React.createElement(GraphReact, {
      graphData: graphData.value,
      onNodeClick: (node) => {
        selected.value = node
      },
    }),
  )
}

onMounted(async () => {
  try {
    const response = await fetch(`${import.meta.env.BASE_URL}knowledge-graph.json`)
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    const payload = await response.json()
    graphData.value = {
      nodes: payload.nodes || [],
      links: payload.links || [],
    }
    meta.value = payload.meta || null
    loading.value = false
    renderGraph()
  } catch (err) {
    loading.value = false
    error.value = err.message || '图谱数据加载失败'
  }
})

onBeforeUnmount(() => {
  root?.unmount()
  root = null
})
</script>

<template>
  <div class="graph-page">
    <header class="graph-header">
      <div class="conversation-brand">
        <div class="conversation-mark">杏</div>
        <div>
          <div class="conversation-name">知识图谱</div>
          <div class="conversation-sub">症状 · 疾病 · 药品关系网络</div>
        </div>
      </div>

      <div class="graph-header-actions">
        <span v-if="meta" class="graph-snapshot">
          快照 {{ meta.generated_at?.replace('T', ' ').slice(0, 16) }}
        </span>
        <el-button text tag="a" href="/">返回对话</el-button>
      </div>
    </header>

    <main class="graph-layout">
      <section class="graph-canvas-wrap">
        <div ref="container" class="graph-canvas"></div>

        <div v-if="loading" class="graph-loading">
          <span></span><span></span><span></span>
          <em>正在加载图谱</em>
        </div>

        <div v-if="error" class="graph-error">
          <strong>图谱加载失败</strong>
          <p>{{ error }}</p>
        </div>

        <div class="graph-hint">拖拽节点 · 滚轮缩放 · 点击节点查看详情</div>
      </section>

      <aside class="graph-sidebar">
        <div class="graph-card">
          <div class="graph-card-title">图谱概览</div>
          <div class="graph-stats">
            <div><strong>{{ graphData.nodes.length }}</strong><span>节点</span></div>
            <div><strong>{{ graphData.links.length }}</strong><span>关系</span></div>
          </div>
          <div class="graph-type-list">
            <div v-for="(count, type) in typeCounts" :key="type" class="graph-type-row">
              <span class="graph-type-dot" :class="`type-${type}`"></span>
              <span>{{ typeLabels[type] || type }}</span>
              <b>{{ count }}</b>
            </div>
          </div>
        </div>

        <div class="graph-card graph-detail">
          <div class="graph-card-title">节点详情</div>
          <template v-if="selected">
            <h3>{{ selected.name }}</h3>
            <el-tag size="small" effect="plain">{{ typeLabels[selected.type] || selected.type }}</el-tag>
            <p>关联关系：{{ selectedDegree }} 条</p>
          </template>
          <p v-else class="graph-empty">点击图谱中的节点查看实体信息</p>
        </div>

        <div class="graph-note">
          {{ meta?.note || '当前为知识图谱快照。' }}
        </div>
      </aside>
    </main>
  </div>
</template>
