<script setup>
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import React from 'react'
import { createRoot } from 'react-dom/client'
import GraphReact from './GraphReact.jsx'
import { getGraphSubgraph } from '../api'

const props = defineProps({
  entity: {
    type: String,
    default: '',
  },
  types: {
    type: Array,
    default: () => [],
  },
})

const container = ref(null)
const graphData = ref({ nodes: [], links: [] })
const loading = ref(false)
const error = ref('')
const selected = ref(null)
const meta = ref(null)
let root = null
let requestSeq = 0

const typeLabels = {
  Disease: '疾病',
  Symptom: '症状',
  Drug: '药品',
  Food: '食品',
  Check: '检查',
  Department: '科室',
  Producer: '厂商',
}

const visibleNodes = computed(() =>
  graphData.value.nodes.filter((node) => !node.focus),
)

const typeCounts = computed(() => {
  const counts = {}
  for (const node of visibleNodes.value) {
    counts[node.type] = (counts[node.type] || 0) + 1
  }
  return counts
})

const unmountGraph = () => {
  root?.unmount()
  root = null
}

const renderGraph = async () => {
  await nextTick()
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

const loadGraph = async () => {
  const current = ++requestSeq
  selected.value = null
  error.value = ''
  graphData.value = { nodes: [], links: [] }
  meta.value = null

  if (!props.entity || !props.types.length) {
    loading.value = false
    unmountGraph()
    return
  }

  loading.value = true
  try {
    const data = await getGraphSubgraph(props.entity, props.types, 30)
    if (current !== requestSeq) return

    const nodes = data.nodes || []
    const links = data.links || []

    // 类型过滤后中心节点不显示；用一个无文字的锚点保留关系线，
    // 这样画面里只出现命中的症状/药品等节点。
    let displayNodes = nodes
    let displayLinks = links
    if (props.types.length && nodes.length > 1 && links.length === 0) {
      const focus = { id: '__focus__', name: '', type: 'Focus', focus: true }
      displayNodes = [focus, ...nodes]
      displayLinks = nodes.map((node) => ({
        source: focus.id,
        target: node.id,
        type: 'related',
      }))
    }

    graphData.value = {
      nodes: displayNodes,
      links: displayLinks,
    }
    meta.value = data
    loading.value = false
    await nextTick()
    if (data.found && nodes.length) {
      await renderGraph()
    } else {
      unmountGraph()
    }
  } catch (err) {
    if (current !== requestSeq) return
    loading.value = false
    error.value = err.message || '图谱加载失败'
    unmountGraph()
  }
}

watch(
  () => [props.entity, props.types.join(',')],
  loadGraph,
  { immediate: true },
)

onBeforeUnmount(() => {
  requestSeq += 1
  unmountGraph()
})
</script>

<template>
  <div class="graph-panel">
    <header class="graph-panel-header">
      <div>
        <div class="graph-panel-kicker">KNOWLEDGE GRAPH</div>
        <h2>知识图谱</h2>
      </div>
      <span v-if="meta?.found" class="graph-panel-count">
        {{ visibleNodes.length }} 节点 · {{ graphData.links.length }} 关系
      </span>
    </header>

    <div v-if="!entity || !types.length" class="graph-panel-empty">
      <div class="graph-empty-icon">⌘</div>
      <strong>提问后展示相关图谱</strong>
      <p>只显示当前问题命中的节点类型，不加载全量图谱。</p>
    </div>

    <div v-else class="graph-panel-body">
      <div ref="container" class="graph-panel-canvas"></div>

      <div v-if="loading" class="graph-panel-loading">
        <span></span><span></span><span></span>
        <em>正在查询图谱</em>
      </div>

      <div v-else-if="error" class="graph-panel-error">
        <strong>图谱加载失败</strong>
        <p>{{ error }}</p>
      </div>

      <div v-else-if="!graphData.nodes.length" class="graph-panel-empty compact">
        <strong>暂无图谱关联</strong>
        <p>{{ entity }} 暂未在图谱中找到关联关系。</p>
      </div>

      <div v-if="selected && !selected.focus" class="graph-selected">
        <span class="graph-selected-type">{{ typeLabels[selected.type] || selected.type }}</span>
        <strong>{{ selected.name }}</strong>
      </div>

      <div v-if="visibleNodes.length" class="graph-legend">
        <span v-for="(count, type) in typeCounts" :key="type" class="graph-legend-item">
          <i class="graph-type-dot" :class="`type-${type}`"></i>
          {{ typeLabels[type] || type }} {{ count }}
        </span>
      </div>

      <div v-if="visibleNodes.length" class="graph-node-list">
        <div class="graph-node-list-head">
          关联实体
          <span>{{ visibleNodes.length }}</span>
        </div>
        <div class="graph-node-chips">
          <button
            v-for="node in visibleNodes"
            :key="node.id"
            class="graph-node-chip"
            :class="[`chip-${node.type}`, { active: selected?.id === node.id }]"
            type="button"
            @click="selected = node"
          >
            {{ node.name }}
          </button>
        </div>
      </div>

      <div class="graph-panel-hint">拖拽节点 · 滚轮缩放 · 点击查看实体</div>
    </div>
  </div>
</template>
