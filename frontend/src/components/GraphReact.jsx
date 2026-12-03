import React, { useEffect, useRef, useState } from 'react'
import ForceGraph2D from 'react-force-graph-2d'

const NODE_COLOR = '#E39A4A'

const COLORS = {
  Disease: NODE_COLOR,
  Symptom: NODE_COLOR,
  Drug: NODE_COLOR,
  Food: NODE_COLOR,
  Check: NODE_COLOR,
  Department: NODE_COLOR,
  Producer: NODE_COLOR,
}

const LABELS = {
  Disease: '疾病',
  Symptom: '症状',
  Drug: '药品',
  Food: '食品',
  Check: '检查',
  Department: '科室',
  Producer: '厂商',
}

const shortLabel = (name) => {
  const text = String(name || '')
  return text.length > 4 ? `${text.slice(0, 4)}…` : text
}

const nodeRadius = (node) => {
  const length = Array.from(String(node.name || '')).length
  return Math.min(15, Math.max(9, 8 + Math.min(length, 5) * 1.05))
}

const nodeCanvasObject = (node, ctx, globalScale) => {
  // 类型筛选时，用一个无文字的小锚点承载关系线。
  if (node.type === 'Focus') {
    ctx.save()
    ctx.beginPath()
    ctx.arc(node.x, node.y, 3, 0, Math.PI * 2)
    ctx.fillStyle = '#E39A4A'
    ctx.fill()
    ctx.restore()
    return
  }

  const radius = nodeRadius(node)

  ctx.save()

  // 统一暖橙色，节点外圈保留轻微光晕。
  ctx.beginPath()
  ctx.arc(node.x, node.y, radius + 2, 0, Math.PI * 2)
  ctx.fillStyle = 'rgba(227, 154, 74, 0.18)'
  ctx.fill()

  ctx.beginPath()
  ctx.arc(node.x, node.y, radius, 0, Math.PI * 2)
  ctx.fillStyle = NODE_COLOR
  ctx.fill()
  ctx.lineWidth = 0.8
  ctx.strokeStyle = 'rgba(255, 243, 226, 0.62)'
  ctx.stroke()

  // 名称直接写在圆圈内部，长名称省略，悬停可看全名。
  const fontSize = Math.max(3.6, 8.1 / globalScale)
  ctx.font = `600 ${fontSize}px "Microsoft YaHei", "PingFang SC", sans-serif`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillStyle = '#1f1a13'
  ctx.fillText(shortLabel(node.name), node.x, node.y + 0.4)

  ctx.restore()
}

export default function GraphReact({ graphData, onNodeClick }) {
  const graphRef = useRef(null)
  const hostRef = useRef(null)
  const [size, setSize] = useState({ width: 0, height: 0 })

  useEffect(() => {
    const host = hostRef.current
    if (!host) return undefined
    const measure = () => {
      const rect = host.getBoundingClientRect()
      setSize({ width: Math.max(1, rect.width), height: Math.max(1, rect.height) })
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(host)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const timer = window.setTimeout(() => {
      graphRef.current?.zoomToFit?.(500, 35)
    }, 700)
    return () => window.clearTimeout(timer)
  }, [graphData, size.width, size.height])

  return (
    <div ref={hostRef} style={{ width: '100%', height: '100%' }}>
      {size.width > 1 && (
        <ForceGraph2D
          ref={graphRef}
          graphData={graphData}
          width={size.width}
          height={size.height}
          backgroundColor="#fcfefc"
          nodeRelSize={5}
          nodeVal={(node) => (node.type === 'Disease' ? 5 : 2.2)}
          nodeColor={(node) => COLORS[node.type] || '#8ba39e'}
          nodeLabel={(node) => `${LABELS[node.type] || node.type}：${node.name}`}
          nodeCanvasObject={nodeCanvasObject}
          nodeCanvasObjectMode={() => 'replace'}
          nodePointerAreaPaint={(node, color, ctx) => {
            const radius = node.type === 'Focus' ? 4 : nodeRadius(node) + 2
            ctx.fillStyle = color
            ctx.beginPath()
            ctx.arc(node.x, node.y, radius, 0, Math.PI * 2)
            ctx.fill()
          }}
          linkColor={() => 'rgba(95, 140, 116, 0.24)'}
          linkWidth={0.6}
          linkDistance={60}
          linkDirectionalArrowLength={3}
          linkDirectionalArrowRelPos={0.92}
          linkLabel={(link) => link.type}
          onNodeClick={(node) => onNodeClick?.(node)}
          cooldownTicks={160}
          d3AlphaDecay={0.022}
          d3VelocityDecay={0.3}
          warmupTicks={60}
        />
      )}
    </div>
  )
}
