import type { LayerMeta, ToolDoc } from '../types'
import { LAYERS } from '../lib/catalog'

export interface CommonProps {
  onHeadings: (h: { id: string; text: string; depth: 2 | 3 }[]) => void
}

/** Compact, copy-pasteable call form: required arguments first, then an ellipsis. */
export function callSignature(tool: ToolDoc): string {
  const required = tool.params.filter((p) => p.required)
  const tail = required.length < tool.params.length ? ', …' : ''
  return `${tool.name}(${required.map((p) => p.name).join(', ')}${tail})`
}

/** "SU-01 … SU-16" eyebrow text for a module page. */
export function planRange(layer: LayerMeta, tools: ToolDoc[]): string {
  if (tools.length === 0) return layer.plan
  const nums = tools.map((tool) => Number(tool.id.split('-')[1])).filter(Number.isFinite)
  return `${layer.plan}-${String(Math.min(...nums)).padStart(2, '0')} … ${String(Math.max(...nums)).padStart(2, '0')}`
}

/** Chapter number, 1-based, for the "chapter" pill. */
export const chapterOf = (layer: LayerMeta) => LAYERS.findIndex((l) => l.key === layer.key) + 1
