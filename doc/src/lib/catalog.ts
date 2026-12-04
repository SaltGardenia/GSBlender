import raw from '../../tools.json'
import type { LayerKey, LayerMeta, ToolDoc } from '../types'

export const LAYERS: LayerMeta[] = [
  { key: 'core', plan: 'SU', title: 'Core & Scene Understanding', short: 'Core', subtitle: 'Inspect the asset: geometry, appearance, material status and spatial statistics.', href: '/core', hue: 212 },
  { key: 'perception', plan: 'CO', title: 'Perception', short: 'Perception', subtitle: 'Cameras, view trajectories and every AOV an agent needs to look at an object.', href: '/perception', hue: 268 },
  { key: 'selection', plan: 'GS', title: 'Selection & Regions', short: 'Selection', subtitle: 'Pick gaussians from rules or from what you see, then organise them into regions.', href: '/selection', hue: 196 },
  { key: 'material', plan: 'ME', title: 'Material Editing', short: 'Material', subtitle: 'Read, constrain, smooth, estimate and rebuild PBR material over gaussians and regions.', href: '/material', hue: 330 },
  { key: 'geometry', plan: 'GE', title: 'Geometry Editing', short: 'Geometry', subtitle: 'Move, rotate and repair gaussian geometry, including 2DGS disk frames.', href: '/geometry', hue: 158 },
  { key: 'rendering', plan: 'PR', title: 'Physical Rendering', short: 'Rendering', subtitle: 'Metallic-GGX BRDF, HDRI and direct lights, component AOVs and the IRGS adapter.', href: '/rendering', hue: 36 },
  { key: 'evaluation', plan: 'EV', title: 'Evaluation', short: 'Evaluation', subtitle: 'Image, material and relighting metrics, always labelled by ground-truth availability.', href: '/evaluation', hue: 14 },
  { key: 'history', plan: 'HC', title: 'History & Control', short: 'History', subtitle: 'Transactional edits, undo, checkpoints, budgets and verify-before-commit.', href: '/history', hue: 240 },
]

export const tools: ToolDoc[] = raw as unknown as ToolDoc[]

export const layerMeta = (key: LayerKey): LayerMeta => LAYERS.find((l) => l.key === key) ?? LAYERS[0]

export const toolsOfLayer = (key: LayerKey): ToolDoc[] => tools.filter((t) => t.layer === key)

export const groupsOf = (list: ToolDoc[]): { group: string; tools: ToolDoc[] }[] => {
  const order: string[] = []
  const map = new Map<string, ToolDoc[]>()
  for (const t of list) {
    if (!map.has(t.group)) {
      map.set(t.group, [])
      order.push(t.group)
    }
    map.get(t.group)!.push(t)
  }
  return order.map((group) => ({ group, tools: map.get(group)! }))
}

export const layerCounts = Object.fromEntries(LAYERS.map((l) => [l.key, toolsOfLayer(l.key).length])) as Record<LayerKey, number>

export const totalTools = tools.length

export interface SearchHit {
  kind: 'page' | 'tool'
  href: string
  /** English source strings; the palette translates them at render time. */
  title: string
  meta: string
}

const PAGES: Omit<SearchHit, 'kind'>[] = [
  { href: '/', title: 'Overview', meta: 'What GSBlender is and what it covers' },
  { href: '/quickstart', title: 'Quick start', meta: 'Load, observe, edit, evaluate in five minutes' },
  { href: '/architecture', title: 'Architecture', meta: 'Layers, sessions, render paths and the return protocol' },
  ...LAYERS.map((l) => ({ href: l.href, title: l.title, meta: l.subtitle })),
  { href: '/tools', title: 'Tool reference', meta: `Every tool with parameters (${totalTools})` },
  { href: '/concepts', title: 'Concepts', meta: 'Regions, materials, ID maps, confidence, transactions' },
  { href: '/plugins', title: '3DGS plugins', meta: 'Native gaussian add-ons, import and viewport rendering' },
  { href: '/blender', title: 'Blender integration', meta: 'Scene bridge, Cycles parity, material write-back' },
]

/**
 * `translate` is the current `t()`: pages and descriptions are stored as their
 * English source, so a Chinese query only matches when it is translated first.
 */
export function search(query: string, limit = 10, translate?: (key: string) => string): SearchHit[] {
  const q = query.trim().toLowerCase()
  if (!q) return PAGES.slice(0, 7).map((p) => ({ ...p, kind: 'page' as const }))
  const tr = translate ?? ((key: string) => key)
  const hit = (text: string) => text.toLowerCase().includes(q) || tr(text).toLowerCase().includes(q)
  const pages = PAGES.filter((p) => hit(p.title) || hit(p.meta)).map((p) => ({
    ...p,
    kind: 'page' as const,
  }))
  const ranked = tools
    .map((t) => {
      const name = t.name.toLowerCase()
      const id = t.id.toLowerCase()
      let score = Infinity
      if (name === q || id === q) score = 0
      else if (name.startsWith(q)) score = 1
      else if (name.includes(q)) score = 2
      else if (id.startsWith(q)) score = 3
      else if (hit(t.description)) score = 4
      return { t, score }
    })
    .filter((r) => Number.isFinite(r.score))
    .sort((a, b) => a.score - b.score || a.t.id.localeCompare(b.t.id))
    .slice(0, limit)
    .map(({ t }) => ({
      kind: 'tool' as const,
      href: `${layerMeta(t.layer).href}#${t.name}`,
      title: t.name,
      meta: `${t.id} · ${t.description}`,
    }))
  return [...pages.slice(0, 4), ...ranked]
}
