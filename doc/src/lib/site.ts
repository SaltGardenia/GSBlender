import { LAYERS } from './catalog'

export interface SitePage {
  path: string
  /** English title — also the translation key. */
  title: string
  /** Sidebar label. */
  short: string
  group: 'start' | 'module' | 'reference'
  plan: string
}

export const PAGES: SitePage[] = [
  { path: '/', title: 'Overview', short: 'Overview', group: 'start', plan: '◒' },
  { path: '/quickstart', title: 'Quick start', short: 'Quick start', group: 'start', plan: '→' },
  { path: '/architecture', title: 'Architecture', short: 'Architecture', group: 'start', plan: '◇' },
  { path: '/reliability', title: 'Reliability', short: 'Reliability', group: 'start', plan: '✓' },
  ...LAYERS.map((l) => ({ path: l.href, title: l.title, short: l.short, group: 'module' as const, plan: l.plan })),
  { path: '/tools', title: 'Tool reference', short: 'All tools', group: 'reference', plan: '∑' },
  { path: '/concepts', title: 'Concepts', short: 'Concepts', group: 'reference', plan: '∂' },
  { path: '/plugins', title: '3DGS plugins', short: '3DGS plugins', group: 'reference', plan: '⌬' },
  { path: '/phase-2', title: 'Phase 2: reasoning', short: 'Reasoning (phase 2)', group: 'reference' as const, plan: '02' },
  { path: '/blender', title: 'Blender integration', short: 'Blender', group: 'reference', plan: 'B' },
]

export const pageIndex = (path: string) => PAGES.findIndex((p) => p.path === path)
export const pageOf = (path: string) => PAGES.find((p) => p.path === path)
export const pageTitle = (path: string) => pageOf(path)?.title ?? 'Docs'
