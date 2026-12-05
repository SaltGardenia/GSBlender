import { useEffect, useMemo, useState } from 'react'
import type { LayerMeta, ToolDoc } from '../types'
import { callSignature } from '../pages/common'
import { to as navTo } from '../lib/router'
import { layerMeta } from '../lib/catalog'
import { useI18n } from '../i18n'

/* ------------------------------------------------------------------ titles -- */

/** Inline link to a chapter: `[[/core|SU]]` style, rendered as a pill link. */
function HeadingAnchor({ id }: { id: string }) {
  const { t } = useI18n()
  const [done, setDone] = useState(false)
  return (
    <button
      className="anchor"
      aria-label={t('Copy a link to this section')}
      data-done={done}
      onClick={() => {
        history.replaceState(null, '', `#${id}`)
        navigator.clipboard?.writeText(`${location.origin}${location.pathname}#${id}`)
        setDone(true)
        window.setTimeout(() => setDone(false), 1200)
      }}
    >
      {done ? '✓' : '#'}
    </button>
  )
}

export function H2({ id, children }: { id: string; children: React.ReactNode }) {
  return (
    <h2 id={id} data-heading="2">
      {children}
      <HeadingAnchor id={id} />
    </h2>
  )
}

export function H3({ id, children }: { id: string; children: React.ReactNode }) {
  return (
    <h3 id={id} data-heading="3">
      {children}
      <HeadingAnchor id={id} />
    </h3>
  )
}

/** Inline cross-reference to a chapter, e.g. `SU`, `CO`. */
export function Anchor({ to, children }: { to: string; children: React.ReactNode }) {
  return (
    <a className="anchor-pill" {...navTo(to)}>
      {children}
    </a>
  )
}

/* --------------------------------------------------------------- page head -- */

export function PageHead({
  layer,
  eyebrow,
  title,
  lede,
  pills,
}: {
  layer?: LayerMeta
  eyebrow: string
  title: string
  lede: React.ReactNode
  pills?: { label: string; value?: string | number }[]
}) {
  const { t } = useI18n()
  return (
    <header
      className="page-head"
      data-hue={layer ? '' : undefined}
      style={layer ? ({ ['--hue' as string]: layer.hue } as React.CSSProperties) : undefined}
    >
      <span className="eyebrow">{eyebrow}</span>
      <h1 className="display">{title}</h1>
      <p className="lede">{lede}</p>
      {pills && pills.length > 0 && (
        <div className="layer-strip">
          {pills.map((p) => (
            <span className="pill" key={p.label}>
              {p.value !== undefined && <b>{p.value}</b>}
              {t(p.label)}
            </span>
          ))}
        </div>
      )}
    </header>
  )
}

/* ---------------------------------------------------------------- callouts -- */

export function Note({
  children,
  kind = 'note',
  title,
}: {
  children: React.ReactNode
  kind?: 'note' | 'warn'
  title?: string
}) {
  return (
    <div className={`callout callout--${kind}`}>
      <span className="callout__icon" aria-hidden>
        {kind === 'warn' ? '!' : 'i'}
      </span>
      <div>
        {title && <strong>{title} </strong>}
        {children}
      </div>
    </div>
  )
}

export function Table({ head, rows }: { head: string[]; rows: React.ReactNode[][] }) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {head.map((h) => (
              <th key={h}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((c, j) => (
                <td key={j}>{c}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function Steps({ items }: { items: { title: string; body: React.ReactNode }[] }) {
  return (
    <ol className="steps">
      {items.map((s) => (
        <li key={s.title}>
          <b>{s.title}</b>
          <span>{s.body}</span>
        </li>
      ))}
    </ol>
  )
}

export function Figure({ src, alt, caption }: { src: string; alt: string; caption: React.ReactNode }) {
  return (
    <figure>
      <img src={src} alt={alt} loading="lazy" />
      <figcaption>{caption}</figcaption>
    </figure>
  )
}

/* ------------------------------------------------------------------- tools -- */

/** One tool card, folded to its header until opened, deep-linkable through `#tool_name`. */
export function ToolRow({ tool, defaultOpen = false }: { tool: ToolDoc; defaultOpen?: boolean }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(defaultOpen)

  useEffect(() => {
    const check = () => {
      if (location.hash === `#${tool.name}`) {
        // a deep link must reveal what it names, then flash it
        setOpen(true)
        const el = document.getElementById(tool.name)
        if (!el) return
        el.scrollIntoView({ block: 'center', behavior: 'smooth' })
        el.classList.add('flash')
        window.setTimeout(() => el?.classList.remove('flash'), 1500)
      }
    }
    check()
    // deferred again: the page transition may still be mounting siblings
    const t = window.setTimeout(check, 320)
    window.addEventListener('hashchange', check)
    return () => {
      window.clearTimeout(t)
      window.removeEventListener('hashchange', check)
    }
  }, [tool.name])

  return (
    <div className="tool" id={tool.name} data-hue={layerMeta(tool.layer).hue} data-open={open}>
      <button
        className="tool__head"
        aria-expanded={open}
        aria-controls={`${tool.name}-panel`}
        onClick={() => setOpen((v) => !v)}
      >
        <span className="tool__id">{tool.id}</span>
        <span className="tool__name">{tool.name}</span>
        <svg className="tool__chev" width="12" height="12" viewBox="0 0 12 12" aria-hidden>
          <path d="M3 4.5 6 7.5 9 4.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
        </svg>
      </button>
      <div className="tool__fold" id={`${tool.name}-panel`} hidden={!open}>
        <div className="tool__body">
          <p className="tool__desc">{t(tool.description)}</p>
          <pre className="tool__sig">{callSignature(tool)}</pre>
          {tool.params.length > 0 && (
            <div className="tool__params">
              {tool.params.map((p) => (
                <span className="param" key={p.name}>
                  <code>{p.name}</code>
                  <span>{p.required ? t('required') : JSON.stringify(p.default)}</span>
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

/** Group a tool list preserving catalogue order. */
/** Per-tool accent: each row takes its chapter's hue. */
export function useLayerHue(tools: ToolDoc[]) {
  return tools.length ? tools[0].layer : null
}

/** Human labels for catalogue groups (they are short machine names). */
export const GROUP_LABEL: Record<string, string> = {
  scene: 'Scene',
  gaussian: 'Gaussian attributes',
  camera: 'Camera control',
  views: 'View generation',
  render: 'Rendering & AOVs',
  select: 'Rule-based selection',
  visual: 'Visual selection',
  semantic: 'Semantic selection',
  region: 'Regions',
  read: 'Read',
  edit: 'Edit',
  advanced: 'Constraints & smoothing',
  reconstruct: 'Reconstruction',
  '2dgs': '2DGS surfaces',
  validate: 'Validation',
  control: 'Render control',
  light: 'Environment & lights',
  irgs: 'Physical pipeline',
  image: 'Image metrics',
  material: 'Material metrics',
  relight: 'Relighting',
  report: 'Diagnostics',
  history: 'History',
  checkpoint: 'Checkpoints',
  camera_views: 'Views',
  group: 'Groups',
}

export const groupLabel = (g: string) => GROUP_LABEL[g] ?? g

export function useGrouped(tools: ToolDoc[]): { group: string; tools: ToolDoc[] }[] {
  const key = tools.map((t) => t.name).join('|')
  return useMemo(() => {
    const order: string[] = []
    const map = new Map<string, ToolDoc[]>()
    for (const t of tools) {
      if (!map.has(t.group)) {
        map.set(t.group, [])
        order.push(t.group)
      }
      map.get(t.group)!.push(t)
    }
    return order.map((group) => ({ group, tools: map.get(group)! }))
  }, [key]) // eslint-disable-line react-hooks/exhaustive-deps
}
