import { useMemo, useState } from 'react'
import { LAYERS, layerMeta, tools } from '../lib/catalog'
import type { LayerKey } from '../types'
import { usePageHeadings } from '../lib/headings'
import type { PageProps } from '../lib/headings'
import { H2, ToolRow } from '../components/doc'
import { useI18n } from '../i18n'

/**
 * The whole catalogue in one place. Filters are instant (no debounce on the
 * input path) and the list is grouped by layer, then by the module's group.
 */
export function ToolsPage({ onHeadings }: PageProps) {
  const { t } = useI18n()
  const [layer, setLayer] = useState<LayerKey | 'all'>('all')
  const [query, setQuery] = useState('')

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return tools.filter((tool) => {
      if (layer !== 'all' && tool.layer !== layer) return false
      if (!q) return true
      return (
        tool.name.toLowerCase().includes(q) ||
        tool.id.toLowerCase().includes(q) ||
        tool.description.toLowerCase().includes(q) ||
        tool.group.includes(q) ||
        t(tool.description).toLowerCase().includes(q)
      )
    })
  }, [layer, query, t])

  const grouped = useMemo(() => {
    const order: LayerKey[] = []
    const map = new Map<LayerKey, typeof filtered>()
    for (const tool of filtered) {
      if (!map.has(tool.layer)) {
        map.set(tool.layer, [])
        order.push(tool.layer)
      }
      map.get(tool.layer)!.push(tool)
    }
    return order.map((key) => ({ meta: layerMeta(key), list: map.get(key)! }))
  }, [filtered])

  usePageHeadings(
    grouped.map(({ meta }) => ({ id: `layer-${meta.key}`, text: `${meta.plan} · ${t(meta.title)}` })),
    onHeadings,
  )

  return (
    <>
      <header className="page-head">
        <span className="eyebrow">{t('Reference')}</span>
        <h1 className="display">{t('Tool reference')}</h1>
        <p className="lede">
          {t(
            'Every public tool, with required arguments inline and the full parameter list on expand. Deep-link any tool with',
          )}{' '}
          <code className="inline">#tool_name</code>
          {t('.')}
        </p>
        <div className="layer-strip">
          <span className="pill">
            <b>{tools.length}</b>
            {t('tools')}
          </span>
          <span className="pill">
            <b>{LAYERS.length}</b>
            {t('Modules')}
          </span>
        </div>
      </header>

      <h2 id="filter" data-heading="2" className="visually-hidden">
        {t('Filter')}
      </h2>
      <div className="tools-toolbar">
        <div className="chips">
          <button className="chip" aria-pressed={layer === 'all'} onClick={() => setLayer('all')}>
            {t('All {n}', { n: tools.length })}
          </button>
          {LAYERS.map((l) => (
            <button key={l.key} className="chip" aria-pressed={layer === l.key} onClick={() => setLayer(l.key)}>
              {l.plan}
            </button>
          ))}
        </div>
        <input
          className="filter"
          placeholder={t('Filter by name, id or description…')}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label={t('Filter tools')}
          type="search"
        />
      </div>

      {grouped.length === 0 && <p className="faint">{t('No tool matches “{q}”.', { q: query })}</p>}

      {grouped.map(({ meta, list }) => (
        <section key={meta.key} data-hue={meta.hue} className="layer-block" aria-label={t(meta.title)}>
          <H2 id={`layer-${meta.key}`}>
            {meta.plan} · {t(meta.title)}
          </H2>
          {list.map((tool) => (
            <ToolRow key={tool.name} tool={tool} />
          ))}
        </section>
      ))}
    </>
  )
}
