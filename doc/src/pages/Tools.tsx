import { useMemo, useState } from 'react'
import { LAYERS, layerCounts, tools } from '../lib/catalog'
import { H2, ToolRow } from '../components/doc'
import { useI18n } from '../i18n'

/**
 * The whole catalogue in one place, grouped by layer. Every card is open: the
 * page is read by scanning, and a collapsed row hides the only thing it has.
 * Cards are narrow enough to sit two to a row, so a layer scans as a block
 * instead of a column of one-liners.
 */
export function ToolsPage() {
  const { t } = useI18n()
  const [query, setQuery] = useState('')
  const [layer, setLayer] = useState<string | null>(null)

  const visible = useMemo(
    () => {
      const q = query.trim().toLowerCase()
      return tools.filter((tool) => {
        if (layer && tool.layer !== layer) return false
        if (!q) return true
        // the name and id are what people remember; the description is what they
        // half-remember, in whichever language they are reading
        return (
          tool.name.toLowerCase().includes(q) ||
          tool.id.toLowerCase().includes(q) ||
          t(tool.description).toLowerCase().includes(q)
        )
      })
      // t changes with the language, which must re-filter the translated text
      // eslint-disable-next-line react-hooks/exhaustive-deps
    },
    [query, layer, t],
  )

  const grouped = useMemo(
    () =>
      LAYERS.map((meta) => ({ meta, list: visible.filter((tool) => tool.layer === meta.key) })).filter(
        (g) => g.list.length > 0,
      ),
    [visible],
  )

  return (
    <>
      {/* no page header: the bar names the page and the rail carries the counts,
          so a title block here would only push the first card down */}
      {/* two columns: the filter and the layer index stay put on the left while
          the cards scroll; the index is the page's own navigation, not a strip
          above it, so it does not compete with the content for width */}
      <div className="tools-layout">
        <aside className="tools-rail" aria-label={t('Tool reference')}>
          <div className="tools-filtercard">
            <input
              className="filter"
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={t('Filter {n} tools by name or description…', { n: tools.length })}
              aria-label={t('Filter tools')}
            />
          </div>
          <nav className="layer-index" aria-label={t('Modules')}>
            <button
              type="button"
              className="layer-index__item"
              aria-pressed={layer === null}
              onClick={() => setLayer(null)}
            >
              <span className="layer-index__plan" aria-hidden>∑</span>
              <span className="layer-index__label">{t('All tools')}</span>
              <span className="layer-index__count">{tools.length}</span>
            </button>
            {LAYERS.map((meta) => {
              const n = layerCounts[meta.key]
              return (
                <button
                  key={meta.key}
                  type="button"
                  className="layer-index__item"
                  data-hue={meta.hue}
                  aria-pressed={layer === meta.key}
                  onClick={() => setLayer(layer === meta.key ? null : meta.key)}
                >
                  <span className="layer-index__plan" aria-hidden>{meta.plan}</span>
                  <span className="layer-index__label">{t(meta.short)}</span>
                  <span className="layer-index__count">{n}</span>
                </button>
              )
            })}
          </nav>
        </aside>

        <div className="tools-body">
      {grouped.length === 0 ? (
        <p className="tool__desc">{t('Nothing matches “{q}”.', { q: query })}</p>
          ) : (
            grouped.map(({ meta, list }) => (
              <section key={meta.key} data-hue={meta.hue} className="layer-block" aria-label={t(meta.title)}>
                <H2 id={`layer-${meta.key}`}>
                  {meta.plan} · {t(meta.title)}
                </H2>
                <div className="tool-grid">
                  {list.map((tool) => (
                    <ToolRow key={tool.name} tool={tool} columns />
                  ))}
                </div>
              </section>
            ))
          )}
        </div>
      </div>
    </>
  )
}
