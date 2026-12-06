import { useMemo, useState } from 'react'
import { LAYERS, tools } from '../lib/catalog'
import { H2, ToolRow } from '../components/doc'
import { useI18n } from '../i18n'

/**
 * The whole catalogue in one place, grouped by layer. 278 rows cannot all show
 * their signature at once, so rows fold to a single line: the filter and the
 * module chips get someone to the tool, and the row opens on demand.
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
      <header className="page-head">
        <span className="eyebrow">{t('Reference')}</span>
        <h1 className="display">{t('Tool reference')}</h1>
        <p className="lede">
          {t(
            'Every public tool with its description, signature and full parameter list. Deep-link any tool with',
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

      <div className="tools-toolbar">
        <input
          className="filter"
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={t('Filter {n} tools by name or description…', { n: tools.length })}
          aria-label={t('Filter tools')}
        />
        <div className="chips">
          <button className="chip" aria-pressed={layer === null} onClick={() => setLayer(null)}>
            {t('All tools')}
          </button>
          {LAYERS.map((meta) => (
            <button
              key={meta.key}
              className="chip"
              aria-pressed={layer === meta.key}
              onClick={() => setLayer(layer === meta.key ? null : meta.key)}
            >
              {t(meta.short)}
            </button>
          ))}
        </div>
      </div>

      {grouped.length === 0 ? (
        <p className="tool__desc">{t('Nothing matches “{q}”.', { q: query })}</p>
      ) : (
        grouped.map(({ meta, list }) => (
          <section key={meta.key} data-hue={meta.hue} className="layer-block" aria-label={t(meta.title)}>
            <H2 id={`layer-${meta.key}`}>
              {meta.plan} · {t(meta.title)}
            </H2>
            {list.map((tool) => (
              <ToolRow key={tool.name} tool={tool} />
            ))}
          </section>
        ))
      )}
    </>
  )
}
