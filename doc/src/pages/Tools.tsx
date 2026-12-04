import { useMemo } from 'react'
import { LAYERS, tools } from '../lib/catalog'
import { usePageHeadings } from '../lib/headings'
import type { PageProps } from '../lib/headings'
import { H2, ToolRow } from '../components/doc'
import { useI18n } from '../i18n'

/**
 * The whole catalogue in one place, grouped by layer. Every card shows its
 * description, signature and parameters; the top-bar search finds a tool.
 */
export function ToolsPage({ onHeadings }: PageProps) {
  const { t } = useI18n()

  const grouped = useMemo(
    () => LAYERS.map((meta) => ({ meta, list: tools.filter((tool) => tool.layer === meta.key) })),
    [],
  )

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
