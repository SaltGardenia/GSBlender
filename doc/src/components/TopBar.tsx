import { useEffect, useState } from 'react'
import { layerMeta } from '../lib/catalog'
import type { LayerMeta } from '../types'
import { to } from '../lib/router'
import { useI18n } from '../i18n'
import { ThemeToggle, LangToggle } from './Preferences'

/**
 * Translucent top bar: content scrolls underneath, and a shadow appears only
 * once something is actually behind it (a scroll edge, not a divider).
 */
export function TopBar({
  layer,
  pageTitle,
  onSearch,
  onMenu,
}: {
  layer?: LayerMeta
  pageTitle: string
  onSearch: () => void
  onMenu: () => void
}) {
  const { t } = useI18n()
  const [scrolled, setScrolled] = useState(false)
  const [mod, setMod] = useState('⌘')

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    const platform =
      (navigator as Navigator & { userAgentData?: { platform?: string } }).userAgentData?.platform ??
      navigator.platform
    if (/win/i.test(platform)) setMod('Ctrl')
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  return (
    <header className="topbar" data-scrolled={scrolled}>
      <button className="icon-btn topbar__menu" aria-label={t('Open navigation')} onClick={onMenu}>
        <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden>
          <path d="M2.5 5h13M2.5 9h13M2.5 13h13" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
        </svg>
      </button>

      <nav className="crumbs" aria-label="You are here">
        <a {...to('/')}>GSBlender</a>
        <span aria-hidden>›</span>
        {layer ? (
          <span style={{ color: `hsl(${layer.hue} 62% 42%)` }}>{t(layerMeta(layer.key).short)}</span>
        ) : (
          <span>{t(pageTitle)}</span>
        )}
      </nav>

      <button className="search-trigger" onClick={onSearch} aria-label={t('Search ({mod} K)', { mod })}>
        <svg width="15" height="15" viewBox="0 0 16 16" aria-hidden>
          <circle cx="7" cy="7" r="4.4" fill="none" stroke="currentColor" strokeWidth="1.6" />
          <path d="m10.3 10.3 3.4 3.4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
        </svg>
        <span className="label">{t('Search tools and pages')}</span>
        <span className="kbd">
          <kbd>{mod}</kbd>
          <kbd>K</kbd>
        </span>
      </button>

      <div className="prefs">
        <ThemeToggle />
        <LangToggle />
      </div>

      <a
        className="icon-btn"
        href="https://github.com/SaltGardenia/GSBlender"
        target="_blank"
        rel="noreferrer"
        aria-label={t('Repository on GitHub')}
      >
        <svg width="17" height="17" viewBox="0 0 16 16" aria-hidden>
          <path
            fill="currentColor"
            d="M8 .8a7.2 7.2 0 0 0-2.28 14.03c.36.07.49-.15.49-.34v-1.2c-2-.43-2.42-.96-2.42-.96-.33-.84-.8-1.06-.8-1.06-.65-.45.05-.44.05-.44.72.05 1.1.74 1.1.74.65 1.1 1.7.78 2.11.6.07-.47.25-.79.46-.97-1.6-.18-3.28-.8-3.28-3.55 0-.78.28-1.43.74-1.93-.08-.18-.32-.91.07-1.9 0 0 .6-.19 1.97.73a6.8 6.8 0 0 1 3.58 0c1.36-.92 1.96-.73 1.96-.73.39.99.15 1.72.07 1.9.46.5.73 1.15.73 1.93 0 2.76-1.68 3.37-3.29 3.55.26.22.49.66.49 1.33v1.98c0 .19.13.41.5.34A7.2 7.2 0 0 0 8 .8Z"
          />
        </svg>
      </a>
    </header>
  )
}
