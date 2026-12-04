import { useEffect, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { layerMeta } from '../lib/catalog'
import type { LayerMeta } from '../types'
import { navigate } from '../lib/router'
import { SPRING } from '../lib/motion'
import { useI18n } from '../i18n'
import { ThemeToggle, LangToggle } from './Preferences'

/** The nav capsule: five entries over twelve pages, not a flat list of all. */
const NAV: { path: string; label: string }[] = [
  { path: '/', label: 'Overview' },
  { path: '/quickstart', label: 'Quick start' },
  { path: '/architecture', label: 'Architecture' },
  { path: '/phase-2', label: 'Reasoning' },
  { path: '/tools', label: 'All tools' },
]


/**
 * Floating capsule bar. The search is a collapsed pill that expands in place:
 * the one control on the page that should not always take space.
 */
export function TopBar({
  path,
  layer,
  pageTitle,
  onSearch,
  onMenu,
}: {
  path: string
  layer?: LayerMeta
  pageTitle: string
  onSearch: () => void
  onMenu: () => void
}) {
  const { t } = useI18n()
  const [scrolled, setScrolled] = useState(false)
  const [mod, setMod] = useState('⌘')
  const [narrow, setNarrow] = useState(false)
  const navRef = useRef<HTMLElement>(null)
  const [box, setBox] = useState<{ x: number; w: number } | null>(null)

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    const platform =
      (navigator as Navigator & { userAgentData?: { platform?: string } }).userAgentData?.platform ??
      navigator.platform
    if (/win/i.test(platform)) setMod('Ctrl')
    const mq = window.matchMedia('(max-width: 1080px)')
    const onMq = () => setNarrow(mq.matches)
    onMq()
    mq.addEventListener('change', onMq)
    return () => {
      window.removeEventListener('scroll', onScroll)
      mq.removeEventListener('change', onMq)
    }
  }, [])

  // one sliding indicator instead of a background per button
  useEffect(() => {
    const measure = () => {
      const nav = navRef.current
      // the capsule can outgrow a narrow window: let its items share what is left
      // items are shrinkable, so scrollWidth lies: a tight capsule is one whose
      // own width is the room left between the two outer clusters
      const bar = nav?.parentElement
      const start = bar?.querySelector<HTMLElement>('.dockbar__start')
      const end = bar?.querySelector<HTMLElement>('.dockbar__end')
      if (nav && bar && start && end && getComputedStyle(bar).display === 'grid') {
        const room = bar.clientWidth - 32 - 24 - start.offsetWidth - end.offsetWidth
        nav.dataset.tight = String(nav.getBoundingClientRect().width >= room - 1)
      } else if (nav) {
        nav.dataset.tight = 'false'
      }
      const active = nav?.querySelector<HTMLElement>('[aria-current="page"]')
      setBox(active ? { x: active.offsetLeft, w: active.offsetWidth } : null)
    }
    measure()
    window.addEventListener('resize', measure)
    document.fonts?.ready.then(measure).catch(() => {})
    return () => window.removeEventListener('resize', measure)
  }, [path, narrow])

  const here = NAV.find((n) => n.path === path)
  const crumb = layer ? t(layerMeta(layer.key).short) : t(pageTitle)

  const links = (
    <>
      {box && (
        <motion.span
          aria-hidden
          className="navcaps__pill"
          initial={false}
          animate={{ x: box.x, width: box.w }}
          transition={SPRING}
          layout
        />
      )}
      {NAV.map((n) => {
        // a module page sits under the capsule entry that leads to its chapter
        const current =
          n.path === path ||
          (n.path === '/' && path === '/') ||
          (n.path === '/tools' && path.startsWith('/tools')) ||
          (n.path === '/phase-2' && path === '/phase-2')
        return (
          <a
            key={n.path}
            className="navcaps__item"
            href={n.path}
            data-short={t(n.label)}
            aria-current={current ? 'page' : undefined}
            onClick={(e) => {
              if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return
              e.preventDefault()
              navigate(n.path)
            }}
          >
            {t(n.label)}
          </a>
        )
      })}
    </>
  )

  return (
    <header className="dockbar" data-scrolled={scrolled}>
      {/* equal outer columns keep the capsule on the page's centre line */}
      <div className="dockbar__start">
        <button
          className="icon-btn dockbar__menu"
          aria-label={t('Toggle navigation')}
          aria-expanded={undefined}
          onClick={onMenu}
        >
          <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden>
            <path d="M2.5 5h13M2.5 9h13M2.5 13h13" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          </svg>
        </button>
        <a
          className="dockbar__brand"
          href="/"
          onClick={(e) => {
            if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return
            e.preventDefault()
            navigate('/')
          }}
        >
          <span className="brand__mark" aria-hidden />
          <span>GSBlender</span>
        </a>
      </div>

      <nav className="navcaps" aria-label={t('Documentation')} ref={navRef}>
        {links}
      </nav>

      <div className="dockbar__end">
        <button className="search-pill" onClick={onSearch} aria-label={t('Search ({mod} K)', { mod })}>
          <svg width="15" height="15" viewBox="0 0 16 16" aria-hidden>
            <circle cx="7" cy="7" r="4.4" fill="none" stroke="currentColor" strokeWidth="1.6" />
            <path d="m10.3 10.3 3.4 3.4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          </svg>
          <span className="label">{t('Search')}</span>
          <span className="kbd">
            <kbd>{mod}</kbd>
            <kbd>K</kbd>
          </span>
        </button>
        {/* one capsule per control: each is its own little piece of material */}
        <div className="caps">
          <ThemeToggle />
        </div>
        {!narrow && (
          <div className="caps">
            <LangToggle />
          </div>
        )}
      </div>

      <span className="visually-hidden">{t('You are here: {page}', { page: crumb + (here ? ` · ${t(here.label)}` : '') })}</span>
    </header>
  )
}
