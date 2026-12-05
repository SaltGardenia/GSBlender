import { useEffect, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { layerMeta } from '../lib/catalog'
import type { LayerMeta } from '../types'
import { to } from '../lib/router'
import { FADE, SPRING, useReducedMotionQuery } from '../lib/motion'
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
 * Floating capsule bar: brand, nav capsule, search and prefs.
 *
 * The brand sits in a column exactly as wide as the rail, so its text starts on
 * the same vertical line as the rail's rows and the bar never has to be shifted
 * to line up.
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
  /** opens the rail as a sheet; only rendered on narrow screens */
  onMenu: () => void
}) {
  const { t, lang } = useI18n()
  const reduced = useReducedMotionQuery()
  const [scrolled, setScrolled] = useState(false)
  const [mod, setMod] = useState('⌘')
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
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  // one sliding indicator instead of a background per button. The labels change
  // width with the language and with font loading, so the capsule and its items
  // are observed rather than any list of causes.
  useEffect(() => {
    const nav = navRef.current
    if (!nav) return
    const measure = () => {
      const active = nav.querySelector<HTMLElement>('[aria-current="page"]')
      const x = active?.offsetLeft ?? 0
      const w = active?.offsetWidth ?? 0
      setBox((prev) =>
        active ? (prev && prev.x === x && prev.w === w ? prev : { x, w }) : null,
      )
    }
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(nav)
    nav.querySelectorAll('.navcaps__item').forEach((item) => ro.observe(item))
    window.addEventListener('resize', measure)
    document.fonts?.ready.then(measure).catch(() => {})
    return () => {
      ro.disconnect()
      window.removeEventListener('resize', measure)
    }
  }, [path, lang])

  const here = NAV.find((n) => n.path === path)
  const crumb = layer ? t(layerMeta(layer.key).short) : t(pageTitle)

  return (
    <header className="dockbar" data-scrolled={scrolled}>
      {/* below 900px the rail is a sheet, so this is the only way to it */}
      <button className="icon-btn menu-btn" onClick={onMenu} aria-label={t('Open navigation')}>
        <svg width="17" height="17" viewBox="0 0 16 16" aria-hidden>
          <path d="M2.5 4.5h11M2.5 8h11M2.5 11.5h11" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
        </svg>
      </button>
      {/* the brand is the bar's own left cell, padded to the rail's text line */}
      <a className="dockbar__brand" {...to('/')}>
        <span className="brand__mark" aria-hidden />
        <span>GSBlender</span>
      </a>

      <nav
        className="navcaps"
        aria-label={t('Documentation')}
        ref={navRef}
      >
        {box && (
          <motion.span
            aria-hidden
            className="navcaps__pill"
            initial={false}
            animate={{ x: box.x, width: box.w }}
            transition={reduced ? FADE : SPRING}
          />
        )}
        {NAV.map((n) => {
          const current = n.path === path
          return (
            <a
              key={n.path}
              className="navcaps__item"
              {...to(n.path)}
              aria-current={current ? 'page' : undefined}
            >
              {t(n.label)}
            </a>
          )
        })}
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
        <div className="caps">
          <ThemeToggle />
        </div>
        <div className="caps">
          <LangToggle />
        </div>
      </div>

      <span className="visually-hidden">{t('You are here: {page}', { page: crumb + (here ? ` · ${t(here.label)}` : '') })}</span>
    </header>
  )
}
