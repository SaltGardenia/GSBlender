import { useEffect, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { layerMeta } from '../lib/catalog'
import type { LayerMeta } from '../types'
import { navigate } from '../lib/router'
import { SPRING } from '../lib/motion'
import { useI18n } from '../i18n'

/** The nav capsule: five entries over twelve pages, not a flat list of all. */
const NAV: { path: string; label: string }[] = [
  { path: '/', label: 'Overview' },
  { path: '/quickstart', label: 'Quick start' },
  { path: '/architecture', label: 'Architecture' },
  { path: '/phase-2', label: 'Reasoning' },
  { path: '/tools', label: 'All tools' },
]

/**
 * The top bar is one floating capsule, centred on the page: the rail on the left
 * holds every page and the search, so the bar carries only the cross-section
 * links and nothing competes with the capsule's left edge.
 */
export function TopBar({ path, layer, pageTitle }: { path: string; layer?: LayerMeta; pageTitle: string }) {
  const { t, lang } = useI18n()
  const [scrolled, setScrolled] = useState(false)
  const navRef = useRef<HTMLElement>(null)
  const [box, setBox] = useState<{ x: number; w: number } | null>(null)

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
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
      <nav className="navcaps" aria-label={t('Documentation')} ref={navRef}>
        {box && (
          <motion.span
            aria-hidden
            className="navcaps__pill"
            initial={false}
            animate={{ x: box.x, width: box.w }}
            transition={SPRING}
          />
        )}
        {NAV.map((n) => {
          const current = n.path === path
          return (
            <a
              key={n.path}
              className="navcaps__item"
              href={n.path}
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
      </nav>

      <span className="visually-hidden">{t('You are here: {page}', { page: crumb + (here ? ` · ${t(here.label)}` : '') })}</span>
    </header>
  )
}
