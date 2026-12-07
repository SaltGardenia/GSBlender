import { useEffect, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { layerMeta } from '../lib/catalog'
import type { LayerMeta } from '../types'
import { to, withBase } from '../lib/router'
import { FADE, SPRING_SNAPPY, useReducedMotionQuery } from '../lib/motion'
import { useI18n } from '../i18n'
import { NavActions } from './Preferences'

/** The nav capsule: three entries over the page's major sections, not a flat list of all. */
const NAV: { path: string; label: string }[] = [
  { path: '/', label: 'Overview' },
  { path: '/quickstart', label: 'Quick start' },
  { path: '/tools', label: 'All tools' },
]

/**
 * Floating capsule bar: brand, nav capsule, the GitHub link and prefs.
 *
 * The brand and the chrome are the two ends of one row; on narrow screens the
 * nav capsule steps aside and the brand and chrome share what is left.
 */
export function TopBar({
  path,
  layer,
  pageTitle,
  scrolled,
}: {
  path: string
  layer?: LayerMeta
  pageTitle: string
  /** owned by the shell: the page edge fades on the same signal */
  scrolled: boolean
}) {
  const { t, lang } = useI18n()
  const reduced = useReducedMotionQuery()
  const navRef = useRef<HTMLElement>(null)
  // which tab the indicator sits under: the hovered one while the pointer is
  // in the capsule, the current page otherwise and after the pointer leaves
  const [preview, setPreview] = useState<string | null>(null)
  const [box, setBox] = useState<{ x: number; w: number } | null>(null)

  const resting = NAV.find((n) => n.path === path)?.path ?? null

  // one sliding indicator instead of a background per button. The labels change
  // width with the language and with font loading, so the capsule and its items
  // are observed rather than any list of causes. The target is measured on every
  // change of the hovered tab, so a preview travels from wherever it is.
  useEffect(() => {
    const nav = navRef.current
    if (!nav) return
    const measure = () => {
      const targetPath = preview ?? resting
      // the items' hrefs carry the site base (`/GSBlender/quickstart` on Pages),
      // the route here does not: compare in the served form, or nothing matches
      const targetHref = targetPath ? withBase(targetPath) : null
      let hit: HTMLElement | null = null
      if (targetHref) {
        for (const el of nav.querySelectorAll<HTMLElement>('.navcaps__item')) {
          if (el.getAttribute('href') === targetHref) {
            hit = el
            break
          }
        }
      }
      const x = hit?.offsetLeft ?? 0
      const w = hit?.offsetWidth ?? 0
      setBox((prev) => (hit ? (prev && prev.x === x && prev.w === w ? prev : { x, w }) : null))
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
  }, [path, lang, preview, resting])

  const here = NAV.find((n) => n.path === path)
  const crumb = layer ? t(layerMeta(layer.key).short) : t(pageTitle)
  // the brand is a "back to the top" control as much as a link home: on the
  // home page the router has nothing to navigate to (same URL returns early),
  // so a press there has to scroll instead of doing nothing
  const brandLink = to('/')
  const brand = {
    ...brandLink,
    onClick: (e: React.MouseEvent<HTMLAnchorElement>) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return
      if (path === '/') {
        e.preventDefault()
        // the hash is part of the route; drop it so a reload starts at the top too
        if (window.location.hash) history.replaceState(null, '', withBase('/'))
        window.scrollTo({ top: 0, behavior: reduced ? 'auto' : 'smooth' })
        return
      }
      brandLink.onClick(e)
    },
  }

  return (
    <header className="dockbar" data-scrolled={scrolled}>
      {/* the brand is also the page's first "to the top" control */}
      <a className="dockbar__brand" {...brand}>
        <span className="brand__mark" aria-hidden />
        <span>GSBlender</span>
      </a>

      <nav
        className="navcaps"
        aria-label={t('Documentation')}
        ref={navRef}
        // leaving the capsule snaps the indicator back to the page's own tab;
        // per-item enter sets the preview to that item
        onMouseLeave={() => setPreview(null)}
      >
        {box && (
          <motion.span
            aria-hidden
            className="navcaps__pill"
            initial={false}
            animate={{ x: box.x, width: box.w }}
            transition={reduced ? FADE : SPRING_SNAPPY}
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
              onMouseEnter={() => setPreview(n.path)}
            >
              {t(n.label)}
            </a>
          )
        })}
      </nav>

      <div className="dockbar__end">
        {/* its own capsule rather than a cell of the prefs pill: those two are
            states of the docs, this one leaves the site */}
        <a
          className="repo-pill"
          href="https://github.com/SaltGardenia/GSBlender"
          target="_blank"
          rel="noreferrer"
          aria-label={t('Repository on GitHub')}
          title={t('Repository on GitHub')}
        >
          <svg width="17" height="17" viewBox="0 0 16 16" fill="currentColor" aria-hidden>
            <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.4 7.4 0 0 1 2-.27c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z" />
          </svg>
        </a>
        <NavActions />
      </div>

      <span className="visually-hidden">{t('You are here: {page}', { page: crumb + (here ? ` · ${t(here.label)}` : '') })}</span>
    </header>
  )
}
