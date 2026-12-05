import { useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { FADE, SPRING_MOMENTUM, project, useReducedMotionQuery } from '../lib/motion'
import { PAGES, type SitePage } from '../lib/site'
import { to } from '../lib/router'
import { useI18n } from '../i18n'

const NARROW = '(max-width: 900px)'
const PANEL_W = 272

/** True below the width where the rail would squeeze the article to unreadable. */
export function useNarrow() {
  const [narrow, setNarrow] = useState(() =>
    typeof window === 'undefined' ? false : window.matchMedia(NARROW).matches,
  )
  useEffect(() => {
    const mql = window.matchMedia(NARROW)
    const on = () => setNarrow(mql.matches)
    on()
    mql.addEventListener('change', on)
    return () => mql.removeEventListener('change', on)
  }, [])
  return narrow
}

/**
 * The rail becomes a sheet on narrow screens: beside the content it would leave
 * the article ~90px wide.
 *
 * The sheet is grabbable at any moment. Dismissal follows the finger 1:1 and,
 * on release, either returns or leaves based on where the throw was heading
 * (projection) — then the spring carries it home from where the finger let go.
 */
export function MobileNav({ path, open, onClose }: { path: string; open: boolean; onClose: () => void }) {
  // the toggle lives in the top bar; this is only the overlay itself
  const narrow = useNarrow()
  if (!narrow) return null
  return <AnimatePresence>{open && <Sheet path={path} onClose={onClose} />}</AnimatePresence>
}

/** Mounted only while open, so drag state never leaks between openings. */
function Sheet({ path, onClose }: { path: string; onClose: () => void }) {
  const { t } = useI18n()
  const reduced = useReducedMotionQuery()
  const panel = useRef<HTMLElement>(null)

  // Escape closes it, like any other modal surface.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="sheet" role="dialog" aria-modal="true" aria-label={t('Documentation')}>
      <motion.div
        className="sheet__scrim"
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        exit={{ opacity: 0 }}
        transition={FADE}
        onPointerDown={onClose}
      />
      <motion.aside
        ref={panel}
        id="gsb-mobile-nav"
        className="sheet__panel"
        initial={reduced ? { opacity: 0 } : { x: '-100%' }}
        animate={reduced ? { opacity: 1 } : { x: 0 }}
        exit={reduced ? { opacity: 0 } : { x: '-100%' }}
        transition={reduced ? FADE : SPRING_MOMENTUM}
        // a release the projection says is leaving closes; anything else snaps
        // back along the same spring, from the live (presentation) x
        drag={reduced ? false : 'x'}
        dragElastic={0}
        dragConstraints={{ left: -PANEL_W, right: 0 }}
        dragSnapToOrigin
        dragMomentum={false}
        onDragEnd={(_, info) => {
          const projected = info.offset.x + project(info.velocity.x)
          if (projected < -PANEL_W / 2) onClose()
        }}
      >
        <nav className="sidebar__scroll" aria-label={t('Documentation')}>
          {(['start', 'module', 'reference'] as const).map((group) => (
            <div key={group}>
              <div className="nav-section">
                {t(group === 'start' ? 'Start' : group === 'module' ? 'Modules' : 'Reference')}
              </div>
              {PAGES.filter((p) => p.group === group).map((p) => (
                <MobileRow key={p.path} page={p} active={p.path === path} onNavigate={onClose} />
              ))}
            </div>
          ))}
        </nav>
      </motion.aside>
    </div>
  )
}

function MobileRow({ page, active, onNavigate }: { page: SitePage; active: boolean; onNavigate: () => void }) {
  const { t } = useI18n()
  const link = to(page.path)
  return (
    <a
      className="nav-item"
      href={link.href}
      data-nav-key={page.path}
      aria-current={active ? 'page' : undefined}
      onClick={(e) => {
        link.onClick(e)
        onNavigate()
      }}
    >
      <span className="nav-item__id">{page.plan}</span>
      <span>{t(page.short)}</span>
    </a>
  )
}
