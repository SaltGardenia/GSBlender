import { useCallback, useEffect, useState } from 'react'
import { search, totalTools, type SearchHit } from '../lib/catalog'
import { FADE, SPRING_SOFT, useReducedMotionQuery } from '../lib/motion'
import { navigate } from '../lib/router'
import { AnimatePresence, motion } from 'motion/react'
import { useI18n } from '../i18n'

/* ------------------------------------------------------------------ hooks -- */

export function useMedia(query: string) {
  const [matches, setMatches] = useState(() =>
    typeof window !== 'undefined' ? window.matchMedia(query).matches : false,
  )
  useEffect(() => {
    const mql = window.matchMedia(query)
    const on = () => setMatches(mql.matches)
    on()
    mql.addEventListener('change', on)
    return () => mql.removeEventListener('change', on)
  }, [query])
  return matches
}

/* --------------------------------------------------------------- tool count -- */

export const toolTotal = totalTools

/* ------------------------------------------------------------------ search -- */

/** Modal search. The highlight moves instantly on ↑↓ — never animated. */
export function SearchPalette({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t } = useI18n()
  const reduced = useReducedMotionQuery()
  const [query, setQuery] = useState('')
  const [active, setActive] = useState(0)
  const [hits, setHits] = useState<SearchHit[]>([])

  useEffect(() => setActive(0), [query])
  // re-run the search when the language flips, so Chinese queries keep matching
  useEffect(() => {
    setHits(search(query, 10, t))
  }, [query, t])

  const go = useCallback(
    (hit: SearchHit | undefined) => {
      if (!hit) return
      const [path, hash] = hit.href.split('#')
      onClose()
      // keep the hash: it is what swaps the page for the deep-linked one
      navigate(hash ? `${path}#${hash}` : path)
      if (hash) {
        // the section may live in a freshly mounted page, so wait a few frames
        let tries = 0
        const reveal = () => {
          const el = document.getElementById(hash)
          if (!el) {
            if (tries++ < 24) requestAnimationFrame(reveal)
            return
          }
          el.scrollIntoView({ block: 'center', behavior: reduced ? 'auto' : 'smooth' })
          el.classList.add('flash')
          window.setTimeout(() => el.classList.remove('flash'), 1500)
        }
        requestAnimationFrame(reveal)
      }
    },
    [onClose, reduced],
  )

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="overlay"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={FADE}
          onPointerDown={(e) => e.target === e.currentTarget && onClose()}
          onKeyDown={(e) => {
            if (e.key === 'ArrowDown') {
              e.preventDefault()
              setActive((i) => Math.min(i + 1, hits.length - 1))
            } else if (e.key === 'ArrowUp') {
              e.preventDefault()
              setActive((i) => Math.max(i - 1, 0))
            } else if (e.key === 'Enter') {
              e.preventDefault()
              go(hits[active])
            } else if (e.key === 'Escape') {
              onClose()
            }
          }}
          role="dialog"
          aria-modal="true"
          aria-label={t('Search documentation')}
        >
          <motion.div
            className="palette"
            initial={reduced ? { opacity: 0 } : { opacity: 0, y: -10, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={reduced ? { opacity: 0 } : { opacity: 0, y: -6, scale: 0.98 }}
            transition={reduced ? FADE : SPRING_SOFT}
          >
            <input
              autoFocus
              className="palette__input"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={t('Search tools, modules and concepts…')}
              spellCheck={false}
              autoComplete="off"
            />
            <div className="palette__list" role="listbox">
              {hits.length === 0 ? (
                <div className="palette__empty">
                  {query ? t('Nothing matches “{q}”.', { q: query }) : t('Type to search.')}
                </div>
              ) : (
                hits.map((h, k) => (
                  <button
                    key={`${h.kind}:${h.href}`}
                    className="palette__row"
                    role="option"
                    aria-selected={k === active}
                    data-active={k === active}
                    onPointerMove={() => setActive(k)}
                    onClick={() => go(h)}
                  >
                    <span className={`palette__kind palette__kind--${h.kind}`}>
                      {h.kind === 'tool' ? t('API') : t('PAGE')}
                    </span>
                    <span>
                      <strong>{t(h.title)}</strong>
                      <span>{t(h.meta)}</span>
                    </span>
                  </button>
                ))
              )}
            </div>
            <div className="palette__foot">
              <span>{t('↑↓ move')}</span>
              <span>{t('↵ open')}</span>
              <span>{t('esc close')}</span>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
