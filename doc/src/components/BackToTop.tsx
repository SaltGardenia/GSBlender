import { useEffect, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { FADE, SPRING_SNAPPY, useReducedMotionQuery } from '../lib/motion'
import { useI18n } from '../i18n'

/**
 * Back to the top, floating in the bottom-right corner of every page.
 *
 * It appears only once the reader has committed to the page (a full viewport of
 * scrolling), so it never covers content someone is still reading from the top.
 * The button shrinks away instead of lingering, and reduced motion cross-fades.
 */
export function BackToTop() {
  const { t } = useI18n()
  const reduced = useReducedMotionQuery()
  const [shown, setShown] = useState(false)

  useEffect(() => {
    const onScroll = () => setShown(window.scrollY > window.innerHeight * 0.8)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('resize', onScroll)
    return () => {
      window.removeEventListener('scroll', onScroll)
      window.removeEventListener('resize', onScroll)
    }
  }, [])

  const toTop = () => {
    window.scrollTo({ top: 0, behavior: reduced ? 'auto' : 'smooth' })
    // the real focus should follow the eye: send it to the article start
    document.getElementById('main-start')?.focus({ preventScroll: true })
  }

  return (
    <AnimatePresence>
      {shown && (
        <motion.button
          type="button"
          className="back-to-top"
          onClick={toTop}
          aria-label={t('Back to top')}
          title={t('Back to top')}
          initial={reduced ? { opacity: 0 } : { opacity: 0, y: 14, scale: 0.9 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={reduced ? { opacity: 0 } : { opacity: 0, y: 10, scale: 0.92 }}
          transition={reduced ? FADE : SPRING_SNAPPY}
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
            <path d="M12 19V5M5 12l7-7 7 7" />
          </svg>
        </motion.button>
      )}
    </AnimatePresence>
  )
}
