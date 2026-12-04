import { useEffect, useId, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { FADE, SPRING_SOFT, useReducedMotionQuery } from '../lib/motion'
import { useI18n } from '../i18n'
import { useTheme, type ThemeChoice } from '../theme'

/* --------------------------------------------------------------- glyphs -- */

const Sun = () => (
  <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" aria-hidden>
    <circle cx="12" cy="12" r="4" />
    <path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.2 5.2l1.4 1.4M17.4 17.4l1.4 1.4M5.2 18.8l1.4-1.4M17.4 6.6l1.4-1.4" />
  </svg>
)
const Moon = () => (
  <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" aria-hidden>
    <path d="M20 13.4A8.2 8.2 0 0 1 10.6 4a8.3 8.3 0 1 0 9.4 9.4Z" />
  </svg>
)
const Auto = () => (
  <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden>
    <circle cx="12" cy="12" r="8.5" />
    <path d="M12 3.5a8.5 8.5 0 0 1 0 17Z" fill="currentColor" stroke="none" opacity="0.35" />
  </svg>
)
const GrGlobe = () => (
  <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" className="lang-btn__globe">
    <circle cx="12" cy="12" r="9" />
    <path d="M3 12h18" />
    <path d="M12 3c2.6 2.6 2.6 15.4 0 18M12 3c-2.6 2.6-2.6 15.4 0 18" />
  </svg>
)

/**
 * The script in use, drawn rather than typed: 文 reduced to four strokes for
 * Chinese, a serif A for English. Each fills its own box so the two badges
 * read at the same size.
 */
const Glyph = ({ lang }: { lang: 'en' | 'zh' }) =>
  lang === 'zh' ? (
    <svg width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" className="lang-btn__script">
      <path d="M1 4.6h8.2M5.2 1.2v3.4" />
      <path d="M9.4 1.6V5c0 3.7-3.4 6.4-8.2 7" />
      <path d="M4.4 7.2c1 2.2 2.9 3.9 5.2 4.8" />
    </svg>
  ) : (
    <svg width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" className="lang-btn__script">
      <path d="M1.2 12.6 6.2 1.4h.8l5 11.2" />
      <path d="M3.2 8.6h7.6" />
    </svg>
  )

/* ---------------------------------------------------------------- menu -- */

interface Option {
  id: string
  label: string
  icon?: React.ReactNode
  current: boolean
}

/**
 * Popover list under its trigger. Closed by Escape, by pressing outside, or by
 * choosing — closing and applying happen in the same click.
 */
function Menu({
  label,
  trigger,
  options,
  onChoose,
}: {
  label: string
  trigger: React.ReactNode
  options: Option[]
  onChoose: (id: string) => void
}) {
  const reduced = useReducedMotionQuery()
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  const menuId = useId()

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    const onDown = (e: PointerEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false)
    }
    window.addEventListener('keydown', onKey)
    window.addEventListener('pointerdown', onDown)
    return () => {
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('pointerdown', onDown)
    }
  }, [open])

  return (
    <div className="menu" ref={ref}>
      <button
        type="button"
        className="icon-btn menu__trigger"
        aria-label={label}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={menuId}
        onClick={() => setOpen((v) => !v)}
      >
        {trigger}
      </button>
      <AnimatePresence>
        {open && (
          <motion.ul
            id={menuId}
            className="menu__panel"
            role="menu"
            aria-label={label}
            initial={reduced ? { opacity: 0 } : { opacity: 0, scale: 0.96, y: -4 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={reduced ? { opacity: 0 } : { opacity: 0, scale: 0.98, y: -2 }}
            transition={reduced ? FADE : SPRING_SOFT}
          >
            {options.map((o) => (
              <li key={o.id} role="none">
                <button
                  type="button"
                  role="menuitemradio"
                  aria-checked={o.current}
                  className="menu__item"
                  onClick={() => {
                    onChoose(o.id)
                    setOpen(false)
                  }}
                >
                  <span className="menu__check" aria-hidden>
                    {o.current ? '✓' : ''}
                  </span>
                  {o.icon && <span className="menu__icon">{o.icon}</span>}
                  <span className="menu__label">{o.label}</span>
                </button>
              </li>
            ))}
          </motion.ul>
        )}
      </AnimatePresence>
    </div>
  )
}

/* --------------------------------------------------------------- toggles -- */

/** Light / dark / follow the system; the trigger shows the active mode. */
export function ThemeToggle() {
  const { choice, setChoice } = useTheme()
  const { t } = useI18n()
  return (
    <Menu
      label={t('Theme')}
      trigger={choice === 'system' ? <Auto /> : choice === 'light' ? <Sun /> : <Moon />}
      options={[
        { id: 'system', label: t('Match system'), icon: <Auto />, current: choice === 'system' },
        { id: 'light', label: t('Light'), icon: <Sun />, current: choice === 'light' },
        { id: 'dark', label: t('Dark'), icon: <Moon />, current: choice === 'dark' },
      ]}
      onChoose={(id) => setChoice(id as ThemeChoice)}
    />
  )
}

/**
 * English / 中文 as one press: the glyph is a globe with a stroke per language,
 * and the button swaps to the other one. No menu, no word in the bar.
 */
export function LangToggle() {
  const { lang, setLang, t } = useI18n()
  const next = lang === 'zh' ? 'en' : 'zh'
  return (
    <button
      type="button"
      className="icon-btn lang-btn"
      aria-label={t('Switch to {language}', { language: next === 'zh' ? '中文' : 'English' })}
      title={t('Switch to {language}', { language: next === 'zh' ? '中文' : 'English' })}
      onClick={() => setLang(next)}
    >
      <span className="lang-btn__glyph" data-lang={lang} aria-hidden>
        <GrGlobe />
        <Glyph lang={lang} />
      </span>
    </button>
  )
}
