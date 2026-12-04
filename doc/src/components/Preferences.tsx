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
/**
 * One drawing, 24×24: a globe with the script in use sealed on its lower
 * corner — 文 for Chinese, a serif A for English. Globe and seal are in the
 * same box, so the seal can never drift out of the button.
 */
const LangGlyph = ({ lang }: { lang: 'en' | 'zh' }) => (
  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden>
    <g className="lang-btn__globe" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round">
      <circle cx="8.75" cy="8.75" r="7.25" />
      <path d="M1.5 8.75h14.5" />
      <path d="M8.75 1.5c2.1 2.1 2.1 12.4 0 14.5M8.75 1.5c-2.1 2.1-2.1 12.4 0 14.5" />
    </g>
    {/* the ring is the capsule's own colour: it lifts the seal off the lines */}
    <circle className="lang-btn__badge" cx="17.4" cy="17.4" r="6.3" />
    {lang === 'zh' ? (
      <g className="lang-btn__mark" strokeWidth="1.2" strokeLinecap="round">
        <path d="M17.4 13.9v1.3" />
        <path d="M14.4 15.4h6" />
        <path d="M18.9 16.6c-.4 1.8-1.7 3.2-3.3 3.9" />
        <path d="M15.9 16.6c.5 1.8 1.7 3.1 3.2 3.9" />
      </g>
    ) : (
      <g className="lang-btn__mark" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round">
        <path d="M14.8 20.3 17.4 14.1l2.6 6.2" />
        <path d="M15.8 18.3h3.2" />
      </g>
    )}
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
  placement = 'down',
}: {
  label: string
  trigger: React.ReactNode
  options: Option[]
  onChoose: (id: string) => void
  /** 'up' opens above the trigger: the rail's footer sits at the window edge */
  placement?: 'down' | 'up'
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
            data-placement={placement}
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
export function ThemeToggle({ placement }: { placement?: 'down' | 'up' }) {
  const { choice, setChoice } = useTheme()
  const { t } = useI18n()
  return (
    <Menu
      placement={placement}
      label={t('Appearance')}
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
 * English / 中文 as one press: the seal names the script in use, and the
 * button swaps to the other one. No menu, no word in the bar.
 */
export function LangToggle() {
  const { lang, setLang, t } = useI18n()
  const next = lang === 'zh' ? 'en' : 'zh'
  const label = t('Switch to {language}', { language: next === 'zh' ? '中文' : 'English' })
  return (
    <button
      type="button"
      className="icon-btn lang-btn"
      aria-label={label}
      title={label}
      onClick={() => setLang(next)}
    >
      <LangGlyph lang={lang} />
    </button>
  )
}
