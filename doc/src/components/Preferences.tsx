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
const Globe = () => (
  <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden>
    <circle cx="12" cy="12" r="8.5" />
    <path d="M3.5 12h17M12 3.5c2.4 2.4 2.4 14.6 0 17M12 3.5c-2.4 2.4-2.4 14.6 0 17" />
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
 * English / 中文. The trigger names the language in use ("EN" / "中") so the
 * button reflects the current state, matching the appearance trigger.
 */
export function LangToggle() {
  const { lang, setLang, t } = useI18n()
  return (
    <Menu
      label={t('Language')}
      trigger={
        <span className="menu__lang">
          <Globe />
          <b lang={lang === 'zh' ? 'zh-CN' : 'en'}>{lang === 'zh' ? '中' : 'EN'}</b>
        </span>
      }
      options={[
        { id: 'en', label: t('English'), current: lang === 'en' },
        { id: 'zh', label: '中文', current: lang === 'zh' },
      ]}
      onChoose={(id) => setLang(id as 'en' | 'zh')}
    />
  )
}
