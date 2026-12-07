import { useI18n } from '../i18n'
import { useTheme } from '../theme'

/* --------------------------------------------------------------- glyphs -- */

/* Feather moon and sun, drawn at 18px: the pair reads as one control because
   both share a box, a stroke weight and a round cap. */
const Moon = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
    <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
  </svg>
)
const Sun = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
    <circle cx="12" cy="12" r="5" />
    <path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42" />
  </svg>
)

/* --------------------------------------------------------------- toggles -- */

/**
 * Language and theme as two separate capsules, not cells of one — pressing
 * one should never look like it changed the other. The language button names
 * the script it switches to — 中 while reading English, EN while reading
 * Chinese — and the theme button shows the mode a press would enter: moon in
 * light, sun in dark. Each glyph is keyed by its state, so React mounts a new
 * span and the pop animation replays on every press.
 */
export function NavActions() {
  const { lang, setLang, t } = useI18n()
  const { choice, setChoice } = useTheme()
  const dark = choice === 'dark'
  const langLabel = t('Switch to {language}', { language: lang === 'zh' ? 'English' : '中文' })
  const themeLabel = dark ? t('Switch to light mode') : t('Switch to dark mode')
  return (
    <>
      <button
        type="button"
        className="nav-action-pill lang-toggle"
        aria-label={langLabel}
        title={langLabel}
        onClick={() => setLang(lang === 'zh' ? 'en' : 'zh')}
      >
        <span key={lang} className="toggle-pop">
          {lang === 'zh' ? 'EN' : '中'}
        </span>
      </button>
      <button
        type="button"
        className="nav-action-pill theme-toggle"
        aria-label={themeLabel}
        title={themeLabel}
        aria-pressed={dark}
        onClick={() => setChoice(dark ? 'light' : 'dark')}
      >
        <span key={String(dark)} className="toggle-pop">
          {dark ? <Sun /> : <Moon />}
        </span>
      </button>
    </>
  )
}
