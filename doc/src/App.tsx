import { useEffect, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { LAYERS, layerCounts, totalTools } from './lib/catalog'
import { FADE, SPRING_SOFT, useReducedMotionQuery } from './lib/motion'
import { navigate, to, useLocation } from './lib/router'
import { PAGES, pageIndex, pageTitle } from './lib/site'
import { useNavPill } from './lib/hooks'
import { TopBar } from './components/TopBar'
import { Footer } from './components/Footer'
import { SearchPalette } from './components/SearchPalette'
import { ThemeToggle, LangToggle } from './components/Preferences'

import { Overview } from './pages/Overview'
import { Quickstart } from './pages/Quickstart'
import { Architecture } from './pages/Architecture'
import { ModulePage } from './pages/Module'
import { ToolsPage } from './pages/Tools'
import { Concepts } from './pages/Concepts'
import { PluginsPage } from './pages/Plugins'
import { BlenderPage } from './pages/Blender'
import { PhaseTwoPage } from './pages/PhaseTwo'
import { useI18n } from './i18n'

const START = PAGES.filter((p) => p.group === 'start')
const MODULES = PAGES.filter((p) => p.group === 'module')
const REFERENCE = PAGES.filter((p) => p.group === 'reference')

const resolve = (path: string) => {
  const clean = (path.split('#')[0].replace(/\/+$/, '') || '/') as string
  return PAGES.some((p) => p.path === clean) ? clean : '/'
}

export default function App() {
  const { t, lang } = useI18n()
  const raw = useLocation()
  const path = resolve(raw)
  const reduced = useReducedMotionQuery()
  const [searchOpen, setSearchOpen] = useState(false)
  const title = t(pageTitle(path))

  const i = pageIndex(path)
  const prev = i > 0 ? PAGES[i - 1] : null
  const next = i >= 0 && i < PAGES.length - 1 ? PAGES[i + 1] : null
  const layer = LAYERS.find((l) => l.href === path)

  useEffect(() => {
    document.title = `${title} · GSBlender`
    const hash = window.location.hash.slice(1)
    if (hash) {
      // deep link into this page: let the content mount, then reveal the target
      let tries = 0
      const reveal = () => {
        const el = document.getElementById(hash)
        if (!el) {
          if (tries++ < 30) requestAnimationFrame(reveal)
          return
        }
        el.scrollIntoView({ block: 'center', behavior: reduced ? 'auto' : 'smooth' })
        el.classList.add('flash')
        window.setTimeout(() => el.classList.remove('flash'), 1500)
      }
      requestAnimationFrame(reveal)
      return
    }
    window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, lang, title])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing =
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        (e.target instanceof HTMLElement && e.target.isContentEditable)
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setSearchOpen((v) => !v)
      } else if (e.key === '/' && !typing) {
        e.preventDefault()
        setSearchOpen(true)
      } else if (e.key === 'Escape') {
        setSearchOpen(false)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  return (
    <>
      <div className="shell">
        {/* the rail is permanent: every page is reachable from it, always */}
        <Sidebar path={path} onSearch={() => setSearchOpen(true)} />
        <div className="shell__main">
          <TopBar path={path} layer={layer} pageTitle={title} />
          <div className={path === '/tools' ? 'content content--wide' : 'content'}>
            <AnimatePresence mode="wait" initial={false}>
              <motion.main
                key={`${path}:${lang}`}
                id="main-start"
                className="page"
                tabIndex={-1}
                initial={reduced ? { opacity: 0 } : { opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={reduced ? { opacity: 0 } : { opacity: 0, y: -6 }}
                transition={reduced ? FADE : SPRING_SOFT}
              >
                <Page path={path} />
                <nav className="pager">
                  {prev ? (
                    <a {...to(prev.path)}>
                      <small>{t('Previous')}</small>
                      <span>← {t(prev.title)}</span>
                    </a>
                  ) : (
                    <span />
                  )}
                  {next ? (
                    <a {...to(next.path)} data-next="true">
                      <small>{t('Next')}</small>
                      <span>{t(next.title)} →</span>
                    </a>
                  ) : (
                    <span />
                  )}
                </nav>
                <Footer />
              </motion.main>
            </AnimatePresence>
          </div>
        </div>
      </div>
      <SearchPalette open={searchOpen} onClose={() => setSearchOpen(false)} />
      <a
        className="skip"
        href="#main-start"
        onClick={(e) => {
          e.preventDefault()
          document.getElementById('main-start')?.focus()
        }}
      >
        {t('Skip to content')}
      </a>
    </>
  )
}

function Page({ path }: { path: string }) {
  switch (path) {
    case '/':
      return <Overview />
    case '/quickstart':
      return <Quickstart />
    case '/architecture':
      return <Architecture />
    case '/tools':
      return <ToolsPage />
    case '/concepts':
      return <Concepts />
    case '/plugins':
      return <PluginsPage />
    case '/blender':
      return <BlenderPage />
    case '/phase-2':
      return <PhaseTwoPage />
    default: {
      const dl = LAYERS.find((l) => l.href === path)
      return dl ? <ModulePage layer={dl} /> : <Overview />
    }
  }
}

/** The platform's modifier for the search shortcut, for the hint in the rail. */
function modKey() {
  const platform =
    (navigator as Navigator & { userAgentData?: { platform?: string } }).userAgentData?.platform ??
    navigator.platform
  return /win/i.test(platform) ? 'Ctrl' : '⌘'
}

function Sidebar({ path, onSearch }: { path: string; onSearch: () => void }) {
  const { t } = useI18n()
  const pill = useNavPill(path)
  return (
    <aside className="sidebar" aria-label={t('Documentation')}>
      <nav className="sidebar__scroll" id="gsb-nav">
        {pill && (
          <motion.span
            aria-hidden
            className="nav-pill"
            style={{ height: pill.height }}
            initial={false}
            animate={{ y: pill.top }}
            transition={SPRING_SOFT}
          />
        )}
        <div className="nav-section">{t('Start')}</div>
        {START.map((p) => (
          <Nav key={p.path} path={p.path} label={t(p.short)} plan={p.plan} active={path === p.path} />
        ))}
        <div className="nav-section">{t('Modules')}</div>
        {MODULES.map((p) => {
          const l = LAYERS.find((x) => x.href === p.path)
          return (
            <Nav
              key={p.path}
              path={p.path}
              plan={p.plan}
              label={t(p.short)}
              count={l ? layerCounts[l.key] : undefined}
              hue={l?.hue}
              active={path === p.path}
            />
          )
        })}
        <div className="nav-section">{t('Reference')}</div>
        {REFERENCE.map((p) => (
          <Nav
            key={p.path}
            path={p.path}
            plan={p.plan}
            label={t(p.short)}
            count={p.path === '/tools' ? totalTools : undefined}
            active={path === p.path}
          />
        ))}
      </nav>
      <div className="sidebar__foot">
        <button className="sidebar__search" type="button" onClick={onSearch} aria-label={t('Search ({mod} K)', { mod: modKey() })}>
          <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden>
            <circle cx="7" cy="7" r="4.4" fill="none" stroke="currentColor" strokeWidth="1.6" />
            <path d="m10.3 10.3 3.4 3.4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          </svg>
          <span>{t('Search')}</span>
          <kbd>{modKey()}</kbd>
          <kbd>K</kbd>
        </button>
        <div className="sidebar__meta">
          <span>{t('{n} tools', { n: totalTools })}</span>
          <span>{t('v{version}', { version: '0.1.0' })}</span>
        </div>
        <div className="sidebar__prefs">
          <ThemeToggle placement="up" />
          <LangToggle />
        </div>
      </div>
    </aside>
  )
}

function Nav({
  path,
  label,
  plan,
  count,
  hue,
  active,
}: {
  path: string
  label: string
  plan: string
  count?: number
  hue?: number
  active: boolean
}) {
  return (
    <a
      className="nav-item"
      href={path}
      data-nav-key={path}
      aria-current={active ? 'page' : undefined}
      style={hue !== undefined ? ({ ['--layer' as string]: `hsl(${hue} 66% 45%)` } as React.CSSProperties) : undefined}
      onClick={(e) => {
        e.preventDefault()
        navigate(path)
      }}
    >
      <span className="nav-item__id">{plan}</span>
      <span className="nav-item__label">{label}</span>
      {count !== undefined && <span className="nav-item__count">{count}</span>}
    </a>
  )
}
