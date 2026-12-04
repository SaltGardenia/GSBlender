import { useEffect, useMemo, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { LAYERS, layerCounts, totalTools } from './lib/catalog'
import type { Heading } from './types'
import { FADE, SPRING_SOFT, useReducedMotionQuery } from './lib/motion'
import { navigate, to, useLocation } from './lib/router'
import { PAGES, pageIndex, pageTitle } from './lib/site'
import { useActiveHeading, useNavPill } from './lib/hooks'
import { bindSetter, DocsContext, HeadingStore, useHeadings } from './lib/context'
import { TopBar } from './components/TopBar'
import { Footer } from './components/Footer'
import { SearchPalette } from './components/SearchPalette'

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
  const [headings] = useState(() => new HeadingStore())
  const [setHeadings] = useState(() => bindSetter(headings))
  const list = useHeadings(headings)
  const active = useActiveHeading(list)
  const [searchOpen, setSearchOpen] = useState(false)
  const [menu, setMenu] = useState(false)
  const title = t(pageTitle(path))

  const i = pageIndex(path)
  const prev = i > 0 ? PAGES[i - 1] : null
  const next = i >= 0 && i < PAGES.length - 1 ? PAGES[i + 1] : null
  const layer = LAYERS.find((l) => l.href === path)

  useEffect(() => {
    document.title = `${title} · GSBlender`
    setMenu(false)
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
    headings.set([]) // the outgoing page's TOC must not outlive it
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, headings, lang, title])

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

  const ctx = useMemo(
    () => ({
      headings,
      onHeadings: setHeadings,
      gotoAnchor: (id: string) => {
        document.getElementById(id)?.scrollIntoView({ block: 'center', behavior: 'smooth' })
        history.replaceState(null, '', `${location.pathname}#${id}`)
      },
    }),
    [headings],
  )

  return (
    <DocsContext.Provider value={ctx}>
      <div className="shell">
        <Sidebar path={path} open={menu} onClose={() => setMenu(false)} />
        <AnimatePresence>
          {menu && (
            <motion.div
              className="scrim"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={FADE}
              onClick={() => setMenu(false)}
            />
          )}
        </AnimatePresence>
        <div className="shell__main">
          <TopBar
            layer={layer}
            pageTitle={title}
            onSearch={() => setSearchOpen(true)}
            onMenu={() => setMenu(true)}
          />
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
                <Page path={path} onHeadings={setHeadings} />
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
            {list.length > 0 && (
              <Toc
                headings={list}
                active={active}
                onSelect={(id) => {
                  document.getElementById(id)?.scrollIntoView({ block: 'start', behavior: 'smooth' })
                  history.replaceState(null, '', `#${id}`)
                }}
              />
            )}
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
    </DocsContext.Provider>
  )
}

function Page({ path, onHeadings }: { path: string; onHeadings: (h: Heading[]) => void }) {
  switch (path) {
    case '/':
      return <Overview onHeadings={onHeadings} />
    case '/quickstart':
      return <Quickstart onHeadings={onHeadings} />
    case '/architecture':
      return <Architecture onHeadings={onHeadings} />
    case '/tools':
      return <ToolsPage onHeadings={onHeadings} />
    case '/concepts':
      return <Concepts onHeadings={onHeadings} />
    case '/plugins':
      return <PluginsPage onHeadings={onHeadings} />
    case '/blender':
      return <BlenderPage onHeadings={onHeadings} />
    case '/phase-2':
      return <PhaseTwoPage onHeadings={onHeadings} />
    default: {
      const dl = LAYERS.find((l) => l.href === path)
      return dl ? <ModulePage layer={dl} onHeadings={onHeadings} /> : <Overview onHeadings={onHeadings} />
    }
  }
}

function Sidebar({ path, open, onClose }: { path: string; open: boolean; onClose: () => void }) {
  const { t } = useI18n()
  const pill = useNavPill(path)
  return (
    <aside className="sidebar" data-open={open} aria-label={t('Documentation')}>
      <div className="sidebar__head">
        <a
          className="brand"
          href="/"
          onClick={(e) => {
            e.preventDefault()
            onClose()
            navigate('/')
          }}
        >
          <span className="brand__mark" aria-hidden />
          <span>GSBlender</span>
        </a>
        <button className="icon-btn sidebar__close" aria-label={t('Close navigation')} onClick={onClose}>
          ✕
        </button>
      </div>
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
          <Nav key={p.path} path={p.path} label={t(p.short)} plan={p.plan} active={path === p.path} onClose={onClose} />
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
              onClose={onClose}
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
            onClose={onClose}
          />
        ))}
      </nav>
      <div className="sidebar__foot">
        <span>{t('{n} tools', { n: totalTools })}</span>
        <span>{t('v{version}', { version: '0.1.0' })}</span>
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
  onClose,
}: {
  path: string
  label: string
  plan: string
  count?: number
  hue?: number
  active: boolean
  onClose: () => void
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
        onClose()
        navigate(path)
      }}
    >
      <span className="nav-item__id">{plan}</span>
      <span className="nav-item__label">{label}</span>
      {count !== undefined && <span className="nav-item__count">{count}</span>}
    </a>
  )
}

function Toc({
  headings,
  active,
  onSelect,
}: {
  headings: Heading[]
  active: string | null
  onSelect: (id: string) => void
}) {
  const { t } = useI18n()
  const items = useMemo(() => headings.filter((h) => h.depth === 2), [headings])
  return (
    <aside className="toc" aria-label={t('On this page')}>
      <div className="toc__title">{t('On this page')}</div>
      {items.map((h) => (
        <a
          key={h.id}
          href={`#${h.id}`}
          data-active={active === h.id}
          onClick={(e) => {
            e.preventDefault()
            onSelect(h.id)
          }}
        >
          {h.text}
        </a>
      ))}
    </aside>
  )
}
