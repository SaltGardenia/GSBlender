import { useEffect, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { LAYERS } from './lib/catalog'
import { FADE, SPRING_SOFT, useReducedMotionQuery } from './lib/motion'
import { routeOf, to, useLocation } from './lib/router'
import { PAGES, pageIndex, pageTitle } from './lib/site'
import { useDirection, useScrolled, useSwipe } from './lib/hooks'
import { TopBar } from './components/TopBar'
import { Footer } from './components/Footer'
import { BackToTop } from './components/BackToTop'
import { SearchPalette } from './components/SearchPalette'

import { Overview } from './pages/Overview'
import { Quickstart } from './pages/Quickstart'
import { ModulePage } from './pages/Module'
import { ToolsPage } from './pages/Tools'
import { Concepts } from './pages/Concepts'
import { PluginsPage } from './pages/Plugins'
import { BlenderPage } from './pages/Blender'
import { useI18n } from './i18n'

/**
 * Pages travel along the axis of the section order. `custom` is the direction
 * of travel: +1 for "next", -1 for "previous", read from the entering page's
 * `custom` prop by both halves of the swap.
 */
const PAGE_VARIANTS = {
  enter: (dir: number) => ({ opacity: 0, x: dir * OFFSET }),
  center: { opacity: 1, x: 0 },
  exit: (dir: number) => ({ opacity: 0, x: -dir * OFFSET }),
}
const OFFSET = 24

/**
 * `location.pathname` carries the site base (`/GSBlender/` on GitHub Pages), so
 * deep links have to be reduced to a route before lookup.
 */
const resolve = (path: string) => {
  const clean = (routeOf(path).split('#')[0].replace(/\/+$/, '') || '/') as string
  return PAGES.some((p) => p.path === clean) ? clean : '/'
}

export default function App() {
  const { t, lang } = useI18n()
  const raw = useLocation()
  const path = resolve(raw)
  const reduced = useReducedMotionQuery()
  const [searchOpen, setSearchOpen] = useState(false)
  const title = t(pageTitle(path))
  const dir = useDirection()
  const scrolled = useScrolled()
  const { drag: swipe, handlers: swipeHandlers } = useSwipe()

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
        <div className="shell__main">
          <TopBar
            path={path}
            layer={layer}
            pageTitle={title}
            scrolled={scrolled}
          />
          <div className={path === '/tools' ? 'content content--wide' : 'content'}>
            <AnimatePresence mode="wait" initial={false} custom={dir}>
              <motion.main
                key={`${path}:${lang}`}
                id="main-start"
                className="page"
                data-scrolled={scrolled}
                tabIndex={-1}
                // the page follows the finger while a swipe is in progress, so the
                // gesture is 1:1 instead of only landing at the end
                style={swipe ? { x: swipe } : undefined}
                {...swipeHandlers}
                // entering from the right leaves to the left: returning plays the
                // same path backwards instead of a new one
                custom={dir}
                variants={PAGE_VARIANTS}
                initial="enter"
                animate="center"
                exit="exit"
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
      <BackToTop />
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
    case '/tools':
      return <ToolsPage />
    case '/concepts':
      return <Concepts />
    case '/plugins':
      return <PluginsPage />
    case '/blender':
      return <BlenderPage />
    default: {
      const dl = LAYERS.find((l) => l.href === path)
      return dl ? <ModulePage layer={dl} /> : <Overview />
    }
  }
}
