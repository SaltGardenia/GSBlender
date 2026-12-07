import { useEffect, useState } from 'react'

/** Site root as built: `/`, or `/GSBlender/` on GitHub Pages. */
export const BASE = import.meta.env.BASE_URL
/** A served pathname reduced to the route the app routes on. */
export const routeOf = (pathname: string) =>
  pathname.startsWith(BASE) ? pathname.slice(BASE.length - 1) : pathname
/** A route as the browser should see it (`/` becomes `/GSBlender/` on Pages). */
export const withBase = (route: string) => BASE.replace(/\/+$/, '') + route

/** Dependency-free history router: pushState + a synthetic popstate. */
export function useLocation(): string {
  // the hash is part of the location: deep links (`/material#set_material`) are
  // in-app navigation too, not just an anchor on first load
  const [path, setPath] = useState(() => window.location.pathname + window.location.hash)
  useEffect(() => {
    const onPop = () => setPath(window.location.pathname + window.location.hash)
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])
  return path
}

export function navigate(to: string, opts: { replace?: boolean } = {}) {
  const before = window.location.pathname + window.location.hash
  // routes are site-relative; the served path carries the base (`/GSBlender/`)
  const url = withBase(to)
  if (url === before) return
  if (opts.replace) window.history.replaceState(null, '', url)
  else window.history.pushState(null, '', url)
  window.dispatchEvent(new PopStateEvent('popstate'))
  // same page, different anchor: only the route hook listens for path changes, so
  // announce the hash change explicitly; never scroll to top in that case
  if (url.split('#')[0] === before.split('#')[0] && url.includes('#')) {
    try {
      window.dispatchEvent(new HashChangeEvent('hashchange'))
    } catch {
      window.dispatchEvent(new Event('hashchange'))
    }
    return
  }
  window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior })
}

/** Anchor props for an internal link: real href, intercepted click. */
export const to = (path: string) => ({
  href: withBase(path),
  onClick: (e: React.MouseEvent<HTMLAnchorElement>) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return
    e.preventDefault()
    navigate(path)
  },
})
