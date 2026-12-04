import { useEffect, useState } from 'react'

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
  if (to === before) return
  if (opts.replace) window.history.replaceState(null, '', to)
  else window.history.pushState(null, '', to)
  window.dispatchEvent(new PopStateEvent('popstate'))
  // same page, different anchor: only the route hook listens for path changes, so
  // announce the hash change explicitly; never scroll to top in that case
  if (to.split('#')[0] === before.split('#')[0] && to.includes('#')) {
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
  href: path,
  onClick: (e: React.MouseEvent<HTMLAnchorElement>) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return
    e.preventDefault()
    navigate(path)
  },
})
