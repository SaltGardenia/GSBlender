import { useEffect, useLayoutEffect, useState } from 'react'
import { PAGES, pageIndex } from './site'
import { navigate, useLocation } from './router'

interface PillPos {
  top: number
  height: number
}

/**
 * Position an absolutely-placed element over a sidebar row.
 *
 * `offsetTop`/`offsetParent` are used instead of `getBoundingClientRect`: the
 * sidebar is a `backdrop-filter` container, and descendants of those can report
 * client rects displaced from their offset box, which is what made the old
 * indicator sit below the selected row.
 */
function rowOffset(row: HTMLElement, host: HTMLElement) {
  let top = 0
  let node: HTMLElement | null = row
  while (node && node !== host) {
    top += node.offsetTop
    node = node.offsetParent as HTMLElement | null
  }
  return { top, height: row.offsetHeight }
}

/** Shared-element highlight: re-measures on navigation, scroll, resize and font load. */
export function useNavPill(active: string): PillPos | null {
  const [pos, setPos] = useState<PillPos | null>(null)

  useLayoutEffect(() => {
    const host = document.getElementById('gsb-nav')
    if (!host) return
    const find = () => host.querySelector<HTMLElement>(`[data-nav-key="${CSS.escape(active)}"]`)
    const measure = () => {
      const row = find()
      if (row) setPos(rowOffset(row, host))
    }
    measure()
    let raf = 0
    const onScroll = () => {
      if (!raf)
        raf = requestAnimationFrame(() => {
          raf = 0
          measure()
        })
    }
    host.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('resize', measure)
    const settle = window.setTimeout(measure, 250)
    document.fonts?.ready.then(measure).catch(() => {})
    return () => {
      host.removeEventListener('scroll', onScroll)
      window.removeEventListener('resize', measure)
      window.clearTimeout(settle)
      if (raf) cancelAnimationFrame(raf)
    }
  }, [active])

  return pos
}

/** Which `[data-heading]` node is at the top of the viewport. */
export function useActiveHeading(headings: { id: string }[]) {
  const [active, setActive] = useState<string | null>(null)
  const key = headings.map((h) => h.id).join('|')
  useEffect(() => {
    let raf = 0
    const update = () => {
      raf = 0
      let current: string | null = null
      for (const h of headings) {
        const el = document.getElementById(h.id)
        if (el && el.getBoundingClientRect().top <= 128) current = h.id
      }
      setActive(current ?? headings[0]?.id ?? null)
    }
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(update)
    }
    update()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => {
      window.removeEventListener('scroll', onScroll)
      if (raf) cancelAnimationFrame(raf)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  return active
}

/** Direction of travel, for mirrored page transitions. */
export function useDirection() {
  const path = useLocation()
  const [state, setState] = useState({ path, dir: 1 as 1 | -1 })
  useEffect(() => {
    if (state.path !== path) setState({ path, dir: pageIndex(path) >= pageIndex(state.path) ? 1 : -1 })
  }, [path, state.path])
  return state.dir
}

/** Pen gesture: direction comes from the sign of the release velocity. */
export function useSwipe() {
  const [start, setStart] = useState<{ x: number; t: number } | null>(null)
  return {
    onPointerDown: (e: React.PointerEvent<HTMLElement>) => {
      if (e.pointerType === 'mouse') return
      setStart({ x: e.clientX, t: performance.now() })
    },
    onPointerUp: (e: React.PointerEvent<HTMLElement>) => {
      if (!start) return
      const dx = e.clientX - start.x
      const dt = Math.max(1, performance.now() - start.t)
      setStart(null)
      const v = dx / dt
      if (Math.abs(v) < 0.5 || Math.abs(dx) < 40) return
      const i = pageIndex(window.location.pathname)
      const target = PAGES[i + (v < 0 ? 1 : -1)]
      if (target) navigate(target.path)
    },
    onPointerCancel: () => setStart(null),
  }
}
