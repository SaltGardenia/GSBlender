import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { PAGES, pageIndex } from './site'
import { project, velocityTracker } from './motion'
import { navigate, routeOf, useLocation } from './router'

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

/** Direction of travel, for mirrored page transitions. */
export function useDirection() {
  const path = useLocation()
  const [state, setState] = useState({ path, dir: 1 as 1 | -1 })
  useEffect(() => {
    if (state.path !== path) setState({ path, dir: pageIndex(path) >= pageIndex(state.path) ? 1 : -1 })
  }, [path, state.path])
  return state.dir
}

/** Progressive resistance past a boundary: the further out, the less it follows. */
function rubberband(overshoot: number, dimension: number, constant = 0.55) {
  return (overshoot * dimension * constant) / (dimension + constant * Math.abs(overshoot))
}

/**
 * Pen gesture for page turns.
 *
 * The page follows the finger 1:1 from the moment the drag commits to the
 * horizontal axis, and the release velocity is handed to the spring that
 * carries it home (or on to the next page). The target page is chosen from the
 * projected rest position, not from where the finger happened to lift, so a
 * short flick throws the page rather than falling back.
 *
 * `drag` is the live offset in px for the caller to render; it must be applied
 * to a `transform` so the browser can composite it.
 */
export function useSwipe() {
  const [drag, setDrag] = useState(0)
  const ref = useRef<{ x: number; y: number; id: number; axis: 'x' | 'y' | null } | null>(null)
  const tracker = useRef(velocityTracker('x'))
  const width = () => window.innerWidth

  return {
    drag,
    handlers: {
      onPointerDown: (e: React.PointerEvent<HTMLElement>) => {
        if (e.pointerType === 'mouse') return
        ref.current = { x: e.clientX, y: e.clientY, id: e.pointerId, axis: null }
        tracker.current.reset()
        tracker.current.onMove(e)
      },
      onPointerMove: (e: React.PointerEvent<HTMLElement>) => {
        const g = ref.current
        if (!g || g.id !== e.pointerId) return
        const dx = e.clientX - g.x
        const dy = e.clientY - g.y
        // commit to an axis only after a small threshold, then never change it
        if (!g.axis) {
          if (Math.hypot(dx, dy) < 10) return
          g.axis = Math.abs(dx) > Math.abs(dy) ? 'x' : 'y'
          if (g.axis === 'x') (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId)
        }
        if (g.axis !== 'x') return
        tracker.current.onMove(e)
        const i = pageIndex(routeOf(window.location.pathname))
        const out = (dx > 0 && i <= 0) || (dx < 0 && i >= PAGES.length - 1)
        setDrag(out ? rubberband(dx, width()) : dx)
      },
      onPointerUp: (e: React.PointerEvent<HTMLElement>) => {
        const g = ref.current
        ref.current = null
        const wasX = g?.axis === 'x'
        setDrag(0)
        if (!g || !wasX) return
        const v = tracker.current.velocity()
        const i = pageIndex(routeOf(window.location.pathname))
        // project where the throw would settle, then pick the neighbouring page
        const projected = (e.clientX - g.x) + project(v)
        const dir = projected < 0 ? 1 : -1
        if (Math.abs(projected) < width() * 0.12) return
        const target = PAGES[i + dir]
        if (target) navigate(target.path)
      },
      onPointerCancel: () => {
        ref.current = null
        setDrag(0)
      },
    },
  }
}

/**
 * True once the document has scrolled away from the top. The sticky bar and
 * the page's own top edge both key off it, so it is tracked once and passed
 * down rather than subscribed to twice.
 */
export function useScrolled(threshold = 8) {
  const [scrolled, setScrolled] = useState(false)
  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > threshold)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [threshold])
  return scrolled
}
