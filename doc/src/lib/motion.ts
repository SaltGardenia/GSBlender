/**
 * Motion you can describe the way Apple does: a spring named by its damping
 * ratio (how much it overshoots) and its response (time to *feel* settled —
 * not a duration). Default is critically damped; bounce is reserved for
 * interactions that carried momentum.
 */
import type { Transition } from 'motion/react'
import { useEffect, useState } from 'react'

export const spring = (response: number, bounce = 0): Transition => ({
  type: 'spring',
  bounce,
  duration: response,
})

export const SPRING = spring(0.42)
export const SPRING_SNAPPY = spring(0.3)
export const SPRING_SOFT = spring(0.5)
export const SPRING_MOMENTUM = spring(0.42, 0.16)

/** Reduced motion: a short cross-fade, never travel. */
export const FADE: Transition = { duration: 0.16, ease: 'easeOut' }

export function useMedia(query: string): boolean {
  const [matches, setMatches] = useState(() =>
    typeof window !== 'undefined' ? window.matchMedia(query).matches : false,
  )
  useEffect(() => {
    const mql = window.matchMedia(query)
    const on = () => setMatches(mql.matches)
    on()
    mql.addEventListener('change', on)
    return () => mql.removeEventListener('change', on)
  }, [query])
  return matches
}

export const useReducedMotionQuery = () => useMedia('(prefers-reduced-motion: reduce)')

/**
 * Where a thrown gesture would come to rest, so the target is chosen from the
 * projection rather than from the release point. Exponential decay, not the
 * textbook v²/2a — this is the curve scroll deceleration actually uses.
 */
export function project(velocity: number, deceleration = 0.998): number {
  return (velocity / 1000) * (deceleration / (1 - deceleration))
}

/**
 * Keep a short pointer history so a gesture has the right velocity at the
 * moment it is let go. Six samples is enough: older points only dilute it.
 */
export interface VelocityTracker {
  onMove: (e: PointerEvent | React.PointerEvent) => void
  velocity: () => number
  reset: () => void
}

export function velocityTracker(axis: 'x' | 'y' = 'x'): VelocityTracker {
  let samples: { p: number; t: number }[] = []
  return {
    onMove: (e) => {
      samples.push({ p: axis === 'x' ? e.clientX : e.clientY, t: performance.now() })
      if (samples.length > 6) samples.shift()
    },
    velocity: () => {
      if (samples.length < 2) return 0
      const first = samples[0]
      const last = samples[samples.length - 1]
      const dt = last.t - first.t
      return dt > 0 ? ((last.p - first.p) / dt) * 1000 : 0
    },
    reset: () => {
      samples = []
    },
  }
}
