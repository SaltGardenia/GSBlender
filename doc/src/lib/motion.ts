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
