import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'

export type ThemeChoice = 'system' | 'light' | 'dark'

interface ThemeValue {
  choice: ThemeChoice
  resolved: 'light' | 'dark'
  setChoice: (choice: ThemeChoice) => void
}

const STORAGE_KEY = 'gsb:theme'
const ThemeContext = createContext<ThemeValue>({
  choice: 'system',
  resolved: 'light',
  setChoice: () => {},
})

const readChoice = (): ThemeChoice => {
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY)
    if (stored === 'light' || stored === 'dark' || stored === 'system') return stored
  } catch {
    // storage unavailable: follow the OS
  }
  return 'system'
}

/**
 * Apply the resolved theme to `<html>`. The boot script in index.html does the
 * same before first paint; this keeps it in step on every change.
 */
function applyTheme(resolved: 'light' | 'dark') {
  const root = document.documentElement
  root.dataset.theme = resolved
  root.style.colorScheme = resolved
}

/**
 * `system` follows the OS live; an explicit choice wins until changed. The
 * provider only *reads* state during render — writes happen in effects, so no
 * update happens while React is rendering other components.
 */
export function ThemeProvider({ children }: { children: ReactNode }) {
  const [choice, setChoiceState] = useState<ThemeChoice>(readChoice)
  const [dark, setDark] = useState(false)

  useEffect(() => {
    const mql = window.matchMedia('(prefers-color-scheme: dark)')
    const sync = () => setDark(mql.matches)
    sync()
    mql.addEventListener('change', sync)
    return () => mql.removeEventListener('change', sync)
  }, [])

  const resolved: 'light' | 'dark' = choice === 'dark' || (choice === 'system' && dark) ? 'dark' : 'light'

  useEffect(() => {
    applyTheme(resolved)
    try {
      window.localStorage.setItem(STORAGE_KEY, choice)
    } catch {
      // ignore
    }
  }, [choice, resolved])

  const setChoice = useCallback((next: ThemeChoice) => setChoiceState(next), [])
  const value = useMemo<ThemeValue>(() => ({ choice, resolved, setChoice }), [choice, resolved, setChoice])
  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>
}

export const useTheme = () => useContext(ThemeContext)
