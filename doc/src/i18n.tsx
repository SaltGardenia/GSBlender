import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import { zh } from './i18n-zh'
import { TOOLS_CN } from './tools-cn'
import { TOOL_TEXT_EN, TOOL_TEXT_ZH } from 'virtual:tool-text'

export type Lang = 'en' | 'zh'

/** `t('English source', { name: value })` → Chinese in `zh`, English otherwise. */
export interface Translate {
  (key: string, vars?: Record<string, string | number>): string
  isZh: boolean
  lang: Lang
}

interface I18nValue {
  lang: Lang
  setLang: (lang: Lang) => void
  t: Translate
}

const identity = ((k: string) => k) as Translate
identity.isZh = false
identity.lang = 'en'

const STORAGE_KEY = 'gsb:lang'
const I18nContext = createContext<I18nValue>({ lang: 'en', setLang: () => {}, t: identity })

/** Stored choice, else the browser language. Read once, at mount. */
const detect = (): Lang => {
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY)
    if (stored === 'en' || stored === 'zh') return stored
  } catch {
    // storage unavailable
  }
  return navigator.language.toLowerCase().startsWith('zh') ? 'zh' : 'en'
}

/**
 * Chinese text is looked up by its English source, so a missing entry renders
 * the English sentence rather than a blank or a key. Nothing is written during
 * render — the document language and storage are updated in an effect.
 */
export function I18nProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(detect)

  useEffect(() => {
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en'
    try {
      window.localStorage.setItem(STORAGE_KEY, lang)
    } catch {
      // ignore
    }
  }, [lang])

  const setLang = useCallback((next: Lang) => setLangState(next), [])
  const value = useMemo<I18nValue>(() => {
    const t = ((key: string, vars?: Record<string, string | number>) => {
      let text: string =
        lang === 'zh' ? (zh[key] ?? TOOLS_CN[key] ?? TOOL_TEXT_ZH[key] ?? key) : TOOL_TEXT_EN[key] ?? key
      if (vars) for (const [k, v] of Object.entries(vars)) text = text.split(`{${k}}`).join(String(v))
      return text
    }) as Translate
    t.isZh = lang === 'zh'
    t.lang = lang
    return { lang, setLang, t }
  }, [lang, setLang])

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>
}

export const useI18n = () => useContext(I18nContext)
