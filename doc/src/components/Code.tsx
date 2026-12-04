import { useEffect, useRef, useState } from 'react'
import { useI18n } from '../i18n'

function useCopy(timeout = 1400) {
  const [done, setDone] = useState(false)
  const timer = useRef<number | undefined>(undefined)
  useEffect(() => () => window.clearTimeout(timer.current), [])
  const copy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text)
    } catch {
      const ta = document.createElement('textarea')
      ta.value = text
      ta.style.position = 'fixed'
      ta.style.opacity = '0'
      document.body.appendChild(ta)
      ta.select()
      document.execCommand('copy')
      ta.remove()
    }
    setDone(true)
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => setDone(false), timeout)
  }
  return { done, copy }
}

const KEYWORD =
  /^(def|class|return|import|from|as|if|else|elif|for|while|in|not|and|or|None|True|False|with|try|except|finally|raise|yield|lambda|pass|is|async|await|assert|del|global)\b/

/** Minimal Python highlighter: strings, comments, keywords, calls and numbers. */
function tokenize(line: string) {
  const out: { text: string; cls: string }[] = []
  const hash = line.search(/(^|\s)#/)
  const code = hash >= 0 ? line.slice(0, hash) : line
  const comment = hash >= 0 ? line.slice(hash) : ''
  const re = /("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|([A-Za-z_]\w*)|(\d+(?:\.\d+)?)|([^\w"'#]+)/g
  let m: RegExpExecArray | null
  while ((m = re.exec(code))) {
    if (m[1]) out.push({ text: m[1], cls: 'tok-s' })
    else if (m[2]) {
      const call = code[re.lastIndex] === '('
      out.push({ text: m[2], cls: KEYWORD.test(m[2]) ? 'tok-k' : call ? 'tok-f' : '' })
    } else if (m[3]) out.push({ text: m[3], cls: 'tok-n' })
    else out.push({ text: m[4], cls: '' })
  }
  if (comment) out.push({ text: comment, cls: 'tok-c' })
  return out
}

export function Code({
  code,
  lang = 'python',
  title,
}: {
  code: string
  lang?: 'python' | 'bash'
  title?: string
}) {
  const { t } = useI18n()
  const { done, copy } = useCopy()
  const source = code.replace(/^\n+|\n+$/g, '')
  const lines = source.split('\n')

  return (
    <div className="code">
      {title && <div className="code__title">{title}</div>}
      <button className="copy" data-done={done} onClick={() => copy(source)} aria-label={t('Copy code')}>
        {done ? t('Copied') : t('Copy')}
      </button>
      <pre tabIndex={0}>
        <code>
          {lines.map((line, i) => (
            <span key={i}>
              {lang === 'python'
                ? tokenize(line).map((t, j) => (
                    <span key={j} className={t.cls}>
                      {t.text}
                    </span>
                  ))
                : line}
              {'\n'}
            </span>
          ))}
        </code>
      </pre>
    </div>
  )
}
