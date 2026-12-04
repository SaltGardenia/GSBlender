import { useEffect } from 'react'
import type { Heading } from '../types'

/**
 * Publish the page's headings for the table of contents. Section ids are
 * language independent; the visible text is stored beside them so the TOC
 * follows a language switch. Re-runs when the copy changes.
 */
export function usePageHeadings(
  entries: { id: string; text: string }[],
  onHeadings: (h: Heading[]) => void,
) {
  const signature = entries.map((e) => `${e.id}:${e.text}`).join('|')
  useEffect(() => {
    onHeadings(entries.map((e) => ({ id: e.id, text: e.text, depth: 2 as const })))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [signature, onHeadings])
}

export const slug = (text: string) =>
  text
    .toLowerCase()
    .replace(/[`~!@#$%^&*()+=|\{}[\]:;"'<>,.?/]/g, '')
    .trim()
    .replace(/\s+/g, '-')

export interface PageProps {
  onHeadings: (h: Heading[]) => void
}
