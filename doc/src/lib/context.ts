import { createContext, useContext, useSyncExternalStore } from 'react'
import type { Heading } from '../types'

/** Pages publish their headings here; the table of contents subscribes. */
export class HeadingStore {
  /** One stable reference until the next set(): useSyncExternalStore compares by identity. */
  headings: Heading[] = []
  listeners = new Set<() => void>()

  set(headings: Heading[]) {
    this.headings = headings
    this.listeners.forEach((fn) => fn())
  }

  subscribe = (fn: () => void) => {
    this.listeners.add(fn)
    return () => {
      this.listeners.delete(fn)
    }
  }

  snapshot = () => this.headings
}

/** Subscribe to a heading store from a component. */
export const useHeadings = (store: HeadingStore) =>
  useSyncExternalStore(store.subscribe, store.snapshot, store.snapshot)

/** Stable setter: passing `store.set` into effects must not re-trigger them. */
export const bindSetter = (store: HeadingStore) => (h: Heading[]) => store.set(h)

export interface DocsContextValue {
  headings: HeadingStore
  onHeadings: (h: Heading[]) => void
  gotoAnchor: (id: string) => void
}

export const DocsContext = createContext<DocsContextValue>({
  headings: new HeadingStore(),
  onHeadings: () => {},
  gotoAnchor: () => {},
})

export const useDocs = () => useContext(DocsContext)
