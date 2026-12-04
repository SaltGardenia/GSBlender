export type LayerKey =
  | 'core'
  | 'perception'
  | 'selection'
  | 'material'
  | 'geometry'
  | 'rendering'
  | 'evaluation'
  | 'history'

export interface ToolParam {
  name: string
  default: string | number | boolean | null
  required: boolean
}

export interface ToolDoc {
  name: string
  id: string
  layer: LayerKey
  group: string
  dispatch: string
  description: string
  params: ToolParam[]
}

export interface Heading {
  id: string
  text: string
  depth: 2 | 3
}

export interface LayerMeta {
  key: LayerKey
  plan: string
  title: string
  short: string
  subtitle: string
  href: string
  hue: number
}
