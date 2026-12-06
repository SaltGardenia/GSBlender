/// <reference types="vite/client" />

declare module 'virtual:app-version' {
  export const APP_VERSION: string
}

declare module 'virtual:tool-text' {
  export const TOOL_TEXT_EN: Record<string, string>
  export const TOOL_TEXT_ZH: Record<string, string>
}
