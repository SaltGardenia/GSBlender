import { copyFileSync, readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'

/**
 * Tool descriptions come from the SDK (`tools.json`), so they are not string
 * literals in the components. The audit script needs them as `t()` sources, so
 * they are exposed through this virtual module and merged at runtime.
 */
function toolText(): Plugin {
  const NL = String.fromCharCode(10)
  const id = 'virtual:tool-text'
  const resolved = String.fromCharCode(0) + id
  return {
    name: 'gsb-tool-text',
    resolveId: (source) => (source === id ? resolved : null),
    load: (source) => {
      if (source !== resolved) return null
      const json = JSON.parse(readFileSync(new URL('./tools.json', import.meta.url), 'utf8')) as {
        name: string
        description: string
      }[]
      // tools-cn.ts is keyed by tool name, the catalogue by description: the
      // Chinese map is built here so `t(tool.description)` finds it in Chinese
      const cn = readFileSync(new URL('./src/tools-cn.ts', import.meta.url), 'utf8')
      const byName: Record<string, string> = {}
      for (const m of cn.matchAll(/^\s*([A-Za-z_]\w*)\s*:\s*(["'])((?:\\.|(?!\2).)*)\2/gm)) {
        byName[m[1]] = m[3].replace(/\\'/g, "'")
      }
      const map: Record<string, string> = {}
      const cnMap: Record<string, string> = {}
      for (const tool of json) {
        map[tool.description] = tool.description
        if (byName[tool.name]) cnMap[tool.description] = byName[tool.name]
      }
      // The dev server appends an inline sourcemap to any module that has
      // none, glued onto the last line — so a multi-line export would end in
      // invalid JS. Ending with a source-map comment makes it skip that.
      const src = `export const TOOL_TEXT_EN = ${JSON.stringify(map)}` + NL
      const srcCn = `export const TOOL_TEXT_ZH = ${JSON.stringify(cnMap)}` + NL
      const marker = '//#' + ' sourceMappingURL=data:application/json;base64,' + 'e30='
      return src + marker + NL + srcCn + marker + NL
    },
  }
}

/**
 * GitHub Pages answers unknown paths with 404.html. The site routes on the
 * client (pushState), so a deep link such as /material only works if 404.html
 * is the same shell as index.html — the router then reads the real path.
 *
 * The output dir comes from the resolved config, not `join(cwd, outDir)`: a
 * relative `--outDir` is otherwise resolved twice (once by Vite, once here).
 */
function pagesFallback(): Plugin {
  let dir = 'dist'
  return {
    name: 'gsb-pages-fallback',
    apply: 'build',
    configResolved: (config) => {
      dir = resolve(config.root, config.build.outDir)
    },
    closeBundle: () => {
      copyFileSync(join(dir, 'index.html'), join(dir, '404.html'))
    },
  }
}

/**
 * The version the pages show is the one release-please writes to
 * `version.txt`, so the footer cannot drift from the package.
 */
function appVersion(): Plugin {
  const id = 'virtual:app-version'
  const resolved = String.fromCharCode(0) + id
  return {
    name: 'gsb-app-version',
    resolveId: (source) => (source === id ? resolved : null),
    load: (source) => {
      if (source !== resolved) return null
      const version = readFileSync(new URL('../version.txt', import.meta.url), 'utf8').trim()
      return `export const APP_VERSION = ${JSON.stringify(version)}`
    },
  }
}

// GSBlender developer documentation (static site).
export default defineConfig({
  plugins: [react(), toolText(), appVersion(), pagesFallback()],
  server: { port: 5178, strictPort: true, host: '127.0.0.1' },
  preview: { port: 5178, strictPort: true, host: '127.0.0.1' },
  build: { outDir: 'dist', sourcemap: false },
})
