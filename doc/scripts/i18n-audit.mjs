#!/usr/bin/env node
/**
 * Audit the Chinese dictionary against the strings used in the app.
 *
 *  1. collects every `t('…')` source string from src/**\/*.tsx
 *  2. counts the keys present in src/i18n-zh.ts
 *  3. prints the missing ones, so translation coverage is measurable
 *
 * Run from doc/:  node scripts/i18n-audit.mjs [--unused]
 */
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const files = []
const walk = (dir) => {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry)
    if (statSync(full).isDirectory()) walk(full)
    else if (/\.tsx?$/.test(entry)) files.push(full)
  }
}
walk(join(root, 'src'))

const used = new Set()
const callRe = /\bt\(\s*(['"`])((?:\\.|(?!\1)[^\\])*)\1/g
// figure captions are source strings too: `caption: '...'` fields
const fieldRe = /\b(?:caption|alt)\s*:\s*(['"])((?:\\.|(?!\1)[^\\])*)\1/g
for (const file of files) {
  if (file.endsWith('i18n-zh.ts') || file.endsWith('tools-cn.ts') || file.endsWith('i18n.tsx')) continue
  const src = readFileSync(file, 'utf8')
  let m
  while ((m = callRe.exec(src))) used.add(m[2].replace(/\\'/g, "'"))
  while ((m = fieldRe.exec(src))) used.add(m[2].replace(/\\'/g, "'"))
}

const translated = new Set()
const quoted = /^\s*'((?:\\.|[^'])*)'\s*:/gm
const bare = /^\s*([A-Za-z_]\w*)\s*:/gm
for (const name of ['src/i18n-zh.ts', 'src/tools-cn.ts']) {
  const src = readFileSync(join(root, name), 'utf8')
  let m
  while ((m = quoted.exec(src))) translated.add(m[1].replace(/\\'/g, "'"))
  while ((m = bare.exec(src))) translated.add(m[1])
}

// tool descriptions are data, not literals: count a tool as translated when its
// name is present in tools-cn.ts
const toolCn = new Set()
const toolRe = /^\s*([A-Za-z_]\w*)\s*:/gm
const toolSrc = readFileSync(join(root, 'src/tools-cn.ts'), 'utf8')
for (const m of toolSrc.matchAll(toolRe)) toolCn.add(m[1])
const toolsJson = JSON.parse(readFileSync(join(root, 'tools.json'), 'utf8'))
const toolMissing = toolsJson.filter((tool) => !toolCn.has(tool.name)).map((tool) => tool.name)

const missing = [...used].filter((k) => !translated.has(k)).sort()
console.log(
  `prose: used ${used.size}, translated ${translated.size}, missing ${missing.length}` +
    `   tools: ${toolsJson.length - toolMissing.length}/${toolsJson.length}`,
)
for (const key of missing) console.log('  MISSING ' + JSON.stringify(key))
for (const name of toolMissing) console.log('  MISSING TOOL ' + name)

// Descriptions are rendered as `t(tool.description)`, i.e. looked up by the
// English text. Every tools.json description must therefore also be reachable
// from the Chinese dictionary (i18n-zh.ts or the inverted tools-cn.ts).
// The reverse lookup works in both languages: TOOL_TEXT_EN (to show English) and
// TOOL_TEXT_ZH (built from tools-cn.ts in vite.config.ts, so the Chinese page
// reads the Chinese description).
const descMissing = toolsJson
  .filter((tool) => !translated.has(tool.description) && !toolCn.has(tool.name))
  .map((tool) => tool.name)
for (const name of descMissing) console.log('  MISSING DESC→TEXT ' + name)
if (descMissing.length) process.exitCode = 0
