#!/usr/bin/env node
/**
 * Regenerate ``tools.json`` from the SDK catalogue.
 *
 *   python -c "import json; from gsblender.agent_interface.python_sdk import tool_specs; print(json.dumps(tool_specs()))" > doc/tools.json
 *
 * Python cannot easily emit the per-parameter view the site renders, so this
 * script is the single source of truth: it runs the SDK, describes every tool
 * (id, layer, group, description, parameters with defaults) and writes the
 * catalogue the documentation imports.  Run from ``doc/``:
 *
 *   node scripts/export-tools.mjs
 */
import { execFileSync } from 'node:child_process'
import { writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..')
const probe = `
import inspect, json
from gsblender.agent_interface.python_sdk import TOOL_SPECS, GSBlender
out = []
for name, spec in TOOL_SPECS.items():
    fn = getattr(GSBlender, name, None)
    params = []
    if fn is not None:
        for pname, p in inspect.signature(fn).parameters.items():
            if pname == "self":
                continue
            default = p.default
            if default is inspect.Parameter.empty:
                params.append({"name": pname, "default": None, "required": True})
            else:
                try:
                    json.dumps(default)
                    value = default
                except TypeError:
                    value = repr(default)
                if isinstance(value, tuple):
                    value = list(value)
                params.append({"name": pname, "default": value, "required": False})
    out.append({"name": name, "id": spec["id"], "layer": spec["layer"], "group": spec["group"],
                "dispatch": spec.get("dispatch", "sdk"), "description": spec["description"],
                "params": params, "mutates": bool(spec.get("mutates"))})
print(json.dumps(out))
`
const json = execFileSync('python', ['-c', probe], { cwd: root, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 })
const tools = JSON.parse(json)
const target = join(root, 'doc', 'tools.json')
writeFileSync(target, JSON.stringify(tools, null, 1) + '\n', 'utf8')
console.log(`wrote ${tools.length} tools to ${target}`)
