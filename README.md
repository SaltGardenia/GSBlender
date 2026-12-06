<div align="center">

# GSBlender

**3D Gaussian Splatting that agents can read, edit and check — headless, or inside Blender.**

[![CI](https://github.com/SaltGardenia/GSBlender/actions/workflows/pr-labels.yml/badge.svg?branch=dev)](https://github.com/SaltGardenia/GSBlender/actions/workflows/pr-labels.yml)
[![Tests](https://img.shields.io/badge/tests-274%20passed-brightgreen)](tests/test_regressions.py)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Blender](https://img.shields.io/badge/Blender-5.3-E87D0D?logo=blender&logoColor=white)](doc/src/pages/Blender.tsx)
[![Tools](https://img.shields.io/badge/tools-291-6f42c1)](doc/tools.json)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-2ea44f?logo=github&logoColor=white)](https://saltgardenia.github.io/GSBlender/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Overview](#overview) ·
[Features](#features) ·
[Install](#install) ·
[Quick start](#quick-start) ·
[Inside Blender](#inside-blender) ·
[Transports](#four-transports-one-api) ·
[Tool reference](#tool-reference) ·
[Architecture](#architecture) ·
[Development](#development) ·
[Known limits](#known-limits)

</div>

<p align="center">
  <img src="doc/src/figures/p2-grounding.png" width="100%" alt="Selecting the same surface from text, a 3D point, a pixel and a 2D box">
</p>

<p align="center"><i>One selection contract, four ways in: a text description, a 3D point, a pixel under the cursor, a 2D box on the camera — all resolve to the same region. Figures produced by the toolkit on a real reconstruction in <code>data/</code>.</i></p>

---

## Overview

GSBlender is a Python toolkit for **inspecting, editing, rendering and evaluating 3D Gaussian Splatting (3DGS / 2DGS) assets**. It is built so that an *agent* — not a human clicking in a viewport — can operate on a reconstruction safely: every operation has a typed signature, a result contract, a transaction and an undo record.

It runs **headless** with only NumPy, or **inside Blender 5.3**, where the same API reads the real scene, renders with Cycles from exactly the same camera matrices as the built-in rasterizer, and writes edits back to the object.

The design keeps two things apart:

- **the decision** (“make the handle metallic”) — made by a model, a tool call or a script, and
- **the correctness of the operation** — schema validation, scope and safety checks, the actual edit, a before/after metric, and a rollback if the metric got worse.

> **Status:** pre-1.0 (`0.4.0`, released). The API is stable against the tool catalogue in [`doc/tools.json`](doc/tools.json); the test suite is the contract.

---

## Features

<table>
<tr>
<td width="50%" valign="top">

**Understand**

- Scene summaries: geometry, appearance, material status, spatial statistics
- Every AOV an agent needs — RGB, depth, normal, albedo, roughness, metallic, alpha, **gaussian-ID**, region-ID, visibility
- Normals, planarity and distribution statistics
- Coverage over view sets and *suggested next views* for what is still unobserved

</td>
<td width="50%" valign="top">

**Select & organise**

- By rules (position, colour, opacity, size), a 3D point, a pixel, a 2D box, a polygon, or a text description
- Two independent region spaces: **material** zones and **component** parts, with hierarchy
- Merge, split, rename, propagate through views, query statistics

</td>
</tr>
<tr>
<td valign="top">

**Edit**

- PBR material: albedo / roughness / metallic per gaussian or per region; smooth, estimate, reconstruct
- Geometry: move, rotate, scale, delete, densify, prune, refit normals, edit 2DGS disk frames
- Pseudo-continuous edits on discrete splats, with boundary preservation

</td>
<td valign="top">

**Render & evaluate**

- Software **gaussian rasterizer** (NumPy, deterministic, ID-exact) and **Cycles** through the Blender bridge
- Metallic-GGX BRDF, HDRI and direct lights, relighting, ray queries
- Metrics always labelled by ground-truth availability, **before/after diffs**, scene diagnostics

</td>
</tr>
<tr>
<td valign="top">

**Stay in control**

- Transactions, undo/redo, checkpoints, iteration and operation budgets
- **Verify before commit**: an edit that does not improve its metric is rolled back
- Declared **scope and safety**: protected regions, parameter ranges, size caps, approval for destructive tools
- **Stable gaussian IDs**: regions survive deletes, merges and compaction

</td>
<td valign="top">

**Move data**

- PLY / SPLAT / NPZ round trips with a versioned spec — material edits and regions included
- Reads the importer shapes Blender add-ons produce (mesh proxies, point clouds, custom attributes)
- Cycles ↔ raster parity checks over the bundled assets

</td>
</tr>
</table>

---

## Install

```bash
git clone https://github.com/SaltGardenia/GSBlender.git
cd GSBlender

pip install -e .            # numpy only — rasterizer, selection, editing, history
pip install -e ".[render]"  # + Pillow, opencv (PNG / EXR artefacts, turntable video)
pip install -e ".[eval]"    # + scipy (surface graph, connectivity)
pip install -e ".[mcp]"     # + the Model Context Protocol server
pip install -e ".[dev]"     # everything above + pytest
```

`pip install -e ".[gpu]"` adds an optional PyTorch device backend for splat accumulation.

Requires **Python ≥ 3.10**. Blender is optional and only needed for the Cycles bridge and scene reads.

---

## Quick start

```python
from gsblender.agent_interface.python_sdk import GSBlender

sdk = GSBlender(workdir="runs/demo")

sdk.load_asset("data/3DGS/kettle_iter30000.ply", name="kettle")
sdk.focus_object()                                     # frame the object, add a camera
print(sdk.get_gaussian_count())                        # number of splats in the asset
print(sdk.render_rgb()["files"]["rgb"])                # linear EXR + PNG preview
print(sdk.get_view_coverage()["coverage_ratio"])       # fraction of the object seen

# Select what you see: a polygon on the current camera becomes a named region
cam = sdk.session.views.get_camera()
w, h = cam.width, cam.height
poly = [[w * 0.3, h * 0.1], [w * 0.7, h * 0.1], [w * 0.7, h * 0.6], [w * 0.3, h * 0.6]]
sdk.create_region("upper_half", polygon=poly, description="upper half of the body")

# Edit, with a checkpoint to come back to
sdk.create_checkpoint("before_edit")
sdk.set_material(target="region", region_id="upper_half",
                 albedo=[0.70, 0.25, 0.12], roughness=0.15, metallic=0.9)

print(sdk.evaluate_region_quality("upper_half")["plausibility"])   # in range, but heuristic
print(sdk.diagnose_scene()["status"])                  # "error": 14% of normals disagree with
                                                       # their neighbours — a real finding
sdk.repair_surface_orientation(region_id="upper_half")
print(sdk.diagnose_scene()["status"])                  # "ok"; the repair is one undo step
sdk.render_current_scene()                             # before/after images
print(sdk.generate_diagnostic_report()["report_path"]) # a written report under runs/
```

More runnable examples in [`examples/`](examples):

| File | What it shows |
|---|---|
| [`quickstart.py`](examples/quickstart.py) | Load → observe → select from the screen → edit material → render → report |
| [`agent_loop.py`](examples/agent_loop.py) | The agent contract: observe → validate → execute → verify → accept / rollback |
| [`blender_bridge.py`](examples/blender_bridge.py) | Driving the same API from inside Blender |

---

## Inside Blender

GSBlender does not ship a gaussian importer — it attaches to whatever already gets 3DGS into Blender and speaks that importer's data model.

```python
# inside Blender's Python
from gsblender.agent_interface.python_sdk import GSBlender
from gsblender.blender_addon import scene_bridge

sdk = GSBlender(workdir="runs/blender", blender=scene_bridge)

g = scene_bridge.to_gaussian_object(
    scene_bridge.load_gaussians_from_blend(bpy.data.filepath), name="reconstruction")
sdk.session.objects[g.name] = g
sdk.session.active_object = g.name

print(sdk.get_scene_info())        # answered from the real scene
sdk.focus_object()
sdk.render_rgb()                   # Cycles, from the toolkit's own view matrix
```

Headless parity verification — Cycles vs raster from the same pose, over the bundled assets:

```bash
blender -b --python tools/blender/batch_verify.py -- --out runs/batch --size 256 --samples 8
blender -b data/blender/kettle.blend --python tools/blender/verify_gsblender.py -- \
    --ply data/3DGS/kettle_iter30000.ply --out runs/verify
```

<p align="center">
  <img src="doc/src/figures/kettle-turntable.png" width="90%" alt="Turntable of the kettle asset rendered by the toolkit rasterizer">
</p>

Baked textures cannot represent per-gaussian edits without a re-bake, so GSBlender does not pretend they can: edited values are stored on the mesh as override attributes (`mat_override_albedo`, `_roughness`, `_metallic`) — lossless and undoable — and the physical renderer and point-cloud preview read them.

---

## Four transports, one API

Every tool has one implementation and one specification; the transports are projections of it.

| Transport | Entry point | Use it for |
|---|---|---|
| **Python** | `from gsblender.agent_interface.python_sdk import GSBlender` | scripts, notebooks, your own agent loop |
| **MCP** | `gsblender mcp --asset path.ply` (stdio) | Claude Desktop and any MCP client |
| **HTTP / JSON** | `gsblender serve --asset path.ply --port 8765` | remote agents, web UIs |
| **CLI** | `gsblender tools / info / render / turntable` | quick inspection and batch rendering |

```bash
gsblender tools --layer material          # the catalogue, filtered
gsblender info data/3DGS/kettle_iter30000.ply
gsblender render data/3DGS/kettle_iter30000.ply --views 8 --physical
gsblender turntable data/3DGS/kettle_iter30000.ply --frames 48   # MP4 + per-frame EXR
```

HTTP routes are thin: `GET /health`, `GET /tools` (every tool with its signature, required arguments and an example body), `GET /tools/{name}`, `POST /tools/{name}` with a JSON body of keyword arguments, `POST /tools/{name}/dry_run` (classify and judge a call without running it), and an opt-in `POST /python` that stays disabled unless the server was started with `--allow-python`.

A failed call keeps the same envelope and says what kind of failure it was: `404` for an unknown object, region or tool; `400` for a bad argument (with `required_arguments` and an `example`); `403` for a destructive tool without an approval (with a `hint`); `409` for a paused run, a spent budget or nothing to undo.

---

## Tool reference

**291 tools**, grouped in layers and numbered by a plan ID (`SU-01`, `CO-16`, `GS-18`, …) so an agent can cite exactly what it did.

The benchmark-facing layer adds component decomposition with hierarchy, pivots and assembly connections (GB-09..17), named deliverables with a `finish`-style checklist (DL-01..06), scan-artefact classification, repair, completeness assessment, mirror fill and lightening (SC-01..05, GE-22). Light and materials follow: segmenting material regions, reconstructing, verifying and applying a brand spec (MW-01..06). Delivery closes the loop: framed product scenes and rig variants (SC-01/02), platform packages with a validation pass (EX-01/02), named versions with rollback (VR-01..03), and turntable / exploded animations (AN-01..04). A quality audit lists every finding in one vocabulary, and a repair plan executes it and reports what remains (QA-01..03).

| Layer | Prefix | Tools | Scope |
|---|---|--:|---|
| Core & Scene Understanding | `SU` | 16 | Scene, attributes, statistics, SH, normals |
| Perception | `CO` | 25 | Cameras, trajectories, coverage, AOVs, pixel queries |
| Selection & Regions | `GS` | 26 | Rule / screen / text selection, region algebra, lineage |
| Material Editing | `ME` | 35 | PBR material read, constrain, smooth, estimate, rebuild, SH → base colour |
| Geometry Editing | `GE` | 21 | Transform, delete, densify, prune, normals, 2DGS frames |
| Physical Rendering | `PR` | 29 | BRDF, environment, relighting, IRGS, ray queries |
| Evaluation | `EV` | 23 | Image / material metrics, plausibility, diagnostics |
| History & Control | `HC` | 19 | Transactions, undo, checkpoints (restore is undoable), budgets |
| Grounding, identity, surface, safety, diff, interop | — | 68 | Text / point / pixel grounding, stable IDs, surface graph, action safety, asset diff |

The full generated catalogue — signatures, parameters, return shapes — lives in [`doc/tools.json`](doc/tools.json) and on the [documentation site](https://saltgardenia.github.io/GSBlender/).

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  transports    python_sdk · mcp_server · http_api · cli          │
├──────────────────────────────────────────────────────────────────┤
│  agent layers  perception · selection · material · geometry      │
│                rendering · evaluation · grounding · surface      │
│                identity · safety · diff · interop · joint        │
├──────────────────────────────────────────────────────────────────┤
│  core          Session · GaussianObject · history / control      │
│                math · selection_util · pointcloud · gpu backend  │
├──────────────────────────────────────────────────────────────────┤
│  backends      software rasterizer (NumPy, optional torch)       │
│                Blender scene_bridge (Cycles, scene reads)        │
└──────────────────────────────────────────────────────────────────┘
```

A few ideas worth knowing before reading code:

- **One session, many subsystems.** `Session` owns the objects, regions, cameras, environment, history and render services. Every tool is a method that asks the session for data and keeps no state of its own.
- **Regions are the unit of intent.** A region is a boolean mask with a kind (`material` / `component`), a hierarchy and metadata, resolved from indices, a 3D point, a pixel, a 2D box, a polygon or a text description.
- **Edits are transactions.** `_edit()` snapshots the affected fields, mutates, and commits a record holding both the *before* and *after* slices, plus a render / metric pair for verification.
- **Stable IDs outlive rows.** Structural edits reorder gaussians; IDs do not, so a named handle still names the same surface after a delete, a merge or a compaction.
- **Two renderers, one frame.** The rasterizer and the Cycles bridge consume the same camera matrices and conventions (Blender basis: +X right, +Y up, −Z forward; row-major images with row 0 at the top). That is what makes an image difference attributable to lighting or material rather than to the pipeline.

The long-form architecture, concepts and per-layer references live in [`doc/`](doc/).

---

## Development

```bash
# test suite — fixtures are procedural; tests that need data/ skip when it is absent
python -m pytest tests

# documentation site (Vite + React)
cd doc && npm install && npm run dev
```

Conventions:

- Branches: `main` ← `dev` ← topic branches. PRs target `dev` and their **titles must be Conventional Commits** (`feat:`, `fix:`, `chore:` …) — the release workflow derives the version from them.
- Commits are small and grouped by concern; a bug fix ships with a regression test in [`tests/test_regressions.py`](tests/test_regressions.py).
- Assets under `data/` are real reconstructions used for verification; tests must not require them.

---

## Known limits

| Limit | Effect | What we do |
|---|---|---|
| PLY has no PBR channels | material starts from SH DC | sources recorded; estimate / reconstruct tools |
| Baked textures exceed 1.0 | some highlights clip | values are clipped on import |
| Flat 2DGS disks | slivers tear in a pure covariance raster | resolution-aware isotropic surfels by default |
| Lazy-vertex meshes ≠ unique samples | write-back needs vertex-aligned tables | the bridge validates lengths and refuses mismatches |
| Compressed EXR outside Blender | ZIP / PIZ / DWAA files cannot be decoded | raise explicitly; inside Blender the reference loader is used |

---

## Acknowledgements

The rendering and evaluation layers follow the conventions of 3D Gaussian Splatting and 2D Gaussian Splatting. Cycles parity and scene reads use Blender's Python API. The documentation site is built with Vite and React.

## License

[MIT](LICENSE) © 2026 Yaze Li
