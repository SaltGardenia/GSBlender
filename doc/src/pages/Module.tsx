import { useMemo, useState } from 'react'
import { groupsOf, toolsOfLayer } from '../lib/catalog'
import type { LayerMeta, ToolDoc } from '../types'
import { usePageHeadings } from '../lib/headings'
import type { PageProps } from '../lib/headings'
import { Code } from '../components/Code'
import { H2, Note, Table, ToolRow, groupLabel } from '../components/doc'
import { chapterOf, planRange } from './common'
import { useI18n, type Translate } from '../i18n'

interface ModuleProps extends PageProps {
  layer: LayerMeta
}

/**
 * Prose for each chapter, as a function of the translator so the copy follows
 * the language switch. Tool lists are generated from the catalogue.
 */
const PROSE: Record<string, (t: Translate) => React.ReactNode> = {
  core: (t) => (
    <>
      <p>
        {t(
          'The entry point for an agent: what is in the scene, what the gaussians carry, and which attributes can be written. get_object_info() returns the scene description — counts, ranges, SH degree, material sources — not raw PLY rows.',
        )}
      </p>
      <Code
        code={`info = sdk.get_object_info()
# {"representation": "3DGS", "gaussian_count": 337999, "attributes": [...],
#  "material_status": "partially_reconstructed", "sh_degree": 3, ...}

sdk.get_gaussian_statistics()   # position / scale / opacity / material percentiles
sdk.get_gaussian_distribution()  # PCA axes + occupancy histograms`}
      />
      <Note kind="note" title={t('Where material comes from.')}>
        {t(
          'A PLY carries geometry and SH, not PBR values. get_gaussian_material() reports the source of every parameter (initial_sh_dc, heuristic, estimated, edited) instead of implying a reconstruction that did not happen.',
        )}
      </Note>
    </>
  ),
  perception: (t) => (
    <>
      <p>
        {t(
          'Cameras are first-class: get_camera_info() returns intrinsics and extrinsics, and the same pose drives the rasteriser, the physical renderer and the Cycles bridge. View generation covers rings, turntables with elevation, sphere sampling and adaptive sampling of what is still unobserved.',
        )}
      </p>
      <img
        className="doc-figure"
        src="/kettle-views.png"
        alt="Two views of a kettle: SH colour and a random-coloured integer Gaussian ID map"
        loading="lazy"
      />
      <p className="figure-caption">
        {t(
          'Left: SH colour from the rasteriser. Right: the integer Gaussian-ID map — every pixel names the gaussian that owns it, which is what makes screen selections exact.',
        )}
      </p>
      <Code
        code={`sdk.generate_turntable_video(num_frames=200, elevation_range=(-30, 30), resolution=(1024, 1024))
sdk.get_view_coverage()           # surface observed from the stored camera set
sdk.select_by_screen_mask(mask, cameras=turntable)   # multi-view voting`}
      />
    </>
  ),
  selection: (t) => (
    <p>
      {t(
        'Rule-based selection (position, bounds, normal, opacity, scale, visibility) and visual selection (polygon, brush, mask, region id) share one mask; regions are the durable form. Two label spaces are kept apart on purpose: component regions (parts) and material regions (surface zones) — a part can hold several material zones and a material can span parts.',
      )}
    </p>
  ),
  material: (t) => (
    <>
      <p>
        {t(
          'Material is read, constrained, smoothed, estimated and reconstructed. Set it on one gaussian, a set, or a region; smoothing weights distance by normal agreement and region label so a handle is never averaged into the shell behind it.',
        )}
      </p>
      <img
        className="doc-figure"
        src="/material-maps.png"
        alt="Albedo, roughness and metallic maps of the same teapot from identical camera pose"
        loading="lazy"
      />
      <p className="figure-caption">
        {t(
          'Albedo, roughness and metallic for one pose. These are per-gaussian parameters splatted through the same geometry, so they line up with the RGB view pixel for pixel.',
        )}
      </p>
      <Code
        code={`sdk.set_material(region_id="handle", metallic=0.9, roughness=0.25)
sdk.set_roughness(0.55, region_id="shell", scale=1.3)   # relative to the map
sdk.smooth_material(region_id="shell", iterations=2, max_angle_deg=60)
sdk.reconstruct_region_material("handle")               # fills unobserved gaussians`}
      />
    </>
  ),
  geometry: (t) => (
    <>
      <p>
        {t(
          'Geometry editing stays local: move/rotate/scale, region transforms, deletion, duplication and repair. For 2DGS the disk normal and tangent frame are explicit, and normal estimates can be refitted and repaired.',
        )}
      </p>
      <Note kind="warn" title={t('2DGS disks.')}>
        {t(
          'Residual 2DGS splats are extremely flat; the rasteriser treats visible splats as resolution-aware isotropic surfels by default so surfaces stay closed.',
        )}
      </Note>
    </>
  ),
  rendering: (t) => (
    <>
      <p>
        {t(
          'The physical path is an adapter, not a shader graph: a Metallic-GGX BRDF plus environment lighting produces direct / indirect / diffuse / specular components, and the result is what the relighting metrics run on.',
        )}
      </p>
      <img
        className="doc-figure"
        src="/render-paths.png"
        alt="Teapot under studio light, specular-only pass, outdoor light, indoor light"
        loading="lazy"
      />
      <p className="figure-caption">
        {t(
          'One pose, four renders: studio (full), specular component only, outdoor, indoor. Same geometry, different light — which is why relighting results are reported separately.',
        )}
      </p>
      <Code
        code={`sdk.create_test_lighting("studio")
sdk.render_current_scene()
sdk.render_specular()             # specular component only
sdk.render_novel_lighting(preset="outdoor")
sdk.initialize_irgs(); sdk.trace_gaussian_rays()`}
      />
    </>
  ),
  evaluation: (t) => (
    <>
      <p>
        {t(
          'Three metric families, never mixed: appearance (fit to a reference image), material accuracy (needs material GT), and physical consistency (cross-view and relighting behaviour). diagnose_scene() turns them into issues with severity and suggested actions.',
        )}
      </p>
      <Code
        code={`sdk.evaluate_albedo(region_id="handle")
# {"family": "appearance_consistency", "has_ground_truth": false, "warning": "..."}

sdk.diagnose_scene()["issues"]
# [{"region": "handle", "issue": "normal_inconsistency", "severity": "high", ...}]`}
      />
    </>
  ),
  history: (t) => (
    <>
      <p>
        {t(
          'Every mutation is recorded with before/after snapshots of the touched fields, plus the render and metrics if the caller supplied them. Undo is exact; rollback replays history to an iteration; checkpoints capture whole-object state and regions.',
        )}
      </p>
      <Code
        code={`sdk.create_checkpoint("before")
sdk.set_metallic(0.95, region_id="handle")
sdk.undo_action()                 # exact restore
sdk.compare_checkpoints("before", "after")
sdk.set_operation_budget(50); sdk.set_iteration_limit(5)`}
      />
    </>
  ),
}

export function ModulePage({ layer, onHeadings }: ModuleProps) {
  const { t } = useI18n()
  const tools = toolsOfLayer(layer.key)
  const [query, setQuery] = useState('')
  const groups = useMemo(() => groupsOf(tools), [tools])

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return groups
    return groups
      .map((g) => ({
        group: g.group,
        tools: g.tools.filter(
          (tool) =>
            tool.name.toLowerCase().includes(q) ||
            tool.id.toLowerCase().includes(q) ||
            tool.description.toLowerCase().includes(q) ||
            t(tool.description).toLowerCase().includes(q),
        ),
      }))
      .filter((g) => g.tools.length > 0)
  }, [groups, query, t])

  usePageHeadings(
    [
      { id: 'overview', text: t('What this module does') },
      { id: 'tools', text: t('Tools') },
      { id: 'rules', text: t('Module conventions') },
    ],
    onHeadings,
  )

  const Prose = PROSE[layer.key]

  return (
    <>
      <header
        className="page-head"
        data-hue=""
        style={{ ['--hue' as string]: layer.hue } as React.CSSProperties}
      >
        <span className="eyebrow">
          {layer.plan} · {planRange(layer, tools)}
        </span>
        <h1 className="display">{t(layer.title)}</h1>
        <p className="lede">{t(layer.subtitle)}</p>
        <div className="layer-strip">
          <span className="pill">
            <b>{tools.length}</b>
            {t('tools')}
          </span>
          <span className="pill">
            <b>{groups.length}</b>
            {t('groups')}
          </span>
          <span className="pill">
            <b>{chapterOf(layer)}</b>
            {t('chapter')}
          </span>
        </div>
      </header>

      <H2 id="overview">{t('What this module does')}</H2>
      {Prose ? Prose(t) : null}

      <H2 id="tools">{t('Tools')}</H2>
      <div className="tools-toolbar">
        <input
          className="filter"
          placeholder={t('Filter {n} tools…', { n: tools.length })}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label={t('Filter tools')}
        />
      </div>
      {matches.length === 0 ? (
        <p className="faint">{t('No tool matches “{q}”.', { q: query })}</p>
      ) : (
        matches.map((g) => (
          <section key={g.group} aria-label={t(groupLabel(g.group))}>
            <div className="group-title">
              {t(groupLabel(g.group))}
              <span>{g.tools.length}</span>
            </div>
            {g.tools.map((tool: ToolDoc) => (
              <ToolRow key={tool.name} tool={tool} />
            ))}
          </section>
        ))
      )}

      <H2 id="rules">{t('Module conventions')}</H2>
      <Table
        head={[t('Convention'), t('What it means here')]}
        rows={[
          [t('Every argument is a keyword'), t('tools accept object_id, region_id or indices; omitting all three uses the current selection')],
          [t('Results are JSON-safe dicts'), t('numpy arrays are stringified only when large; numbers are floats')],
          [t('Mutations return action ids'), t('pass them to get_operation_detail() or undo_action()')],
          [t('Errors are typed'), <code className="inline">{t('TargetNotFound · ValidationError · OutOfBudget')}</code>],
        ]}
      />
    </>
  )
}
