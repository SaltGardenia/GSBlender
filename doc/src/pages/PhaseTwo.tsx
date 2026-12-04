import { tools } from '../lib/catalog'
import { usePageHeadings } from '../lib/headings'
import type { PageProps } from '../lib/headings'
import { Code } from '../components/Code'
import { H2, Note, ToolRow } from '../components/doc'
import { useI18n } from '../i18n'

/** The plan-2 layers, in reading order, with the story each one tells. */
const CHAPTERS = [
  {
    key: 'identity',
    title: 'Identity tracking',
    lead: 'Row indices are not identities. Every edit renumbers them, so the toolkit keeps a stable id and a lineage table per gaussian.',
    tools: 'get_gaussian_identity · track_gaussian_lineage · match_gaussians · track_region_lineage · resolve_stale_selection · get_identity_confidence',
    figure: { src: '/p2-identity-lineage.png', caption: 'A region across an edit, a deletion and a compaction: the row order changes, the ids do not (3000 of 3000 kept).' },
    body: [
      'Deletion, compaction, duplication and merges all update the id table, so a region drawn before an optimisation still names the same surface afterwards.',
      'When a selection is stale, resolve_stale_selection finds the live gaussian at the remembered position instead of silently selecting shifted rows.',
    ],
    code: `sdk.create_region("handle", indices=[6200, 6201, 6202])
sdk.track_region_lineage("handle", snapshot=True)   # remember it
sdk.delete_gaussians(...); sdk.compact()
sdk.track_region_lineage("handle")                   # survived / died / born`,
  },
  {
    key: 'surface',
    title: 'Surface relationship graph',
    lead: 'Two gaussians can be millimetres apart and still belong to opposite sides of a handle. Edges here test the tangent plane, facing normals and local spacing.',
    tools: 'build_surface_graph · get_surface_neighbors · get_surface_connectivity · detect_surface_components · detect_material_boundaries · trace_surface_path · get_surface_geodesic_distance · detect_surface_gaps',
    figure: { src: '/p2-surface-graph.png', caption: 'Close-up: the 6 nearest gaussians in space include 6 across the gap (red); the 6 surface neighbours (green) stay on the same sheet, and the geodesic distance confirms it.' },
    body: [
      'Normals are fitted from the geometry (local PCA, oriented away from the centre) so flat or identical splat orientations in a reconstruction do not collapse the graph.',
      'Paths, geodesic distances, components and gap detection all run on the same graph, which makes them consistent with each other.',
    ],
    code: `sdk.build_surface_graph()
sdk.detect_surface_components()        # parts, not specks
sdk.trace_surface_path(0, 12000)       # stays on one surface
sdk.detect_surface_gaps()              # holes report as sparse nodes`,
  },
  {
    key: 'diff',
    title: 'Asset diff',
    lead: 'An edit succeeded is not the same as an edit did what you meant. The diff tools compare two objects, checkpoints or files.',
    tools: 'diff_gaussian_attributes · diff_geometry · diff_region_structure · diff_material_parameters · diff_rendering · compare_asset_versions · generate_asset_change_report',
    figure: { src: '/p2-asset-diff.png', caption: 'Changing metallic and roughness on one band: the two changed panels and the pixels that moved, with nothing else touched.' },
    body: [
      'Gaussians are matched by stable id first and by position second, so versions written by another tool still line up.',
      'The material diff reports how many gaussians changed outside the region you meant to edit — the leak an agent usually misses.',
    ],
    code: `sdk.create_checkpoint("before")
sdk.set_material(region_id="handle", metallic=0.95, roughness=0.15)
sdk.diff_material_parameters("before")["regions"][0]["outside_region_changes"]  # {"total": 1500, "outside": 0}
sdk.generate_asset_change_report("before")`,
  },
  {
    key: 'safety',
    title: 'Action safety',
    lead: 'The dangerous failure is an action that succeeds on the wrong gaussians. Every tool is classified, previewed and re-checked.',
    tools: 'preview_action · estimate_action_impact · validate_action_scope · set_protected_regions · set_operation_constraints · request_action_approval · verify_postconditions',
    figure: { src: '/p2-action-safety.png', caption: 'The declared scope in blue; after the edit only that scope changed, while a whole-asset edit was refused by the size cap.' },
    body: [
      'Tools are read-only, reversible, destructive or external. Destructive tools need a one-shot approval token; parameter ranges, protected regions and size caps are enforced as soon as they are declared.',
      'Post-conditions re-check the committed state: undo must be possible and protected regions must not appear in what the action wrote.',
    ],
    code: `sdk.set_protected_regions(["shell"])
sdk.set_operation_constraints(param_ranges={"metallic": [0, 0.9]})
token = sdk.request_action_approval("delete_gaussians", {"indices": [0, 1]}, approve=True)["token"]
sdk.execute_action("delete_gaussians", {"indices": [0, 1]}, approval=token)
sdk.verify_postconditions("delete_gaussians")`,
  },
  {
    key: 'active',
    title: 'Active perception',
    lead: 'A turntable asks “what does it look like from here”. Active perception asks “which direction would teach me the most”.',
    tools: 'get_observation_uncertainty · find_unobserved_regions · estimate_view_information_gain · suggest_next_best_view · capture_targeted_view · verify_region_visibility · plan_observation_sequence',
    figure: { src: '/p2-active-perception.png', caption: 'One view observes about a fifth of the surface; the suggested next view raises it to 22% at a lower uncertainty.' },
    body: [
      'Uncertainty combines material (seen from one direction only), geometry (unseen or once-seen) and lighting (a highlight needs a second view).',
      'A view is “observed” when a gaussian owns a pixel, not merely when its footprint reaches the frame — back faces of a dense surface reach every pixel.',
    ],
    code: `sdk.capture_targeted_view(camera_id=cam.name)
sdk.get_observation_uncertainty()["combined"]
sdk.suggest_next_best_view(candidates=32)["best"]
sdk.plan_observation_sequence(views=6)`,
  },
  {
    key: 'grounding',
    title: 'Multimodal grounding',
    lead: 'Text, an image, a point, a pixel, a box — every description ends in the same region, and a part keeps its name across mentions.',
    tools: 'ground_text_to_region · ground_image_to_region · ground_point_to_gaussian · ground_pixel_to_gaussian · ground_bbox_to_region · ground_multimodal_query · resolve_ambiguous_region · register_region_alias',
    figure: { src: '/p2-grounding.png', caption: 'The same asset, grounded by a 3D point (surface-grown patch), a pixel and a 2D box on the camera.' },
    body: [
      'Named parts resolve to their region by name or alias; property words (metallic, matte, bright, red) are measured on the asset.',
      'Model-backed grounding (SAM-style text prompters, reference-image matchers) plugs in through an embedder when the toolkit cannot measure the description itself.',
    ],
    code: `sdk.register_region_alias("handle", "the gold handle")
sdk.ground_text_to_region("the gold handle")     # the same region, method "alias"
sdk.ground_point_to_gaussian([0.1, -0.2, 0.3])   # surface-grown patch
sdk.ground_multimodal_query(text="handle", point=[0.1, -0.2, 0.3], combine="difference")`,
  },
  {
    key: 'joint',
    title: 'Joint diagnosis',
    lead: 'A symptom has several causes. Every candidate comes with evidence, a confidence and the experiment that would settle it.',
    tools: 'diagnose_material_geometry_coupling · diagnose_lighting_material_ambiguity · diagnose_brdf_inconsistency · diagnose_normal_material_conflict · rank_possible_error_sources · recommend_diagnostic_experiment',
    figure: { src: '/p2-brdf-states.png', caption: 'Four BRDF states of one surface: the highlight moves with the light, widens with roughness and shrinks on a dielectric. Each difference is what the diagnosis measures.' },
    body: [
      'A cause only reaches high confidence when a measurement isolates it; otherwise the confidence stays low and the recommendation says which experiment separates it from the alternative.',
      'The highlight checks render the region under two environments: a highlight that does not move with the light is not a highlight.',
    ],
    code: `sdk.rank_possible_error_sources("the metal has no highlight", region_id="handle")
sdk.recommend_diagnostic_experiment("the metal has no highlight", region_id="handle")["experiment"]`,
  },
  {
    key: 'material_graph',
    title: 'Material graph and IR',
    lead: 'Blender materials are node trees; the rasteriser and IRGS want eight numbers. The material IR sits between them, with explicit adapters.',
    tools: 'get_material_node_tree · create_material_node · connect_material_nodes · modify_shader_parameter · replace_shader_node · create_procedural_material · bake_material_to_gaussians · validate_material_graph',
    body: [
      'Graphs are validated (missing output link, cycles, unsupported nodes) before they are applied, and baked into per-gaussian albedo / roughness / metallic for the gaussian adapters.',
      'When Blender is available the same graph is written to a real material; otherwise the IR records exactly what would have been created.',
    ],
    code: `made = sdk.create_procedural_material("metal")
sdk.validate_material_graph(graph_id=made["graph"])
sdk.bake_material_to_gaussians(graph_id=made["graph"], region_id="handle")`,
  },
  {
    key: 'interop',
    title: 'Interoperability',
    lead: 'One asset description, versioned, written next to the data: representation, units, frame, SH degree, norms, material space, ids and regions.',
    tools: 'import_gaussian_asset · export_gaussian_asset · convert_gaussian_representation · export_material_metadata · export_region_annotations · validate_asset_compatibility · describe_asset_file · get_asset_spec',
    figure: { src: '/p2-interop.png', caption: 'The imported reconstruction, the same asset after an edit, and the asset after export to PLY and re-import.' },
    body: [
      'PLY, NPZ and the compact SPLAT record are read and written; 3DGS and 2DGS convert by flattening or restoring the thinnest axis, and the spec records which convention is in use.',
      'A consumer states what it needs (representation, SH degree, normal convention) and validate_asset_compatibility answers from the spec instead of guessing.',
    ],
    code: `sdk.export_gaussian_asset("kettle.splat", format="splat")      # + kettle.spec.json
sdk.validate_asset_compatibility(required={"representation": "2DGS"})
sdk.convert_gaussian_representation("2DGS")`,
  },
]

export function PhaseTwoPage({ onHeadings }: PageProps) {
  const { t } = useI18n()

  usePageHeadings(
    CHAPTERS.map((c) => ({ id: c.key, text: t(c.title) })),
    onHeadings,
  )

  return (
    <>
      <header className="page-head">
        <span className="eyebrow">{t('Developer documentation')} · 02</span>
        <h1 className="display">{t('Reliable reasoning over 3DGS assets')}</h1>
        <p className="lede">
          {t(
            'The first phase taught the toolkit to operate a 3DGS asset. This phase makes it able to understand, reason about, modify and verify one: stable identities, surface relationships, version diffs, safety, active observation, grounding, joint diagnosis, material graphs and portable assets.',
          )}
        </p>
        <div className="layer-strip">
          <span className="pill">
            <b>9</b>
            {t('chapters')}
          </span>
          <span className="pill">
            <b>65</b>
            {t('tools')}
          </span>
        </div>
      </header>

      <Note kind="note" title={t('Every tool is verified on real assets.')}>
        {t(
          'tools/blender/verify_phase2_identity_surface.py runs all of these tools inside Blender on the reconstructions in data/ and fails the run when an invariant breaks, for example an id changing after compaction or a path leaving its surface.',
        )}
      </Note>

      {CHAPTERS.map((c) => {
        const list = tools.filter((tool) => tool.layer === (c.key as never))
        return (
          <section key={c.key} data-hue={layerHue(c.key)}>
            <H2 id={c.key}>{t(c.title)}</H2>
            <p>{t(c.lead)}</p>
            {c.body.map((line) => (
              <p key={line}>{t(line)}</p>
            ))}
            <Code code={c.code} />
            {c.figure && (
              <figure>
                <img className="doc-figure" src={c.figure.src} alt={t(c.figure.caption)} loading="lazy" />
                <figcaption className="figure-caption">{t(c.figure.caption)}</figcaption>
              </figure>
            )}
            <p className="faint mono" aria-label={t('Tools in this chapter')}>{c.tools}</p>
            {list.map((tool) => (
              <ToolRow key={tool.name} tool={tool} />
            ))}
          </section>
        )
      })}
    </>
  )
}

function layerHue(key: string): number {
  return (
    {
      identity: 212,
      surface: 196,
      diff: 330,
      safety: 14,
      active: 36,
      grounding: 158,
      joint: 240,
      material_graph: 300,
      interop: 268,
    }[key] ?? 268
  )
}
