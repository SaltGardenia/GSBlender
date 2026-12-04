import { Note, Table, H2, H3, Anchor } from '../components/doc'
import { to } from '../lib/router'
import { usePageHeadings } from '../lib/headings'
import type { PageProps } from '../lib/headings'
import { LAYERS, totalTools } from '../lib/catalog'
import { useI18n } from '../i18n'

export function Architecture({ onHeadings }: PageProps) {
  const { t } = useI18n()
  usePageHeadings(
    [
      { id: 'layers', text: t('Layers') },
      { id: 'session', text: t('A session is the only stateful thing') },
      { id: 'render-paths', text: t('Two image spaces') },
      { id: 'protocol', text: t('The return protocol') },
      { id: 'transactions', text: t('Edits are transactions') },
      { id: 'execute-verify', text: t('execute → verify → commit / roll back') },
      { id: 'finding-things', text: t('Finding things') },
      { id: 'next', text: t('Where each layer ends') },
    ],
    onHeadings,
  )

  return (
    <>
      <header className="page-head">
        <span className="eyebrow">{t('Architecture')}</span>
        <h1 className="display">{t('One session, two render paths, three verdicts.')}</h1>
        <p className="lede">
          {t(
            'Four layers and a strict protocol. Knowing these three ideas is enough to predict what any tool in this library will do.',
          )}
        </p>
      </header>

      <H2 id="layers">{t('Layers')}</H2>
      <Table
        head={[t('Layer'), t('Package'), t('Owns'), t('Chapters')]}
        rows={[
          [t('Core'), <code className="inline">gsblender.core</code>, t('data model, PLY IO, scene reads, spatial search'), <Anchor to="/core">SU</Anchor>],
          [t('Perception'), <code className="inline">gsblender.perception</code>, t('cameras, view generation, rasteriser, AOV + ID maps'), <Anchor to="/perception">CO</Anchor>],
          [t('Selection'), <code className="inline">gsblender.selection</code>, t('rule / visual selection, material regions'), <Anchor to="/selection">GS</Anchor>],
          [t('Edit'), <code className="inline">gsblender.material · geometry</code>, t('PBR material, geometry and 2DGS disk frames'), 'ME · GE'],
          [t('Rendering'), <code className="inline">gsblender.renderer</code>, t('BRDF adapters, environment, physical pipeline'), <Anchor to="/rendering">PR</Anchor>],
          [t('Evaluation'), <code className="inline">gsblender.evaluation</code>, t('metrics, diagnostics, reports'), <Anchor to="/evaluation">EV</Anchor>],
          [t('History'), <code className="inline">gsblender.history</code>, t('action log, transactions, checkpoints, budgets'), <Anchor to="/history">HC</Anchor>],
          [t('Agent API'), <code className="inline">gsblender.agent_interface</code>, t('Python SDK, MCP, HTTP, CLI, Blender bridge'), '10.x'],
        ]}
      />

      <H2 id="session">{t('A session is the only stateful thing')}</H2>
      <p>
        {t(
          'Every transport wraps exactly one Session: the loaded gaussian objects, cameras, regions, the action log and the renderer backends. Mutations bump state_version, which every response carries — that is how an agent knows whether its view of the world is still valid.',
        )}
      </p>
      <p>
        {t(
          'SessionConfig is small on purpose: renderer mode, default resolution and FOV, a frame-cache budget, and the optional Blender connection.',
        )}
      </p>

      <H2 id="render-paths">{t('Two image spaces')}</H2>
      <p>
        {t(
          'Blender’s viewport and a physically shaded preview are different pictures. GSBlender keeps them apart instead of pretending they agree:',
        )}
      </p>
      <Table
        head={[t('Path'), t('What it is'), t('Used for')]}
        rows={[
          [t('View space (raster)'), t('splat rasteriser: SH colour + alpha, depth, ID maps'), t('selection, coverage, ID ↔ pixel mapping')],
          [t('Physical (IRGS-style)'), t('G-buffer + Metallic-GGX BRDF + environment + direct lights'), t('material checks, relighting, specular / diffuse AOVs')],
          [t('Cycles (Blender bridge)'), t('the reconstruction scene rendered by Cycles'), t('human review, parity checks on geometry and ID maps')],
        ]}
      />
      <Note kind="note" title={t('Why it matters.')}>
        {t(
          'Geometry and camera conventions are shared by all three, so silhouettes and ID maps agree. Lighting does not, so image differences are never attributed to material changes unless the evaluation tool says which path produced each image.',
        )}
      </Note>

      <H2 id="protocol">{t('The return protocol')}</H2>
      <p>
        {t(
          'Every response is a plain JSON-safe dict. Three verdicts are reported separately, because “the call succeeded” is not “the edit looks right”:',
        )}
      </p>
      <Table
        head={[t('Field'), t('Means'), t('Who sets it')]}
        rows={[
          [<code className="inline">success</code>, t('the operation ran without error'), t('infrastructure')],
          [<code className="inline">verified</code>, t('the outcome passed the checks that ran (null when none ran)'), t('verification function')],
          [<code className="inline">accepted</code>, t('the change is committed to state'), t('transaction')],
          [<code className="inline">state_version</code>, t('monotonic counter of committed state'), t('session')],
          [<code className="inline">artifacts</code>, t('files the tool produced, with paths'), t('tool')],
        ]}
      />

      <H2 id="transactions">{t('Edits are transactions')}</H2>
      <p>
        {t(
          'Every mutating tool snapshots only the fields it touches, applies the change, and commits through the action log. Undo restores the snapshot — it never re-runs the action, so a random operation is undone exactly.',
        )}
      </p>
      <H3 id="execute-verify">{t('execute → verify → commit / roll back')}</H3>
      <p>
        {t(
          'execute_action() wraps that cycle: run a tool with a verification callback; a failed check rolls the change back and returns accepted: false.',
        )}
      </p>

      <H2 id="finding-things">{t('Finding things')}</H2>
      <p>{t('Four packages are used everywhere; they are worth a skim before writing an agent loop:')}</p>
      <ul>
        <li>
          <code className="inline">core/gaussian.GaussianObject</code>
          {t('— the raw arrays plus typed accessors (.albedo, .material, .bounds()).')}
        </li>
        <li>
          <code className="inline">core/results.ToolResult</code>
          {t('— the envelope above and the error types.')}
        </li>
        <li>
          <code className="inline">perception/render_service</code>
          {t('— the bounded frame cache. Lower frame_cache on memory-tight machines.')}
        </li>
        <li>
          <code className="inline">selection/regions.RegionSet</code>
          {t('— the two label spaces (component / material) and their confidence.')}
        </li>
      </ul>

      <H2 id="next">{t('Where each layer ends')}</H2>
      <p>
        {t('The remaining {n} chapters follow the plan ID ranges in order, then the', { n: LAYERS.length })}{' '}
        <a className="link" {...to('/tools')}>
          {t('tool reference')}
        </a>{' '}
        {t('lists all {n} tools alphabetically by layer and group.', { n: totalTools })}
      </p>
    </>
  )
}
