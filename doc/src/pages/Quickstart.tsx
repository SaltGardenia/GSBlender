import { Code } from '../components/Code'
import { usePageHeadings } from '../lib/headings'
import type { PageProps } from '../lib/headings'
import { to } from '../lib/router'
import { useI18n } from '../i18n'

export function Quickstart({ onHeadings }: PageProps) {
  const { t } = useI18n()
  usePageHeadings(
    [
      { id: 'install', text: t('Install') },
      { id: 'load', text: t('Load and look') },
      { id: 'observe', text: t('Observe like an agent') },
      { id: 'edit', text: t('Select, name, edit') },
      { id: 'check', text: t('Check, undo, report') },
      { id: 'transports', text: t('The other three transports') },
      { id: 'next', text: t('Where to go next') },
    ],
    onHeadings,
  )

  return (
    <>
      <header className="page-head">
        <span className="eyebrow">{t('Quick start')}</span>
        <h1 className="display">{t('From a PLY to a verified material edit.')}</h1>
        <p className="lede">
          {t(
            'Five minutes, no Blender required. Install the toolkit, load a reconstruction, observe and edit a region, then ask the toolkit whether the result still holds together.',
          )}
        </p>
      </header>

      <h2 id="install" data-heading="2">
        {t('Install')}
      </h2>
      <Code
        lang="bash"
        code={`pip install -e .            # numpy only
pip install -e ".[dev]"      # + pytest, scipy, Pillow, mcp
gsblender tools --layer material   # list the 34 material tools`}
      />
      <p className="muted">
        {t('The package exposes a console script (')}
        <code className="inline">gsblender</code>
        {t(') and')}
        <code className="inline">python -m gsblender</code>
        {t('.')}
      </p>

      <h2 id="load" data-heading="2">
        {t('Load and look')}
      </h2>
      <Code
        code={`from gsblender.agent_interface.python_sdk import GSBlender

sdk = GSBlender(workdir="runs/demo")
sdk.load_asset("data/3DGS/kettle_iter30000.ply", name="kettle")
sdk.focus_object()
print(sdk.render_rgb()["files"])     # RGB + EXR under runs/demo/<session>/views`}
      />
      <p>
        <code className="inline">focus_object()</code>{' '}
        {t(
          'frames the whole object; the session keeps the camera so every later render uses the same pose until you move it.',
        )}
      </p>

      <h2 id="observe" data-heading="2">
        {t('Observe like an agent')}
      </h2>
      <Code
        code={`print(sdk.get_view_coverage()["coverage_ratio"])   # how much surface is seen
sdk.render_gaussian_id()                            # integer ID map
hit = sdk.inspect_pixel(256, 128)                   # pixel -> gaussian
sdk.adaptive_view_sampling(max_views=12)            # fill the unseen parts`}
      />
      <p>
        {t(
          'The ID map is integer-valued, not an RGB encoding: gaussian indices up to millions stay exact, which is what makes region edits reliable.',
        )}
      </p>

      <h2 id="edit" data-heading="2">
        {t('Select, name, edit')}
      </h2>
      <Code
        code={`cam = sdk.session.views.get_camera()
h, w = cam.height, cam.width
polygon = [[w * 0.3, h * 0.1], [w * 0.7, h * 0.1], [w * 0.7, h * 0.6], [w * 0.3, h * 0.6]]
sdk.create_region("upper", polygon=polygon, description="upper half")

sdk.set_material(target="region", region_id="upper",
                 albedo=[0.7, 0.25, 0.12], roughness=0.2, metallic=0.85)`}
      />
      <p>
        {t(
          'A screen polygon becomes a 3D set through the Gaussian ID map and (optionally) multi-view voting, so a single view cannot leak background gaussians into the selection.',
        )}
      </p>

      <h2 id="check" data-heading="2">
        {t('Check, undo, report')}
      </h2>
      <Code
        code={`sdk.create_checkpoint("after_edit")
print(sdk.evaluate_region_quality("upper")["plausibility"])
print(sdk.diagnose_scene()["status"])          # ok / warning / error + actions
sdk.undo_action()                                # exact, not re-executed
print(sdk.generate_diagnostic_report()["report_path"])`}
      />

      <h2 id="transports" data-heading="2">
        {t('The other three transports')}
      </h2>
      <p>{t('Every call above is also a tool in the MCP server, the HTTP API and the CLI:')}</p>
      <Code
        lang="bash"
        code={`gsblender render path.ply --views 8 --physical
gsblender mcp --asset path.ply            # stdio MCP server
gsblender serve --asset path.ply --port 8765`}
      />
      <Code
        lang="bash"
        title={t('HTTP: same names, same arguments')}
        code={`curl -X POST localhost:8765/tools/get_gaussian_count -d '{}'
curl -X POST localhost:8765/tools/set_roughness -d '{"roughness": 0.3, "region_id": "upper"}'`}
      />

      <h2 id="next" data-heading="2">
        {t('Where to go next')}
      </h2>
      <ul>
        <li>
          <a className="link" {...to('/architecture')}>
            {t('Architecture')}
          </a>{' '}
          {t('— sessions, the two render paths and the return protocol.')}
        </li>
        <li>
          <a className="link" {...to('/material')}>
            {t('Material Editing')}
          </a>{' '}
          {t('— smoothing that respects seams, reconstructions and confidence.')}
        </li>
        <li>
          <a className="link" {...to('/blender')}>
            {t('Blender integration')}
          </a>{' '}
          {t('— Cycles renders that match the raster poses.')}
        </li>
      </ul>
    </>
  )
}
