import { Code } from '../components/Code'
import { H2, H3, Note, Table } from '../components/doc'
import { usePageHeadings } from '../lib/headings'
import type { PageProps } from '../lib/headings'
import { useI18n } from '../i18n'

export function PluginsPage({ onHeadings }: PageProps) {
  const { t } = useI18n()
  usePageHeadings(
    [
      { id: 'what-we-read', text: t('What we expect from an importer') },
      { id: 'supported', text: t('Supported today') },
      { id: 'native', text: t('Native import: PLY and the derived table') },
      { id: 'adapter', text: t('Writing an adapter') },
      { id: 'scene-reads', text: t('Scene reads still work') },
      { id: 'coordinate-systems', text: t('Coordinate systems') },
    ],
    onHeadings,
  )

  return (
    <>
      <header className="page-head">
        <span className="eyebrow">{t('3DGS plugins')}</span>
        <h1 className="display">{t('3DGS plugins and importers')}</h1>
        <p className="lede">
          {t(
            'GSBlender does not ship its own gaussian importer. It attaches to whatever already gets 3DGS into Blender and speaks the data model that importer produced.',
          )}
        </p>
      </header>

      <H2 id="what-we-read">{t('What we expect from an importer')}</H2>
      <p>
        {t(
          'Two shapes cover almost every add-on in the ecosystem: a mesh proxy with per-vertex data (the common “splat as vertices” trick), or a point cloud / geometry nodes object with custom attributes. GSBlender’s core reads both through the same bridge.',
        )}
      </p>
      <Table
        head={[t('Data'), t('Typical location'), t('Used by')]}
        rows={[
          [t('position'), t('vertex coordinates, or a position attribute'), t('everything — selection, regions, render')],
          [t('scale / rotation'), t('custom attributes (scale, rot) or geometry nodes'), t('raster covariance, disk frames')],
          [t('opacity'), t('alpha FLOAT attribute, or UV-encoded texture'), t('visibility, ID map weights')],
          [t('SH (degree 0–3)'), t('custom attributes or baked colour'), t('SH view-dependent colour')],
          [t('PBR'), t('baked textures (base colour, ORM, normal)'), t('material reads, physical rendering')],
        ]}
      />
      <Note kind="note" title={t('The shipped assets are this case.')}>
        {t(
          'The data/blender/*.blend files store ~3 lazy vertices per gaussian, sharing a UV per sample, with base-colour / metallic-roughness / normal textures baked from a proxy mesh. tools/blender/export_gaussians.py reads that structure and produces a per-sample table the core can load directly.',
        )}
      </Note>

      <H2 id="supported">{t('Supported today')}</H2>
      <Table
        head={[t('Importer'), t('Status'), t('Notes')]}
        rows={[
          [t('Vertex-splat mesh (UV-baked material)'), t('native'), t('the format of the bundled assets; CPU import, Cycles render')],
          [t('PLY 3DGS / 2DGS'), t('native'), t('parsed by core/ply_io — no Blender needed')],
          [t('Geometry-nodes splat object'), t('generic'), t('read as points + attributes; scale / rotation used when present')],
          [t('GPU gaussian add-ons (viewport renderer)'), t('generic'), t('scene reads and geometry transfer work; viewport look is theirs')],
          [t('IRGS / 2DGS relighting builds'), t('adapter'), t('the renderer adapter (PR-19…29) is the extension point')],
        ]}
      />

      <H2 id="native">{t('Native import: PLY and the derived table')}</H2>
      <Code
        lang="bash"
        code={`# PLY: header-parsed, both 3DGS and 2DGS layouts
sdk.load_asset("data/3DGS/kettle_iter30000.ply", name="kettle")

# Blender reconstruction → table (run inside Blender)
blender -b data/blender/kettle.blend --python tools/blender/export_gaussians.py -- \\
    --out data/derived/kettle_gaussians.npz

# Table → session (no Blender needed, keeps baked albedo / roughness / metallic)
sdk.load_asset("data/derived/kettle_gaussians.npz", name="kettle")`}
      />

      <H2 id="adapter">{t('Writing an adapter')}</H2>
      <p>
        {t(
          'If your importer keeps gaussians somewhere unusual, implement three hooks: a scene read (list_objects), a gaussian extraction returning a GaussianObject, and an optional render call. Then pass the object as blender= when constructing the SDK.',
        )}
      </p>
      <H3 id="scene-reads">{t('Scene reads still work')}</H3>
      <p>
        {t(
          'Scene Understanding tools call optional bridge methods only if present, so a minimal adapter (just gaussian extraction) keeps every other chapter usable.',
        )}
      </p>

      <H2 id="coordinate-systems">{t('Coordinate systems')}</H2>
      <ul>
        <li>
          {t(
            'Core uses Z-up world space and a right-handed camera basis (-Z forward, +Y up), the same as Blender.',
          )}
        </li>
        <li>
          {t(
            'A camera pose is described by position, target and up. The bridge converts it to a matrix directly; never rely on Euler decomposition to reproduce a pose.',
          )}
        </li>
        <li>
          {t('SessionConfig.azimuth_offset rotates imported assets that assume a different azimuth origin.')}
        </li>
      </ul>
    </>
  )
}
