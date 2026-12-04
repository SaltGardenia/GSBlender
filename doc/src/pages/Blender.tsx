import { Code } from '../components/Code'
import { H2, H3, Note, Table, Figure } from '../components/doc'
import { usePageHeadings } from '../lib/headings'
import type { PageProps } from '../lib/headings'
import { useI18n } from '../i18n'

export function BlenderPage({ onHeadings }: PageProps) {
  const { t } = useI18n()
  usePageHeadings(
    [
      { id: 'bridge', text: t('What the bridge adds') },
      { id: 'parity', text: t('Parity: same pose, two renderers') },
      { id: 'write-back', text: t('Write-back semantics') },
      { id: 'known-limits', text: t('Known limits') },
      { id: 'running', text: t('Running inside Blender') },
    ],
    onHeadings,
  )

  return (
    <>
      <header className="page-head">
        <span className="eyebrow">{t('Blender integration')}</span>
        <h1 className="display">{t('Blender integration')}</h1>
        <p className="lede">
          {t(
            'Inside Blender the toolkit still owns data and edits; the bridge adds scene reads, Cycles renders at identical poses, and a lossless material write-back.',
          )}
        </p>
      </header>

      <H2 id="bridge">{t('What the bridge adds')}</H2>
      <Table
        head={[t('Capability'), t('Entry point'), t('Why')]}
        rows={[
          [t('Scene reads'), <code className="inline">{'scene_bridge.get_scene_info / list / bounds / transform / lighting'}</code>, t('SU tools answer from the real scene')],
          [t('Gaussian extraction'), <code className="inline">{'load_gaussians_from_blend → to_gaussian_object'}</code>, t('raster, selection and material on the reconstruction')],
          [t('Cycles render'), <code className="inline">{'scene_bridge.render(camera_dict, path)'}</code>, t('human review + parity checks')],
          [t('Material write-back'), <code className="inline">{'push_material_to_blend(data, albedo=…, roughness=…, metallic=…)'}</code>, t('edits persist on the object as override attributes')],
          [t('Preview'), <code className="inline">{'render_overrides(...)'}</code>, t('see the edit as a point cloud without re-baking')],
        ]}
      />

      <H2 id="parity">{t('Parity: same pose, two renderers')}</H2>
      <Figure
        src="/kettle-turntable.png"
        alt={t(
          'Toolkit raster turntable. The bridges render Cycles from the same camera matrices, so silhouettes and ID maps agree and image differences can be attributed to lighting or material.',
        )}
        caption={t(
          'Toolkit raster turntable. The bridges render Cycles from the same camera matrices, so silhouettes and ID maps agree and image differences can be attributed to lighting or material.',
        )}
      />
      <p>
        {t(
          'Verification in the repository runs a batch over all bundled assets: Cycles vs raster for three poses each, reporting silhouette IoU and luminance correlation. Geometry lands at IoU ≈ 0.98–0.99 on most assets; see “known limits” below for the two exceptions.',
        )}
      </p>
      <Code
        lang="bash"
        code={`blender -b --python tools/blender/batch_verify.py -- --out runs/batch --size 256 --samples 8
blender -b data/blender/kettle.blend --python tools/blender/verify_gsblender.py -- \\
    --ply data/3DGS/kettle_iter30000.ply`}
      />

      <H2 id="write-back">{t('Write-back semantics')}</H2>
      <p>
        {t(
          'Baked textures cannot represent per-gaussian edits without a re-bake, so GSBlender does not pretend they can. Edited values are stored as override attributes (mat_override_albedo / _roughness / _metallic) on the mesh, lossless and undoable.',
        )}
      </p>
      <Note kind="warn" title={t('Not a re-bake.')}>
        {t(
          'Cycles does not sample those override attributes directly; the physical renderer and the point-cloud preview do. A full re-bake is a separate pipeline step.',
        )}
      </Note>

      <H2 id="known-limits">{t('Known limits')}</H2>
      <Table
        head={[t('Limit'), t('Effect'), t('What we do')]}
        rows={[
          [t('PLY has no PBR'), t('material starts from SH DC'), t('sources recorded; estimate / reconstruct tools')],
          [t('Baked textures exceed 1.0'), t('some highlights clip'), t('values are clipped on import')],
          [t('Flat 2DGS disks'), t('slivers tear in a pure covariance raster'), t('resolution-aware isotropic surfels by default')],
          [t('kettle normals are all +Z'), t('silhouette slightly wider than Cycles'), t('documented; normal refit tools available')],
          [t('Lazy-vertex mesh ≠ unique samples'), t('write-back needs vertex-aligned tables'), t('bridge validates lengths and refuses mismatches')],
        ]}
      />

      <H3 id="running">{t('Running inside Blender')}</H3>
      <Code
        lang="bash"
        code={`# headless verification (writes runs/.../report.json)
blender -b data/blender/kettle.blend --python tools/blender/verify_gsblender.py -- \\
    --ply data/3DGS/kettle_iter30000.ply  --out runs/verify

# or import the package from a script running in Blender's Python
import sys; sys.path.insert(0, "<repo>")
from gsblender.agent_interface.python_sdk import GSBlender
from gsblender.blender_addon import scene_bridge`}
      />
    </>
  )
}
