import { Code } from '../components/Code'
import { H2, H3, Note, Table } from '../components/doc'
import { usePageHeadings } from '../lib/headings'
import type { PageProps } from '../lib/headings'
import { useI18n } from '../i18n'

export function Concepts({ onHeadings }: PageProps) {
  const { t } = useI18n()
  usePageHeadings(
    [
      { id: 'gaussian', text: t('A gaussian is not a vertex') },
      { id: 'regions', text: t('Component vs material regions') },
      { id: 'id-maps', text: t('ID maps are integers') },
      { id: 'material-sources', text: t('Material has a source, not a truth') },
      { id: 'transactions', text: t('Transactions and exact undo') },
      { id: 'verify', text: t('Verification is a separate verdict') },
      { id: 'metrics', text: t('Metric families') },
    ],
    onHeadings,
  )

  return (
    <>
      <header className="page-head">
        <span className="eyebrow">{t('Concepts')}</span>
        <h1 className="display">{t('Concepts')}</h1>
        <p className="lede">
          {t(
            'The six ideas that show up in every tool signature. Once these are clear, the API reads like plain sentences.',
          )}
        </p>
      </header>

      <H2 id="gaussian">{t('A gaussian is not a vertex')}</H2>
      <p>
        {t(
          'A gaussian carries position, rotation quaternion, per-axis scale, opacity and spherical harmonics; 2DGS adds a disk normal and tangent frame. GSBlender keeps those raw arrays but exposes semantic accessors — .albedo, .roughness, .metallic, .normal — plus provenance in metadata.',
        )}
      </p>
      <Code
        code={`g = sdk.session.get()
g.material.roughness.shape        # (N,)
g.metadata["roughness_source"]   # "estimated" | "heuristic" | "initial_sh_dc"`}
      />

      <H2 id="regions">{t('Component vs material regions')}</H2>
      <p>
        {t(
          'Two label spaces, deliberately separate. A kettle handle is a component; its metal band and plastic grip are material regions. A part may contain several material zones and several parts may share one material.',
        )}
      </p>
      <Table
        head={[t('Concept'), t('Answers'), t('Example')]}
        rows={[
          [t('Component'), t('“which part is this?”'), <code className="inline">handle</code>],
          [t('Material'), t('“what surface is this?”'), <code className="inline">brushed_metal</code>],
          [t('Confidence'), t('“how sure are we?”'), t('multi-view vote fraction, propagation weight')],
          [t('Observed'), t('“was any of it actually seen?”'), t('unobserved gaussians get region values by fill')],
        ]}
      />

      <H2 id="id-maps">{t('ID maps are integers')}</H2>
      <p>
        {t(
          'render_gaussian_id() returns an integer map, not RGB-encoded ids: millions of gaussians stay exact. Pixels ↔ gaussians is therefore a lookup, and every screen-space selection is really a 3D selection through that map.',
        )}
      </p>
      <Note kind="note" title={t('One gaussian, several pixels.')}>
        {t(
          'A gaussian covers many pixels, so a single-view mask can leak. Multi-view voting (select_by_screen_mask(..., cameras=…)) weighs each gaussian by how it projects in every view before deciding.',
        )}
      </Note>

      <H2 id="material-sources">{t('Material has a source, not a truth')}</H2>
      <p>
        {t(
          'Reconstructions do not contain PBR. GSBlender initialises albedo from SH DC, derives roughness/metallic heuristically, and lets reconstruction tools overwrite them — always recording the source and a confidence.',
        )}
      </p>

      <H2 id="transactions">{t('Transactions and exact undo')}</H2>
      <p>
        {t(
          'Each mutation snapshots the fields it touches. Undo restores the snapshot, so it is exact even for nondeterministic operations (smoothing, propagation).',
        )}
      </p>
      <H3 id="verify">{t('Verification is a separate verdict')}</H3>
      <p>
        {t(
          'verified says “the outcome passed the checks”; accepted says “committed”. A transaction can succeed, fail verification and roll back — that is the intended behaviour, not an error.',
        )}
      </p>

      <H2 id="metrics">{t('Metric families')}</H2>
      <Table
        head={[t('Family'), t('Needs'), t('Examples')]}
        rows={[
          [t('Appearance'), t('a reference image'), t('PSNR, SSIM, LPIPS, depth / normal agreement')],
          [t('Material accuracy'), t('material ground truth'), t('albedo / roughness / metallic error')],
          [t('Physical consistency'), t('constraints only'), t('cross-view stability, specular response, plausibility')],
        ]}
      />
      <p className="muted">
        {t(
          'Read the evaluation chapter for which tool returns which family, and what it refuses to claim without GT.',
        )}
      </p>
    </>
  )
}
