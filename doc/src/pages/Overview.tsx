import { Code } from '../components/Code'
import { LAYERS, layerCounts, totalTools } from '../lib/catalog'
import { usePageHeadings } from '../lib/headings'
import type { PageProps } from '../lib/headings'
import { to } from '../lib/router'
import { useI18n } from '../i18n'

export function Overview({ onHeadings }: PageProps) {
  const { t } = useI18n()
  usePageHeadings(
    [
      { id: 'idea', text: t('The split this library makes') },
      { id: 'modules', text: t('Eight modules') },
      { id: 'first-hour', text: t('An honest first hour') },
      { id: 'constraints', text: t('Constraints worth knowing early') },
    ],
    onHeadings,
  )

  return (
    <>
      <header className="page-head">
        <span className="eyebrow">{t('GSBlender · developer documentation')}</span>
        <h1 className="display">{t('3D Gaussian Splatting that agents can read, edit and check.')}</h1>
        <p className="lede">
          {t(
            'GSBlender is a Python toolkit for inspecting, editing, rendering and evaluating 3DGS / 2DGS assets — headless, or inside Blender. It gives an agent one task-oriented API over four transports and keeps the decision (“make the handle metallic”) separate from the operation’s correctness.',
          )}
        </p>
        <div className="layer-strip">
          <span className="pill">
            <b>{LAYERS.length}</b>
            {t('modules')}
          </span>
          <span className="pill">
            <b>{totalTools}</b>
            {t('tools')}
          </span>
          <span className="pill">
            <b>4</b>
            {t('transports')}
          </span>
          <span className="pill">
            <b>numpy</b>
            {t('only core dependency')}
          </span>
        </div>
        <div className="hero-actions">
          <a className="button button--primary" {...to('/quickstart')}>
            {t('Quick start')}
          </a>
          <a className="button" {...to('/tools')}>
            {t('Browse {n} tools', { n: totalTools })}
          </a>
        </div>
      </header>

      <h2 id="idea" data-heading="2">
        {t('The split this library makes')}
      </h2>
      <p>{t('Agents are good at what to do and bad at holding millions of indices in their head. So GSBlender never asks a model to touch gaussian attributes directly: regions, materials, checkpoints and verification live in the toolkit, and the model only names the intent.')}</p>
      <Code
        title={t('intent, not indices')}
        code={`sdk.create_region("metal_handle", polygon=screen_polygon, camera_id="camera_000")
sdk.set_material(
    target="region",
    region_id="metal_handle",
    albedo=[0.72, 0.74, 0.78],
    roughness=0.28,
    metallic=0.92,
)
sdk.evaluate_region_quality("metal_handle")`}
      />

      <h2 id="modules" data-heading="2">
        {t('Eight modules')}
      </h2>
      <p className="muted">
        {t(
          'Each chapter follows one ID range from the development plan, lists every tool with its parameters, and links back to the example in the repository.',
        )}
      </p>
      <div className="grid grid--2">
        {LAYERS.map((l) => (
          <a key={l.key} className="card" {...to(l.href)} data-hue={l.hue}>
            <div className="card__title">
              <span className="card__id">{l.plan}</span>
              {t(l.title)}
              <span className="card__count">{layerCounts[l.key]}</span>
            </div>
            <p>{t(l.subtitle)}</p>
          </a>
        ))}
      </div>

      <h2 id="first-hour" data-heading="2">
        {t('An honest first hour')}
      </h2>
      <div className="grid grid--3">
        <div className="card">
          <div className="card__title">{t('Observe')}</div>
          <p>
            {t(
              'Orbit, turntable and adaptive views; RGB, depth, normal, albedo, roughness, metallic and integer Gaussian-ID maps from the same camera.',
            )}
          </p>
        </div>
        <div className="card">
          <div className="card__title">{t('Edit')}</div>
          <p>
            {t(
              'Select by rule or by what you see, name regions, set material at three granularities, and smooth without bleeding across a seam.',
            )}
          </p>
        </div>
        <div className="card">
          <div className="card__title">{t('Prove it')}</div>
          <p>
            {t(
              'Edits are transactional and undo is exact. Metrics are labelled appearance / material accuracy / physical consistency instead of being blended together.',
            )}
          </p>
        </div>
      </div>

      <h2 id="constraints" data-heading="2">
        {t('Constraints worth knowing early')}
      </h2>
      <ul>
        <li>
          <strong>{t('Headless first.')}</strong>{' '}
          {t(
            'The core needs only NumPy: rasteriser, ID maps and every metric run without Blender. Cycles parity and scene reads are an optional bridge.',
          )}
        </li>
        <li>
          <strong>{t('Two image spaces.')}</strong>{' '}
          {t(
            'The view-space rasteriser and the physical (IRGS-style) renderer never share a buffer, and neither is presented as the other.',
          )}
        </li>
        <li>
          <strong>{t('Missing ground truth is stated.')}</strong>{' '}
          {t(
            'Tools that need material GT say so; without it you get plausibility and consistency, clearly labelled.',
          )}
        </li>
      </ul>
    </>
  )
}
