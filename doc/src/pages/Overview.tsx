import { Code } from '../components/Code'
import { Lightbox, useLightbox } from '../components/Lightbox'
import { motion } from 'motion/react'
import { p2 } from '../lib/assets'
import { LAYERS, layerCounts, totalTools } from '../lib/catalog'
import { to } from '../lib/router'
import { useI18n } from '../i18n'
import { ArchitectureBody } from './Architecture'
import { ReliabilityBody } from './Reliability'


/**
 * What the library can do, shown rather than listed: every picture is produced
 * by the tools on a real reconstruction in ``data/`` (see
 * ``tools/blender/make_phase2_figures.py``).
 */
const GALLERY = [
  {
    src: p2('grounding.png'),
    title: 'Select by what you say, point at or frame',
    body: 'Text, a 3D point, a pixel or a 2D box all resolve to the same region, so an agent never has to hand-pick indices.',
  },
  {
    src: p2('asset-diff.png'),
    title: 'Edit material, then see exactly what changed',
    body: 'Albedo, roughness and metallic on one band; the diff shows which pixels moved and that nothing outside the region did.',
  },
  {
    src: p2('brdf-states.png'),
    title: 'Render a physically based material response',
    body: 'Metallic-GGX BRDF with environment lighting: the highlight follows the light, widens with roughness and shrinks on a dielectric.',
  },
  {
    src: p2('action-safety.png'),
    title: 'Constrain an edit to a declared scope',
    body: 'Protected regions, parameter ranges and a size cap: a whole-asset edit is refused, the scoped one is applied and verified.',
  },
  {
    src: p2('identity-lineage.png'),
    title: 'Keep regions through edits, deletions and compaction',
    body: 'Row order changes on every structural edit; stable ids do not, so a named handle still names the same surface afterwards.',
  },
  {
    src: p2('surface-graph.png'),
    title: 'Know which surface is which, not just what is near',
    body: 'Surface adjacency, components, paths and geodesic distance; neighbours across a gap are rejected instead of bridged.',
  },
  {
    src: p2('active-perception.png'),
    title: 'Decide where to look next',
    body: 'Uncertainty per gaussian and a suggested next view: one view observes ~19% of the surface, a second raises it to ~26%.',
  },
  {
    src: p2('interop.png'),
    title: 'Move the asset between tools without losing it',
    body: 'PLY, SPLAT and NPZ with a versioned spec; export, re-import and the edit — material and regions — survive the round trip.',
  },
]

export function Overview() {
  const { t } = useI18n()
  const { image, open: openFigure, close: closeFigure } = useLightbox()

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

      <h2 id="results" data-heading="2">
        {t('What it can do, shown on a real asset')}
      </h2>
      <p>
        {t(
          'Not a feature list: each picture is the output of the tools on a reconstruction from data/, before and after an edit where that is the point.',
        )}
      </p>
      <div className="gallery">
        {GALLERY.map((item) => {
          const title = t(item.title)
          const body = t(item.body)
          return (
            <motion.figure
              key={item.src}
              className="gallery__item"
              layoutId={`figure:${item.src}`}
              // keyboard: a figure is a button that opens it, not a decorative image
              role="button"
              tabIndex={0}
              aria-label={title}
              onClick={() => openFigure({ src: item.src, title, body })}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault()
                  openFigure({ src: item.src, title, body })
                }
              }}
            >
              <img src={item.src} className="gallery__img" alt={title} loading="lazy" />
              <figcaption>
                <b>{title}</b>
                <span>{body}</span>
              </figcaption>
            </motion.figure>
          )
        })}
      </div>
      <Lightbox image={image} onClose={closeFigure} />

      <h2 id="architecture" data-heading="2">
        {t('Architecture')}
      </h2>
      <h3 id="architecture-thesis" className="display display--section">
        {t('One session, two render paths, three verdicts.')}
      </h3>
      <ArchitectureBody />

      <h2 id="reliability" data-heading="2">
        {t('Reliability')}
      </h2>
      <h3 id="reliability-thesis" className="display display--section">
        {t('Every round of end-to-end testing leaves a contract behind.')}
      </h3>
      <ReliabilityBody />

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

      <figure className="hero-figure">
        <img src={p2('grounding.png')} alt={t("The same asset selected four ways: by point, by pixel, by a 2D box, and as loaded")} loading="lazy" />
        <figcaption>
          {t(
            'One reconstruction, four ways to address it: a point on the surface, a pixel, a 2D box on the camera, and the asset itself.',
          )}
        </figcaption>
      </figure>
    </>
  )
}
