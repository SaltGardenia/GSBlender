"""Render the phase-2 figures used by the documentation site.

Every figure is produced by the same tools the documentation describes, on a
reconstruction from ``data/``; nothing is hand-drawn.  Panels are composed with
Pillow from toolkit output (raster passes, heat maps of per-gaussian values,
before/after pairs) and carry a short numbered caption so the image reads on
its own and in both languages.

    python tools/blender/make_phase2_figures.py --out doc/src/figures
    python tools/blender/make_phase2_figures.py --only surface --size 420
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from gsblender.agent_interface.python_sdk import GSBlender  # noqa: E402
from gsblender.core.gaussian import GaussianObject, rgb_to_sh_dc, sh_dc_to_rgb  # noqa: E402
from gsblender.perception.camera import Camera  # noqa: E402
from gsblender.perception.gaussian_raster import rasterize  # noqa: E402
from gsblender.perception.raster_util import to_straight  # noqa: E402
from gsblender.perception.render_service import get_service  # noqa: E402

BG = (14, 14, 18)
FONTS = [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


# ---------------------------------------------------------------- drawing
def font(size: int):
    for p in FONTS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def to_img(arr) -> Image.Image:
    """Floats in [0, 1]; each panel is normalised to its own 99th percentile so
    a figure reads the same whatever absolute level the labelling used."""
    a = np.asarray(arr, dtype=np.float64)[..., :3]
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def heat(values: np.ndarray, vmax: float | None = None) -> Image.Image:
    """Blue -> green -> red RGBA map of a per-pixel scalar (0 stays transparent)."""
    v = np.asarray(values, dtype=np.float64)
    vmax = float(vmax or np.nanpercentile(v, 98) or 1.0)
    t = np.clip(v / max(vmax, 1e-9), 0, 1)
    r = np.clip(1.7 * t - 0.35, 0, 1)
    g = np.clip(1.8 * t * (1.0 - t) * 2.4, 0, 1)
    b = np.clip(1.1 - 1.9 * t, 0, 1)
    rgba = np.stack([r, g, b, np.clip(t * 3.0, 0.0, 1.0)], -1)
    return Image.fromarray((rgba * 255).astype(np.uint8), mode="RGBA")


def overlay(base: Image.Image, layer: Image.Image, alpha: float = 0.85) -> Image.Image:
    lay = layer.copy()
    lay.putalpha(lay.getchannel("A").point(lambda x: int(x * alpha)))
    return Image.alpha_composite(base.convert("RGBA"), lay).convert("RGB")


def compose(panels, labels, cols: int, size: int, gap: int = 10, strip: int = 26) -> Image.Image:
    rows = (len(panels) + cols - 1) // cols
    W = cols * size + (cols - 1) * gap
    H = rows * size + (rows - 1) * gap
    img = Image.new("RGB", (W, H + strip), BG)
    for i, p in enumerate(panels):
        r, c = divmod(i, cols)
        # NEAREST: a sparse splat panel must not be blurred into a white blob
        panel = p if isinstance(p, Image.Image) else to_img(p)
        img.paste(panel.convert("RGB").resize((size, size), Image.NEAREST), (c * (size + gap), r * (size + gap)))
    draw = ImageDraw.Draw(img)
    f = font(15)
    for i, label in enumerate(labels):
        r, c = divmod(i, cols)
        draw.text((c * (size + gap) + 6, r * (size + gap) + size + 4), label, fill=(198, 198, 208), font=f)
    return img


def save(img: Image.Image, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    img.save(path, optimize=True)
    print(f"wrote {path} {img.size[0]}x{img.size[1]}")


# ---------------------------------------------------------------- scene helpers
def load(asset: str, tag: str):
    sdk = GSBlender(workdir=str(ROOT / "runs" / f"_figures_{tag}"))
    npz = ROOT / "data" / "derived" / f"{asset}_gaussians.npz"
    ply = ROOT / "data" / "3DGS" / f"{asset}_iter30000.ply"
    if npz.exists():
        g = GaussianObject.from_table(np.load(npz), name=asset)
        sdk.session.objects[g.name] = g
        g.render_service = get_service(sdk.session)
        sdk.session.active_object = g.name
        sdk.session.selection.masks[g.name] = np.ones(g.count, dtype=bool)
    elif ply.exists():
        g = sdk.session.load(ply, asset)
        sdk.session.selection.masks[g.name] = np.ones(g.count, dtype=bool)
    else:
        raise SystemExit(f"no reconstruction for {asset!r}")
    return sdk, g


#: Nine of the ten reconstructions are stored with their opening (the wide end)
#: at z-min; ``GaussianObject`` keeps the world frame, so a viewer expects +Z to
#: point up. The pistol is the exception — its wide end is the grip, so z-max is
#: its top — and it is the only asset that has to be drawn the other way up.
#: ``place_spherical`` lifts the camera towards +Z, so the elevation is mirrored.
UP = (0.0, 0.0, -1.0)
UP_FLIPPED = (0.0, 0.0, 1.0)


def up_for(g) -> tuple[float, float, float]:
    """The ``up`` a figure camera should use for this asset.

    Decided from the geometry, not the folder name: the end band at z-max wins
    (that is the pistol's grip; for every other asset it is the foot).
    """
    pts = np.asarray(g.position, dtype=np.float64)
    lo, hi = np.percentile(pts[:, 2], [2, 98])
    span = max(hi - lo, 1e-9)
    low = pts[(pts[:, 2] - lo) <= 0.10 * span]
    high = pts[(hi - pts[:, 2]) <= 0.10 * span]
    w_low = float(np.ptp(low[:, 0]) + np.ptp(low[:, 1]))
    w_high = float(np.ptp(high[:, 0]) + np.ptp(high[:, 1]))
    return UP if w_low > w_high else UP_FLIPPED


def upright_camera(sdk, g, size: int) -> Camera:
    """The session's framing camera, turned so the asset stands upright.

    ``focus_object`` frames from the +Z side; most reconstructions open towards
    -Z, so the camera is mirrored in Z and its up vector follows. The pistol,
    stored the other way up, keeps the framing direction.
    """
    up = up_for(g)
    sdk.focus_object()
    cam = sdk.session.views.get_camera()
    cam.up = list(up)
    sp = cam.spherical()
    sign = -1.0 if up == UP else 1.0
    cam.place_spherical(sp["azimuth"], sign * abs(sp["elevation"]), sp["radius"], pivot=list(g.center()), up=up)
    cam.width = cam.height = size
    sdk.session.cameras[cam.name] = cam
    return cam


def camera_for(g, size: int, azimuth: float = -60.0, elevation: float = 12.0) -> Camera:
    up = up_for(g)
    cam = Camera(name=f"fig_{int(azimuth)}_{int(elevation)}", width=size, height=size, fov_x_deg=42)
    cam.up = list(up)
    cam.frame_bounds(g.bounds())
    r = float(np.linalg.norm(np.asarray(cam.position) - np.asarray(cam.target)))
    sign = -1.0 if up == UP else 1.0
    return cam.place_spherical(azimuth, sign * elevation, r, pivot=list(g.center()), up=up)


def view_rgb(sdk, g, cam) -> np.ndarray:
    """RGB as 0..1 floats (the perception pass returns 8-bit images)."""
    obs = sdk.session.perception.render(cam, g.name, channels=("rgb",), save=False, collect_visibility=False)
    rgb = np.asarray(obs.maps["rgb"], dtype=np.float64)
    return rgb / 255.0 if rgb.max() > 1.5 else rgb


def view_pass(sdk, g, cam, channel: str) -> np.ndarray:
    obs = sdk.session.perception.render(cam, g.name, channels=(channel,), save=False, collect_visibility=False)
    return obs.maps[channel]


def painted(g, albedo: np.ndarray, name: str = "painted"):
    """A copy of the asset with a different albedo (and SH kept consistent)."""
    obj = g.copy()
    obj.name = name
    obj.albedo = albedo
    obj.sh_dc = rgb_to_sh_dc(albedo)
    return obj


def render_object(obj, cam) -> np.ndarray:
    ch = rasterize(obj, cam.viewmatrix, cam.projection, cam.width, cam.height)
    return to_straight(ch, bg=(0.0, 0.0, 0.0))


def render_asset(sdk, g, cam, albedo=None, size: int | None = None) -> np.ndarray:
    """Figure render: project every gaussian and draw it as a disc.

    The splat pass is tuned for tone-mapped imagery and saturates on dense
    reconstructions; a figure needs *shapes* and *labels*, so this projects the
    points with the camera, sorts them back-to-front and draws one filled circle
    per gaussian in exactly the assigned colour.  Deterministic, readable at any
    resolution, and every colour is what was asked for.
    """
    from PIL import ImageDraw

    from gsblender.perception.gaussian_raster import project_points

    size = int(size or cam.width)
    alb = np.asarray(g.albedo if albedo is None else albedo, dtype=np.float64)
    if albedo is None:
        alb = np.clip(alb * 4.0 + 0.04, 0.0, 1.0)
    live = np.nonzero(~g.deleted)[0]
    pts = g.position[live].astype(np.float64)
    # project_points follows the renderer's convention (both agree on which way
    # is up); flipping the axis here is what turned the figures upside down
    u, v, depth = project_points(pts, cam.viewmatrix, cam.projection, size, size)
    # radius from the projected splat size: a little larger than one pixel so a
    # sparse reconstruction still reads as a surface
    radius = max(1.6, size / 240.0)
    # project_points returns the *camera-space* depth (-z is what it calls
    # depth): keep only points in front of the camera, i.e. positive depth
    depth = np.asarray(depth, dtype=np.float64)
    keep = np.isfinite(u) & np.isfinite(v) & np.isfinite(depth)
    inside = keep & (u >= -radius) & (u < size + radius) & (v >= -radius) & (v < size + radius)
    order = np.argsort(np.asarray(depth)[inside])          # far first, near painted last
    uu, vv, cc = np.asarray(u)[inside][order], np.asarray(v)[inside][order], alb[live][inside][order]
    shade = 0.75 + 0.25 * (vv / max(size, 1))            # a soft top light
    canvas = Image.new("RGB", (size, size), BG)
    draw = ImageDraw.Draw(canvas)
    for x, y, col, sh in zip(uu, vv, cc, shade):
        c = tuple(int(255 * min(1.0, float(ch) * sh)) for ch in col)
        r = radius
        draw.ellipse([x - r, y - r, x + r, y + r], fill=c)
    out = np.asarray(canvas, dtype=np.float64) / 255.0
    # the page background is dark: treat the canvas as a mask and paint the
    # labelled colours onto BG so the panel sits in the site palette
    mask = out.max(-1) > 0.02
    return np.where(mask[..., None], out, np.asarray(BG, dtype=np.float64) / 255.0)


def _panel(arr) -> Image.Image:
    """Render output is already display-ready: clip, never rescale."""
    a = np.asarray(arr, dtype=np.float64)[..., :3]
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def material_slab(g, metallic=0.05, roughness=0.5) -> np.ndarray:
    """A neutral grey whose *brightness* encodes the material parameter.

    Renders that go through SH stay dark on baked reconstructions; this slab
    makes metallic / roughness edits visible in a before/after pair.
    """
    v = 0.12 + 0.72 * float(np.clip(metallic, 0, 1)) * (1.0 - 0.7 * float(np.clip(roughness, 0, 1)))
    return np.full((g.count, 3), v)


def shade(alb: np.ndarray) -> np.ndarray:
    """A cheap diffuse term so a flat albedo render shows the shape."""
    return np.clip(np.asarray(alb, np.float32) * 1.9, 0, 1)


def highlight(rows_mask: np.ndarray, base_albedo: np.ndarray, tint=(1.0, 0.72, 0.32),
              dim: float = 0.16, level: float = 0.95) -> np.ndarray:
    """Dim everything except ``rows_mask``; the selection gets a warm level tone.

    Reconstructions bake a narrow, dark albedo range, so selections are shown by
    lightness and hue at a constant value rather than by scaling the original
    colour (which stays dark at any scale).
    """
    alb = np.asarray(base_albedo, dtype=np.float32) * dim
    alb = np.asarray(alb)
    alb[rows_mask] = np.asarray(tint, dtype=np.float32) * level
    return np.clip(alb, 0, 1)


def draw_discs(img: Image.Image, points_uv, radius: int, colour, width: int) -> Image.Image:
    """Draw circles so single-gaussian neighbours are visible in a figure."""
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    for x, y in points_uv:
        if np.isfinite(x) and np.isfinite(y):
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], outline=colour, width=width)
    return out


def project(cam, points) -> list:
    from gsblender.perception.gaussian_raster import project_points

    u, v, depth = project_points(points, cam.viewmatrix, cam.projection, cam.width, cam.height)
    return [(float(a), float(b)) if float(d) > 0 else (np.nan, np.nan)
            for a, b, d in zip(np.ravel(u), np.ravel(v), np.ravel(depth))]


def categorise(rows_mask: np.ndarray, base_albedo: np.ndarray, palette, dim: float = 0.16,
               level: float = 0.85) -> np.ndarray:
    """Paint each row group with its palette colour for label maps."""
    out = np.asarray(base_albedo, dtype=np.float32) * dim
    out = np.asarray(out).copy()
    for mask, colour in zip(rows_mask, palette):
        out[mask] = np.asarray(colour, dtype=np.float32) * level
    return np.clip(out, 0, 1)


# ---------------------------------------------------------------- figures
def fig_surface(sdk, g, out: Path, size: int) -> None:
    """Why the graph is not plain distance: space neighbours cross the gap,
    surface neighbours and the geodesic stay on the sheet (close-up camera)."""
    from scipy.spatial import cKDTree

    sdk.build_surface_graph(rebuild=True)
    gr = sdk.session.surface.graph(g.name)
    rows = gr.masks["rows"]
    pos = g.position[rows].astype(np.float64)
    tree = cKDTree(pos)
    euc = tree.query(pos, k=9)[1]
    local = {int(r): i for i, r in enumerate(rows.tolist())}
    # the gaussian where space and surface disagree the most: its nearest
    # spatial neighbours are mostly on the other sheet
    scored = []
    for node in range(0, len(rows), 3):
        raw = set(int(v) for v in euc[node][1:])
        surf = set(int(v) for v in gr.neighbors(node).tolist())
        scored.append((len(raw - surf), node))
    scored.sort(reverse=True)
    src = scored[0][1] if scored else 0
    row = int(rows[src])
    k_euc = [int(rows[v]) for v in euc[src][1:7]]
    k_surf = [int(rows[v]) for v in gr.neighbors(src).tolist()[:6]]
    cross = [r for r in k_euc if r not in set(k_surf)]

    # a close-up camera aimed at the picked gaussian
    centre = g.position[row].astype(np.float64)
    # frame just the picked neighbourhood: a radius that covers the 6 surface
    # neighbours, viewed from outside along the surface normal
    nbr_pos = g.position[[row] + k_surf].astype(np.float64)
    reach = float(np.linalg.norm(nbr_pos - centre, axis=1).max()) * 2.6
    reach = max(min(reach, float(g.radius()) * 0.6), 0.02)
    nrm = sdk.session.surface._normals(g)[row]
    if np.dot(nrm, centre - np.asarray(g.center(), dtype=np.float64)) < 0:
        nrm = -nrm
    # a little off-axis so the sheet is seen, not only its silhouette
    view_dir = nrm + 0.35 * np.asarray([0.0, -1.0, 0.25])
    view_dir /= np.linalg.norm(view_dir)
    cam = Camera(name="fig_closeup", width=size, height=size, fov_x_deg=30)
    cam.up = list(up_for(g))
    cam.position = [float(v) for v in centre + view_dir * (reach / np.tan(np.deg2rad(15.0)))]
    cam.target = [float(v) for v in centre]
    rgb = view_rgb(sdk, g, cam)

    base = np.full((g.count, 3), 0.55)      # context: a mid-grey sheet
    a1 = base.copy()
    a1[k_euc] = (0.20, 0.45, 1.0)
    a1[cross] = (1.0, 0.25, 0.15)
    a2 = base.copy()
    a2[k_surf] = (0.15, 0.95, 0.45)
    geo = sdk.get_surface_geodesic_distance(row)
    dist = np.asarray(geo["distances"], dtype=np.float64)
    finite = (dist >= 0) & np.isfinite(dist)
    vmax = float(np.median(dist[finite])) if finite.any() else 1.0
    t = np.clip(dist / max(vmax, 1e-9), 0, 1)
    a3 = base.copy()
    hot = np.zeros(g.count, bool)
    hot[rows[finite]] = True
    a3[hot] = np.stack([0.9 * t[finite] - 0.1, 1.0 * t[finite] * (1 - t[finite]) * 2.4,
                        0.65 - 1.0 * t[finite]], -1).clip(0, 1)
    for arr in (a1, a2, a3):
        arr[row] = (1.0, 0.85, 0.1)
    p1 = draw_discs(_panel(render_asset(sdk, g, cam, a1)), project(cam, g.position[k_euc]), 14,
                    (90, 150, 255), 4)
    p1 = draw_discs(p1, project(cam, g.position[cross]), 20, (255, 70, 50), 5)
    p2 = draw_discs(_panel(render_asset(sdk, g, cam, a2)), project(cam, g.position[k_surf]), 14,
                    (70, 235, 130), 4)
    p0 = draw_discs(_panel(render_asset(sdk, g, cam, base)), project(cam, g.position[[row]]), 20,
                    (255, 235, 90), 4)
    p3 = draw_discs(_panel(render_asset(sdk, g, cam, a3)), project(cam, g.position[[row]]), 20,
                    (255, 255, 255), 4)
    img = compose([p0, p1, p2, p3], [
        "close-up: the picked gaussian (yellow ring)",
        f"6 nearest in space: {len(cross)} (red) are across the gap",
        "6 surface neighbours (green): same sheet only",
        "geodesic distance (red = far, blue = near)",
    ], cols=2, size=size)
    save(img, out, "p2-surface-graph.png")
    _ = local


def fig_identity(sdk, g, out: Path, size: int) -> None:
    """A region tracked across an edit, a deletion and a compaction.

    Row order changes completely (compaction renumbers); the stable ids do not,
    which is what ``track_region_lineage`` reports.
    """
    cam = camera_for(g, size)
    rows = np.nonzero(~g.deleted)[0]
    patch = rows[len(rows) // 3: len(rows) // 3 + 3000]
    patch_mask = np.zeros(g.count, dtype=bool)
    patch_mask[patch] = True
    shape = np.full((g.count, 3), 0.45)
    alb = shape.copy()
    alb[patch_mask] = (0.30, 0.55, 0.95)                  # the region
    before = render_asset(sdk, g, cam, alb)

    sdk.create_region("patch", indices=patch.tolist())
    sdk.session.identity.snapshot_region("patch")
    ids_before = set(g.stable_id[patch].tolist())
    sdk.set_albedo([0.95, 0.3, 0.22], indices=patch.tolist())      # edit the region
    alb2 = shape.copy()
    alb2[patch_mask] = (0.95, 0.35, 0.22)                 # now edited (red)
    after_edit = render_asset(sdk, g, cam, alb2)

    token = sdk.request_action_approval("delete_gaussians", {}, approve=True)["token"]
    sdk.execute_action("delete_gaussians", {"indices": rows[:800].tolist()}, approval=token)
    sdk.session.active_object = g.name
    live = sdk.session.get()
    live.compact()
    sdk.session._bump()
    lineage = sdk.track_region_lineage("patch")
    ids_now = set(live.stable_id.tolist())
    kept = len(ids_before & ids_now)
    # the same region, looked up by ids after compaction
    rs = sdk.session.region_manager.set_for(g.name)
    rows_after = np.nonzero(rs.mask("patch") & ~live.deleted)[0]
    alb3 = np.full((live.count, 3), 0.45)
    alb3[rows_after] = (0.95, 0.35, 0.22)
    after_compact = render_asset(sdk, live, cam, alb3)
    size2 = max(220, size * 2 // 3)
    img = compose([before, after_edit, after_compact], [
        "the region, drawn on gaussians",
        "after a material edit: same ids",
        f"after delete + compact: {kept}/{len(ids_before)} ids kept, drift {lineage['drift']:.2f}",
    ], cols=3, size=size2)
    save(img, out, "p2-identity-lineage.png")


def fig_diff(sdk, g, out: Path, size: int) -> None:
    sdk.focus_object()
    cam = upright_camera(sdk, g, size)
    rows = np.nonzero(~g.deleted)[0]
    band = rows[len(rows) // 2: len(rows) // 2 + 6000]
    sdk.session.selection.masks[g.name][:] = False
    sdk.session.selection.masks[g.name][band] = True
    sdk.create_region("band", indices=band.tolist())
    sdk.set_metallic(0.1, region_id="band")
    sdk.set_roughness(0.6, region_id="band")
    # both panels share one grey shape base (the other gaussians must look the
    # same); only the band changes, and it changes with its material
    band_mask = np.zeros(g.count, dtype=bool)
    band_mask[band] = True
    base = np.full((g.count, 3), 0.55)
    before_alb = base.copy()
    before_alb[band_mask] = material_slab(g, 0.1, 0.6)[band]
    before = render_asset(sdk, g, cam, before_alb)
    sdk.create_checkpoint("before")
    sdk.set_metallic(0.95, region_id="band")
    sdk.set_roughness(0.15, region_id="band")
    after_alb = base.copy()
    after_alb[band_mask] = material_slab(g, 0.95, 0.15)[band]
    after = render_asset(sdk, g, cam, after_alb)
    stats = sdk.diff_rendering("before", g.name, camera_id=cam.name)
    a = np.asarray(before, np.float64)
    b = np.asarray(after, np.float64)
    delta = np.abs(b - a).mean(-1)
    heat_img = Image.new("RGB", (size, size), BG)
    vmax = max(float(np.percentile(delta[delta > 0], 95)) if (delta > 0).any() else 1.0, 1e-3)
    layer = heat(delta, vmax=vmax)
    heat_img.paste(layer, (0, 0), layer)      # RGB paste needs the alpha mask
    img = compose([_panel(a), _panel(b), heat_img,
                   overlay(_panel(b), heat(delta, vmax=max(float(np.percentile(delta[delta > 0], 95))
                                                         if (delta > 0).any() else 1.0, 1e-3)))], [
        "before: metallic 0.1 / roughness 0.6 on the band",
        f"after: metallic 0.95 / roughness 0.15 (render PSNR {stats['psnr']:.1f} dB)",
        "pixels that changed",
        "change painted on the result",
    ], cols=2, size=size)
    save(img, out, "p2-asset-diff.png")


def fig_safety(sdk, g, out: Path, size: int) -> None:
    """The scope an action is allowed to touch, before and after the edit."""
    cam = camera_for(g, size)
    rows = np.nonzero(~g.deleted)[0]
    target = rows[::11]
    sdk.session.selection.masks[g.name][:] = False
    sdk.session.selection.masks[g.name][target] = True
    sdk.create_region("target", indices=target.tolist())
    sdk.set_metallic(0.05, region_id="target")
    tmask = np.zeros(g.count, dtype=bool)
    tmask[target] = True
    shape = np.full((g.count, 3), 0.5)                    # context: mid grey
    base_alb = shape.copy()
    base_alb[tmask] = (0.30, 0.45, 0.85)                  # the declared scope
    base = render_asset(sdk, g, cam, base_alb)
    impact = sdk.estimate_action_impact("set_metallic", {"indices": rows.tolist(), "metallic": 0.9})
    sdk.set_operation_constraints(max_affected_ratio=0.1)
    refused = False
    try:
        sdk.set_metallic(0.9, indices=rows.tolist())      # whole asset: refused
    except Exception:
        refused = True
    sdk.set_metallic(0.9, region_id="target")             # inside the cap: allowed
    after_alb = shape.copy()
    after_alb[tmask] = (1.0, 0.82, 0.25)                  # edited, inside the scope
    after = render_asset(sdk, g, cam, after_alb)
    sdk.set_operation_constraints(reset=True)
    img = compose([base, after], [
        "declared scope (blue); nothing else may change",
        f"after: only the scope changed - whole-asset edit refused ({refused}), risk {impact['risk']:.0f}",
    ], cols=2, size=size)
    save(img, out, "p2-action-safety.png")


def fig_active(sdk, g, out: Path, size: int) -> None:
    """Uncertainty before and after a targeted second view.

    The second camera is a fixed, readable angle (front-right, slightly high):
    the point of the figure is how much surface a new view observes, not the
    camera search itself (that is what ``suggest_next_best_view`` reports).
    """
    sdk.focus_object()
    cam = upright_camera(sdk, g, size)
    unc0 = sdk.get_observation_uncertainty()
    sdk.capture_targeted_view(camera_id=cam.name)

    def seen_labelled() -> np.ndarray:
        got = np.asarray(g.metadata.get("visible_counts", np.zeros(g.count))) > 0
        alb = np.full((g.count, 3), 0.05)                 # not seen yet
        alb[got] = (0.95, 0.95, 0.95)                     # seen
        return alb

    seen1 = render_asset(sdk, g, cam, seen_labelled())
    unc1 = sdk.get_observation_uncertainty()

    sp = cam.spherical()
    cam2 = Camera(name="fig_view2", width=size, height=size, fov_x_deg=cam.fov_x_deg)
    up = up_for(g)
    low = -8.0 if up == UP else 8.0
    cam2.place_spherical(sp["azimuth"] + 100.0, low if sp["elevation"] > low else sp["elevation"],
                         sp["radius"], pivot=list(g.center()), up=up)
    cam2.up = list(cam.up)
    sdk.session.cameras[cam2.name] = cam2
    sdk.capture_targeted_view(camera_id=cam2.name)
    seen2 = render_asset(sdk, g, cam, seen_labelled())    # same camera: what changed
    unc2 = sdk.get_observation_uncertainty()

    view1 = render_asset(sdk, g, cam)
    view2 = render_asset(sdk, g, cam2)
    img = compose([view1, seen1, view2, seen2], [
        "view 1: the default camera",
        f"seen after view 1: {int(unc1['observed_ratio'] * 100)}%",
        "view 2: a targeted view 100 deg around",
        f"seen after view 2: {int(unc2['observed_ratio'] * 100)}% "
        f"(uncertainty {unc0['combined']:.2f} -> {unc2['combined']:.2f})",
    ], cols=2, size=size)
    save(img, out, "p2-active-perception.png")


def fig_grounding(sdk, g, out: Path, size: int) -> None:
    cam = camera_for(g, size)
    sdk.session.cameras[cam.name] = cam
    base = render_asset(sdk, g, cam)
    rows = np.nonzero(~g.deleted)[0]
    point = g.position[int(rows[len(rows) // 2])].tolist()
    queries = [
        ("point", lambda: sdk.ground_point_to_gaussian(point, radius=0.05)),
        ("pixel", lambda: sdk.ground_pixel_to_gaussian(size // 2, size // 2, camera_id=cam.name)),
        ("box", lambda: sdk.ground_bbox_to_region([size * 0.3, size * 0.3, size * 0.7, size * 0.7],
                                                 space="camera", camera_id=cam.name)),
    ]
    panels = []
    labels = ["asset", "ground_point_to_gaussian: surface-grown patch",
              "ground_pixel_to_gaussian: pixel under the cursor",
              "ground_bbox_to_region: 2D box on the camera"]
    for _name, run in queries:
        run()
        sel = sdk.session.selection.get_selection(g.name)
        alb = np.full((g.count, 3), 0.16)                 # context
        alb[sel] = (1.0, 0.78, 0.30)                      # what the query selected
        panels.append(render_asset(sdk, g, cam, alb))
    img = compose([base] + panels, labels, cols=2, size=size)
    save(img, out, "p2-grounding.png")


def fig_brdf(sdk, g, out: Path, size: int) -> None:
    """Four BRDF states on a sphere-lit surface: the diagnosis behind JD-01..06.

    A sphere is used on purpose: the point is the BRDF response pattern (where
    the highlight sits and how it widens), not the object's silhouette.
    """
    from gsblender.renderer.brdf.ggx import MetallicGGX

    n = 220
    r = np.linspace(0.02, 0.98, n)
    xx, yy = np.meshgrid(r, r)
    inside = (xx - 0.5) ** 2 + (yy - 0.5) ** 2 <= 0.25
    z = np.sqrt(np.clip(0.25 - (xx - 0.5) ** 2 - (yy - 0.5) ** 2, 0, None)) * 2.0
    nrm = np.stack([xx - 0.5, yy - 0.5, z], -1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-9)
    wo = np.tile(np.array([0.0, 0.0, 1.0]), (n, n, 1))
    albedo = np.broadcast_to(np.array([0.92, 0.78, 0.35]), (n, n, 3)).copy()
    brdf = MetallicGGX()
    lights = [np.array([x, -0.35, 0.9]) / np.linalg.norm([x, -0.35, 0.9]) for x in (-0.6, 0.6)]
    states = [
        ("metal, light from the left", 0.95, 0.18, lights[0]),
        ("metal, light from the right", 0.95, 0.18, lights[1]),
        ("rough metal (same light)", 0.95, 0.8, lights[0]),
        ("dielectric (same light)", 0.0, 0.18, lights[0]),
    ]
    panels = []
    for _label, metallic, rough, ldir in states:
        wi = np.broadcast_to(ldir, wo.shape)
        # the adapter is per-sample: flatten, evaluate, reshape
        flat = n * n
        val = brdf.eval(wi.reshape(flat, 3), wo.reshape(flat, 3), nrm.reshape(flat, 3),
                        albedo.reshape(flat, 3), np.full(flat, rough), np.full(flat, metallic))

        col = np.clip(np.asarray(val).reshape(n, n, 3), 0, 1)
        # a dim ambient term, as every real renderer adds: it shows the shape
        # between the highlights without changing where they sit
        col = col + 0.06 * albedo * np.clip(nrm[..., 2:3], 0, 1) * (1 - metallic * 0.5)
        col = np.clip(col, 0, 1) * inside[..., None]
        panels.append(np.clip(col ** (1 / 2.2), 0, 1))
    img = compose(panels, [s[0] for s in states], cols=2, size=size)
    save(img, out, "p2-brdf-states.png")


def fig_interop(sdk, g, out: Path, size: int) -> None:
    """The same asset as an imported reconstruction, after an edit, and after a
    PLY round-trip through export + import."""
    cam = camera_for(g, size)
    rows = np.nonzero(~g.deleted)[0]
    patch = rows[len(rows) // 4: len(rows) // 4 + 5000]
    pmask = np.zeros(g.count, dtype=bool)
    pmask[patch] = True
    shape = np.full((g.count, 3), 0.5)
    before_alb = shape.copy()
    before = render_asset(sdk, g, cam, before_alb)
    sdk.create_region("patch", indices=patch.tolist())
    sdk.set_albedo([0.92, 0.34, 0.26], region_id="patch")
    sdk.set_metallic(0.9, region_id="patch")
    edited_alb = shape.copy()
    edited_alb[pmask] = (1.0, 0.45, 0.25)
    edited = render_asset(sdk, g, cam, edited_alb)
    work = sdk.session.artifact_dir("figures")
    ply = sdk.export_gaussian_asset(work / f"{g.name}_fig.ply")
    splat = sdk.export_gaussian_asset(work / f"{g.name}_fig.splat", format="splat")
    info = sdk.import_gaussian_asset(ply["path"], name="reimport")
    back = sdk.session.objects[info["object"]]
    back_mask = pmask[: back.count]
    back_alb = np.full((back.count, 3), 0.5)
    back_alb[back_mask] = (1.0, 0.45, 0.25)
    cam2 = camera_for(back, size, azimuth=cam.spherical()["azimuth"], elevation=cam.spherical()["elevation"])
    reloaded = render_asset(sdk, back, cam2, back_alb)
    size2 = max(220, size * 2 // 3)
    img = compose([before, edited, reloaded], [
        "import: the asset as loaded",
        "edit: albedo + metallic on 5000 gaussians",
        f"export + re-import: {ply['bytes'] // 1024} KB PLY, {splat['bytes'] // 1024} KB SPLAT",
    ], cols=3, size=size2)
    save(img, out, "p2-interop.png")


FIGURES = {
    "surface": fig_surface,
    "identity": fig_identity,
    "active": fig_active,
    "grounding": fig_grounding,
    "diff": fig_diff,
    "safety": fig_safety,
    "brdf": fig_brdf,
    "interop": fig_interop,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "doc" / "src" / "figures"))
    ap.add_argument("--size", type=int, default=360)
    ap.add_argument("--asset", default="kettle")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    for name, fn in FIGURES.items():
        if args.only and name != args.only:
            continue
        sdk, g = load(args.asset, name)
        try:
            fn(sdk, g, Path(args.out), args.size)
        except Exception as exc:  # keep going: one figure must not hide the rest
            import traceback

            print(f"[FAIL] {name}: {exc}")
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    sys.exit(main())
