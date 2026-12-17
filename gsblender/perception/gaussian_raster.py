"""Software gaussian rasterizer.

A depth-aware, visibility-aware Gaussian splat projector used by the
*standalone* (non-Blender) backend.  It is not meant to beat a CUDA splatter —
it is meant to be *predictable* and to hand back everything an agent needs:

- standard alpha-composited colour (evaluated with spherical harmonics),
- an integer **Gaussian ID map** (``-1`` = background) so that
  *pixel <-> Gaussian* correspondence is exact,
- per-pixel accumulated alpha / depth, and
- per-gaussian visible pixel counts used for selection and coverage statistics.

Compositing is front-to-back in linear light: each pixel accumulates
``T * a * c`` and multiplies its transmittance by ``1 - a``, so a near splat
occludes the ones behind it.  The ID map still keeps the nearest strongly
covering gaussian.  Only the bounding block of each gaussian is touched, so the
cost scales with on-screen area.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from gsblender.core.gaussian import GaussianObject
from gsblender.perception.camera import Camera

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
SH_C3 = (
    -0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
    -0.4570457994644658, 1.445305721320277, -0.5900435899266435,
)
ALPHA_CUTOFF = 2.0 / 255.0
#: Scatter the splat accumulation on the GPU when a device is available.
#: Measured 3.4x *slower* than numpy on a 137k-splat, 512x512 render: the loop
#: issues one tiny scatter per 64x64 tile (thousands of kernel launches plus a
#: device->host copy each), which outweighs the arithmetic.  Kept as a switch
#: for hardware where the offload wins, off by default.
GPU_SPLAT = os.environ.get("GSBLENDER_GPU_SPLAT", "0") in ("1", "true", "on")
TILE = 64
ID_MIN_ALPHA = 0.08


def eval_sh(sh_dc: np.ndarray, sh_rest: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Evaluate SH colour (linear RGB, >= 0) for unit ``directions`` (N, 3).

    ``sh_rest`` may be empty (degree 0); channel-major layout as produced by
    :class:`GaussianObject`.
    """
    result = SH_C0 * np.asarray(sh_dc, dtype=np.float64)
    if sh_rest is None or sh_rest.size == 0:
        return np.maximum(result + 0.5, 0.0)
    rest = np.asarray(sh_rest, dtype=np.float64)
    degree = rest.shape[1] // 3
    x, y, z = directions[:, 0], directions[:, 1], directions[:, 2]
    chans = (rest[:, :degree], rest[:, degree:2 * degree], rest[:, 2 * degree:3 * degree])

    def basis(degree):
        rows = [(-SH_C1 * y), (SH_C1 * z), (-SH_C1 * x)]
        if degree > 1:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            rows += [
                SH_C2[0] * xy, SH_C2[1] * yz, SH_C2[2] * (2 * zz - xx - yy),
                SH_C2[3] * xz, SH_C2[4] * (xx - yy),
            ]
        if degree > 2:
            rows += [
                SH_C3[0] * y * (3 * xx - yy), SH_C3[1] * xy * z,
                SH_C3[2] * y * (4 * zz - xx - yy), SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
                SH_C3[4] * x * (4 * zz - xx - yy), SH_C3[5] * z * (xx - yy),
                SH_C3[6] * x * (xx - 3 * yy),
            ]
        return np.stack(rows, axis=1)

    B = basis(degree)
    for ci in range(3):
        result[:, ci] += np.einsum("nk,nk->n", chans[ci], B)
    return np.maximum(result + 0.5, 0.0)


@dataclass
class RenderChannel:
    """Output of one splat pass."""

    color: np.ndarray
    alpha: np.ndarray
    depth: np.ndarray
    gaussian_id: np.ndarray
    visible_counts: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    visible_mask: Optional[np.ndarray] = None


def _ellipse_blocks(mean, var_x, var_y, W, H, radius_sigma):
    """Pixel bounding boxes.

    ``radius_sigma`` may be one truncation radius or one per gaussian (the
    alpha cutoff depends on opacity); the same radius must be used as the
    support of the alpha function, or a splat is cut before its tail ends.
    """
    sigma = np.asarray(radius_sigma, dtype=np.float64)
    if sigma.ndim == 0:
        sigma = np.full(mean.shape[0], float(sigma))
    ex = sigma * np.sqrt(np.maximum(var_x, 1e-12)) + 0.5
    ey = sigma * np.sqrt(np.maximum(var_y, 1e-12)) + 0.5
    x0 = np.clip(np.floor(mean[:, 0] - ex), 0, W - 1).astype(np.int64)
    x1 = np.clip(np.ceil(mean[:, 0] + ex), 0, W - 1).astype(np.int64)
    y0 = np.clip(np.floor(mean[:, 1] - ey), 0, H - 1).astype(np.int64)
    y1 = np.clip(np.ceil(mean[:, 1] + ey), 0, H - 1).astype(np.int64)
    on = (mean[:, 0] + ex >= 0) & (mean[:, 0] - ex <= W - 1) & (mean[:, 1] + ey >= 0) & (mean[:, 1] - ey <= H - 1)
    return x0, x1, y0, y1, on


_LAYER_CACHE: Dict[int, Dict[str, Any]] = {}


def clear_layer_caches() -> None:
    _LAYER_CACHE.clear()


def compute_screen_geometry(g, viewmatrix, projmatrix, width: int, height: int, *,
                            radius_sigma: float = 2.5, near: float = 0.01,
                            max_pixel_radius: float = 600.0) -> Dict[str, np.ndarray]:
    """Projection + screen covariance + per-gaussian bounding boxes of a frame."""
    vm = np.asarray(viewmatrix, dtype=np.float64)
    pm = np.asarray(projmatrix, dtype=np.float64)
    n = g.count
    pos = g.position.astype(np.float64)
    active = ~g.deleted
    tcam = pos @ vm[:3, :3].T + vm[:3, 3]
    z = tcam[:, 2]
    in_front = (z < -near) & active
    fx = pm[0, 0]
    fy = pm[1, 1]
    safe_z = np.where(np.abs(z) > 1e-6, z, -1e-6)
    J = np.zeros((n, 2, 3))
    # ``J`` maps camera space to NDC.  The camera looks down -Z, so the
    # perspective divide is by ``-z``; using ``z`` here mirrored the image
    # horizontally (world +X landed left of the centre).
    J[:, 0, 0] = -fx / safe_z
    J[:, 0, 2] = fx * tcam[:, 0] / safe_z ** 2
    J[:, 1, 1] = fy / safe_z
    J[:, 1, 2] = -fy * tcam[:, 1] / safe_z ** 2
    W = vm[:3, :3]
    cov = g.covariance_cached()
    cov_c = np.einsum("ij,njk,lk->nil", W, cov, W)
    cov2 = J @ cov_c @ np.transpose(J, (0, 2, 1))
    # ``cov2`` is in NDC².  The pixel mean below scales by width/2 and
    # height/2, so the covariance must be scaled by the same factors before it
    # is used as a pixel-space conic; otherwise every splat collapses to the
    # 0.3 px low-pass and the image reads as a point cloud.
    sx = float(width) * 0.5
    sy = float(height) * 0.5
    # 0.3 px² is the 3DGS anti-alias low-pass and the minimum thickness that
    # keeps an edge-on 2DGS disk from collapsing to a zero-area line.
    var_x = np.maximum(cov2[:, 0, 0] * sx * sx + 0.3, 1e-6)
    var_y = np.maximum(cov2[:, 1, 1] * sy * sy + 0.3, 1e-6)
    cov_xy = cov2[:, 0, 1] * sx * sy
    xn = -fx * tcam[:, 0] / safe_z
    yn = fy * tcam[:, 1] / safe_z
    mean = np.stack([(xn * 0.5 + 0.5) * width, (0.5 - yn * 0.5) * height], axis=1)
    # The support of a gaussian ends where its alpha reaches ALPHA_CUTOFF, not
    # at a fixed 2.5 sigma: a bright splat needs ~3.3 sigma, and cutting at 2.5
    # gave every silhouette a hard edge.  Keep the caller's radius as a floor.
    opacity = np.clip(g.opacity.astype(np.float64), 1e-6, 1.0)
    sigma_cut = np.sqrt(2.0 * np.log(np.maximum(opacity / ALPHA_CUTOFF, 1.0 + 1e-9)))
    sigma = np.maximum(float(radius_sigma), sigma_cut)
    x0, x1, y0, y1, on = _ellipse_blocks(mean, var_x, var_y, width, height, sigma)
    rad = sigma * np.sqrt(np.maximum(var_x + var_y, 0))
    on &= (np.abs(xn) <= 1.3) & (np.abs(yn) <= 1.3) & in_front & (rad < max_pixel_radius)
    det = np.maximum(var_x * var_y - cov_xy ** 2, 1e-12)
    return {
        "position": pos, "z": z, "mean": mean, "opacity": g.opacity.astype(np.float64),
        "conic": (var_y / det, -cov_xy / det, var_x / det),
        "var_x": var_x, "var_y": var_y,
        "x0": x0, "x1": x1, "y0": y0, "y1": y1,
        "idxs": np.nonzero(on)[0],
        "depth_over_z": -tcam[:, 2],
    }


def _visibility_channel(geo: Dict[str, np.ndarray], n: int, width: int, height: int,
                        radius_sigma: float = 2.5) -> RenderChannel:
    """Coverage-only result, without compositing or SH evaluation.

    ``visible_counts`` keeps the meaning of the full path (pixels the splat
    actually painted) but is decided per footprint instead of per pixel: the
    alpha at the footprint's own bounding box is evaluated through the
    conic (the same quadratic the full path uses) and compared with the
    cutoff.  On a 338k-splat asset this agrees with the full raster on every
    gaussian it marks visible (a few hundred pixels' worth of border cases are
    extra).  ``alpha`` is the union of the footprints: the pixels any gaussian
    could touch.
    """
    # one count per gaussian (0 where nothing projects): the full path fills it
    # through ``np.bincount``, this one as a mask, but both are indexed by the
    # object's rows so a reader can add frame to frame
    counts = np.zeros(n, dtype=np.int64)
    idxs = geo["idxs"]
    if idxs.size:
        c00, c01, c11 = geo["conic"]
        mx, my = geo["mean"][idxs, 0], geo["mean"][idxs, 1]
        x0, x1 = geo["x0"][idxs], geo["x1"][idxs]
        y0, y1 = geo["y0"][idxs], geo["y1"][idxs]
        # closest point of the (image-clipped) box to the footprint centre
        cx = np.clip(mx, np.maximum(x0, 0), np.minimum(x1, width - 1))
        cy = np.clip(my, np.maximum(y0, 0), np.minimum(y1, height - 1))
        dx, dy = cx - mx, cy - my
        anis = c00[idxs] * dx ** 2 + 2 * c01[idxs] * dx * dy + c11[idxs] * dy ** 2
        ok = geo["opacity"][idxs] * np.exp(-0.5 * np.maximum(anis, 0.0)) >= ALPHA_CUTOFF
        counts[idxs[ok]] = 1
    # union of the footprints over the image, in transposed (x, y) working
    # arrays so one 2-D difference image covers both axes
    dw = np.zeros((width + 1, width + 1), dtype=np.int32)
    dh = np.zeros((height + 1, height + 1), dtype=np.int32)
    if idxs.size:
        xa, ya = np.clip(geo["x0"][idxs], 0, width - 1), np.clip(geo["y0"][idxs], 0, height - 1)
        xb, yb = np.clip(geo["x1"][idxs] + 1, 0, width), np.clip(geo["y1"][idxs] + 1, 0, height)
        np.add.at(dw, (xa, ya), 1)
        np.add.at(dw, (xb, ya), -1)
        np.add.at(dh, (xa, yb), 1)
        np.add.at(dh, (xb, yb), -1)
    cover = np.cumsum(np.cumsum(dw + dh, axis=0), axis=1) > 0
    return RenderChannel(np.zeros((0, 0, 3)), cover[:width, :height].T.astype(np.float32),
                         np.zeros((0, 0), np.float32), np.zeros((0, 0), np.int64), counts)


def _over_tile(px, py, a, colors, depth, tx: int, ty: int, tx1: int, ty1: int):
    """Front-to-back "over" composite of one tile's splat-pixel pairs.

    ``a`` and ``colors`` are one entry per pair; ``depth`` is the positive
    camera distance.  The pairs arrive grouped by splat, so they are sorted by
    pixel first and depth second before the transmittance is accumulated.
    Returns premultiplied colour and accumulated alpha for the tile.
    """
    w = tx1 - tx
    h = ty1 - ty
    li = (py - ty) * w + (px - tx)
    order = np.lexsort((depth, li))  # pixel primary, then near -> far
    li = li[order]
    a = np.clip(a[order], 0.0, 1.0)
    colors = colors[order]
    starts = np.flatnonzero(np.r_[True, li[1:] != li[:-1]])
    log_t = np.log(np.maximum(1.0 - a, 1e-8))
    cumulative = np.cumsum(log_t)
    sizes = np.diff(np.r_[starts, len(li)])
    base = np.repeat(cumulative[starts] - log_t[starts], sizes)
    # transmittance before this splat: product of (1-a) earlier in the pixel
    t_before = np.exp(cumulative - log_t - base)
    contrib = t_before * a
    colour = np.zeros((w * h, 3), dtype=np.float64)
    np.add.at(colour, li, contrib[:, None] * colors)
    last = np.r_[starts[1:] - 1, len(li) - 1]
    alpha = np.zeros(w * h, dtype=np.float64)
    alpha[li[last]] = 1.0 - np.exp(cumulative[last] - base[last])
    return colour.reshape(h, w, 3), alpha.reshape(h, w)


def rasterize(
    gaussians: GaussianObject,
    viewmatrix: np.ndarray,
    projmatrix: np.ndarray,
    width: int,
    height: int,
    *,
    near: float = 0.01,
    radius_sigma: float = 2.5,
    colors: Optional[np.ndarray] = None,
    background=None,
    pass_gaussian_id: bool = True,
    max_pixel_radius: float = 600.0,
    opacity_scale: float = 1.0,
    visibility_only: bool = False,
    composite: str = "over",
    reduce=None,
) -> RenderChannel:
    """Splat ``gaussians`` through ``viewmatrix`` / ``projmatrix`` (both 4x4).

    ``colors`` overrides SH evaluation (N, 3) — used for albedo / roughness /
    metallic / normal AOV passes.  Returns linear-light colour; callers apply
    their own tone mapping.

    ``reduce`` replaces the image with a per-tile composite: it is called as
    ``reduce(alpha, x, y, colours)`` for every tile (absolute pixel
    coordinates, that tile's splats) and the shape is free to composite the
    caller's picture itself -- which is how ``render_aov.render_albedo_frame``
    measures a candidate without the shared frame getting in the way.  The
    image buffers then stay empty.

    ``visibility_only`` stops after the screen-space projection: the result
    carries only ``visible_counts`` (whose projected ellipses reach the
    image), which is all coverage statistics need; compositing and the SH
    evaluation of a 338k-splat frame cost most of the render time and are
    skipped.  ``color``/``alpha``/``gaussian_id`` are empty in that mode.

    ``composite`` is ``"over"`` (default, front-to-back alpha compositing, so
    near splats occlude far ones) or ``"additive"`` (the historical union
    accumulator kept for diagnostics and the GPU tile kernel).
    """
    if composite not in ("over", "additive"):
        raise ValueError(f"composite must be 'over' or 'additive', got {composite!r}")
    vm = np.asarray(viewmatrix, dtype=np.float64)
    pm = np.asarray(projmatrix, dtype=np.float64)
    if background is None:
        bg = np.zeros((3,))
    else:
        bg = np.asarray(background, dtype=np.float64).reshape(3)
    g = gaussians
    n = g.count
    if n == 0:
        return RenderChannel(np.zeros((height, width, 3)) + bg, np.zeros((height, width), np.float32),
                             np.zeros((height, width), np.float32), np.full((height, width), -1, np.int64),
                             np.zeros(0, dtype=np.int64))
    if isinstance(viewmatrix, Camera):
        # accept a Camera directly; the projection from its own matrix is used
        camera = viewmatrix
        viewmatrix, projmatrix = camera.viewmatrix, camera.projection
    service = g.render_service
    if service is not None:
        geo = service.geometry(g, viewmatrix, projmatrix, width, height, radius_sigma)
    else:
        geo = compute_screen_geometry(g, vm, pm, width, height, radius_sigma=radius_sigma,
                                      near=near, max_pixel_radius=max_pixel_radius)
    counts = np.zeros(n, dtype=np.int64)
    idxs = geo["idxs"]
    if visibility_only:
        return _visibility_channel(geo, n, width, height, radius_sigma=radius_sigma)
    if idxs.size == 0 and reduce is not None:
        # no splat reaches the frame: a reduction sees an empty pass
        return RenderChannel(np.zeros((height, width, 3)), np.zeros((height, width), np.float32),
                             np.zeros((height, width), np.float32), np.full((height, width), -1, np.int64),
                             np.zeros(0, dtype=np.int64))
    if idxs.size == 0:
        return RenderChannel(np.zeros((height, width, 3)) + bg, np.zeros((height, width), np.float32),
                             np.zeros((height, width), np.float32), np.full((height, width), -1, np.int64),
                             counts)
    # per-frame values (cheap views into the cached geometry)
    pos = geo["position"]
    z = geo["z"]
    mean = geo["mean"]
    c00, c01, c11 = geo["conic"]
    x0, x1, y0, y1 = geo["x0"], geo["x1"], geo["y0"], geo["y1"]
    alpha = np.clip(g.opacity.astype(np.float64) * opacity_scale, 0.0, 1.0)
    if colors is not None:
        # always a private (n, 3) buffer: the tile loop reads it again and
        # again, and a buffer that broadcast to (n, n) gave splats other splats'
        # colours as rows were replaced
        col = np.array(colors, dtype=np.float64, copy=True)
        if col.size == n * 3:
            col = col.reshape(n, 3)
        if col.ndim == 1:
            col = np.repeat(col.reshape(1, -1) if col.size in (1, 3) else col.reshape(-1, 1), n, axis=0)
        if col.shape[1] == 1:
            col = np.repeat(col, 3, axis=1)
    else:
        d = pos - vm[:3, 3][None]
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        col = eval_sh(g.sh_dc, g.sh_rest, d)
    # --- Contribution splatting.
    # All per-pixel work is done per *tile*: only splats whose bounding box
    # intersects the tile are (re)projected, which keeps the running set small
    # instead of materialising every splat-pixel pair at once.
    colbuf = np.zeros((height, width, 3), dtype=np.float64)  # premultiplied colour
    alpha_img = np.zeros((height, width), dtype=np.float64)  # union coverage
    depthbuf = np.full((height, width), np.inf)
    idbuf = np.full((height, width), -1, dtype=np.int64)
    z_s = -z[idxs]  # camera-space -z = distance
    order = idxs[np.argsort(-z_s)]  # far -> near
    o_x0, o_x1, o_y0, o_y1 = x0[order], x1[order], y0[order], y1[order]
    tile = int(TILE)
    for ty in range(0, height, tile):
        ty1 = min(height, ty + tile)
        for tx in range(0, width, tile):
            tx1 = min(width, tx + tile)
            sel = (o_x1 >= tx) & (o_x0 <= tx1 - 1) & (o_y1 >= ty) & (o_y0 <= ty1 - 1)
            if not sel.any():
                continue
            sid = order[sel]
            bx0 = np.maximum(x0[sid], tx)
            bx1 = np.minimum(x1[sid], tx1 - 1)
            by0 = np.maximum(y0[sid], ty)
            by1 = np.minimum(y1[sid], ty1 - 1)
            wids = (bx1 - bx0 + 1).astype(np.int64)
            hids = (by1 - by0 + 1).astype(np.int64)
            cnt = wids * hids
            if int(cnt.sum()) == 0:
                continue
            starts = np.cumsum(cnt) - cnt
            pid = np.repeat(np.arange(len(sid)), cnt)
            flat = np.arange(int(cnt.sum())) - np.repeat(starts, cnt)
            src = sid[pid]
            # index in the order the arrays were built: x fastest, y by row;
            # the repeat counts are the same per splat, so the row is
            # ``flat // wids`` (not ``flat // w``)
            px = np.repeat(bx0, cnt) + flat % np.repeat(wids, cnt)
            py = np.repeat(by0, cnt) + flat // np.repeat(wids, cnt)
            dx = px - mean[src, 0]
            dy = py - mean[src, 1]
            anis = c00[src] * dx * dx + 2 * c01[src] * dx * dy + c11[src] * dy * dy
            # exact projected covariance: anisotropic ellipses, oriented by
            # the gaussian's own rotation
            power = anis
            a = alpha[src]
            a *= np.exp(-0.5 * power, out=power)
            a = np.multiply(a, 1.0, out=power)
            keep = a >= ALPHA_CUTOFF
            src, px, py, a = src[keep], px[keep], py[keep], a[keep]
            if src.size == 0:
                continue
            counts += np.bincount(src, minlength=n)
            li = (py - ty) * (tx1 - tx) + (px - tx)
            yy = ty + li // (tx1 - tx)
            xx = tx + li % (tx1 - tx)
            if reduce is not None:
                # the caller composites this tile itself (a per-candidate
                # reduction); pixel coordinates are absolute
                reduce(a, px, py, col[src])
                continue
            if composite == "additive":
                # historical union accumulator; the GPU tile kernel implements
                # this form, not the front-to-back one
                from gsblender.core import gpu as _gpu

                acc = _gpu.splat_accumulate_tile(a, xx, yy, col[src], width, height) if GPU_SPLAT else None
                if acc is not None:
                    t_col, t_a = acc
                    # the tile result covers the splats' own bounding box
                    by0, bx0 = int(yy.min()), int(xx.min())
                    colbuf[by0:by0 + t_col.shape[0], bx0:bx0 + t_col.shape[1]] += t_col
                    alpha_img[by0:by0 + t_a.shape[0], bx0:bx0 + t_a.shape[1]] += t_a
                else:
                    np.add.at(alpha_img, (yy, xx), a)
                    for ci in range(3):
                        np.add.at(colbuf, (yy, xx, ci), a * col[src, ci])
            else:
                # every pixel belongs to exactly one tile, so a tile-local
                # front-to-back pass sees all its contributors
                tile_color, tile_alpha = _over_tile(
                    px, py, a, col[src], -z[src], tx, ty, tx1, ty1)
                colbuf[ty:ty1, tx:tx1] += tile_color
                alpha_img[ty:ty1, tx:tx1] = tile_alpha
            # nearest splat strong enough to own the pixel.  The buffers hold
            # image rows like the colour (rows are flipped once at the end),
            # and a splat spanning a tile border is re-evaluated in every tile,
            # so the nearest candidate at a pixel is decided against what the
            # earlier tiles already wrote -- not by the order of this tile's
            # own sort.
            hit = a > ID_MIN_ALPHA
            if hit.any():
                hp = li[hit]
                hy, hx = ty + hp // (tx1 - tx), tx + hp % (tx1 - tx)
                zd = -z[src[hit]]
                ry = height - 1 - hy
                prev = depthbuf[ry, hx]
                better = ~(prev <= zd)  # inf (empty) and farther splats lose
                depthbuf[ry[better], hx[better]] = zd[better]
                idbuf[ry[better], hx[better]] = src[hit][better]
    # camera-space distance, stored bottom-up like the colour and flipped once
    depth_vis = np.where(np.isfinite(depthbuf), depthbuf, 0.0)[::-1].astype(np.float32)
    if composite == "additive":
        # a fully covered pixel is opaque: the accumulated colour must not keep
        # growing with the number of splats behind it
        over = alpha_img > 1.0
        if over.any():
            colbuf[over] /= alpha_img[over, None]
    a_out = np.clip(alpha_img, 0.0, 1.0).astype(np.float32)
    # colour is premultiplied by a_out; callers that want straight colour divide
    # by alpha (and stay safe in unobserved pixels), compositing is `color + (1-a)*bg`.
    final = colbuf + (1.0 - a_out)[..., None] * bg
    alpha_img = a_out
    if not pass_gaussian_id:
        idbuf = np.full_like(idbuf, -1)
    # (0, 0) of the buffers is the bottom-left corner (clip-space y up); every
    # consumer (ImageIO, PNG/EXR writers, np.repeat on rows) treats row 0 as the
    # top, so flip once, here, instead of in each caller
    if reduce is not None:
        # the image never held the reduction: only the maps that come out of
        # the pass itself are reported
        return RenderChannel(np.zeros((height, width, 3)), alpha_img[::-1],
                             depth_vis.reshape(height, width),
                             idbuf.reshape(height, width)[::-1], counts)
    return RenderChannel(
        color=final[::-1], alpha=alpha_img[::-1], depth=depth_vis.reshape(height, width),
        gaussian_id=idbuf.reshape(height, width)[::-1], visible_counts=counts,
    )


def project_points(points, viewmatrix, projmatrix, width, height):
    """Project world points to pixel coordinates (u, v) plus camera depth.

    ``projmatrix`` may be a full :func:`~gsblender.core.mathutils.perspective`
    matrix (``[0, 0] = near / right``) or a bare copy of ``Camera.projection``;
    only its first two entries matter, and each backend normalised them
    differently, which is exactly how tool-made figures could end up mirrored.
    The ratio ``[1, 1] / [0, 0]`` is convention free, so the aspect is taken from
    it and the scale from the toolkit's own projection — one answer for both.
    """
    from gsblender.core.mathutils import perspective

    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    ref = perspective(45.0, width, height)
    ratio = float(np.asarray(projmatrix)[1, 1]) / float(np.asarray(projmatrix)[0, 0] or 1.0)
    projmatrix = np.array(ref)
    projmatrix[0, 0] = ref[0, 0]
    projmatrix[1, 1] = ref[0, 0] * ratio
    t = p @ np.asarray(viewmatrix)[:3, :3].T + np.asarray(viewmatrix)[:3, 3]
    z = t[:, 2]
    safe = np.where(np.abs(z) > 1e-6, z, -1e-6)
    # camera looks down -Z: divide by ``-z`` or the image is mirrored across
    # the vertical axis (``compute_screen_geometry`` uses the same convention)
    xn = -np.asarray(projmatrix)[0, 0] * t[:, 0] / safe
    yn = np.asarray(projmatrix)[1, 1] * t[:, 1] / safe
    u = (xn * 0.5 + 0.5) * width
    v = (0.5 - yn * 0.5) * height
    return u, v, -z
