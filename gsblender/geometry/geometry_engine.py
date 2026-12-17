"""Geometry editing (GE-01 ... GE-18).

3DGS gaussians are the only geometry the toolkit owns; 2DGS-specific tools
(disk normal, tangent frame) read/write the same GaussianObject fields plus a
``disk_normal`` array, never forcing a 2DGS covariance structure onto 3DGS.
Only local repair is in scope (the plan explicitly keeps geometry editing
minimal): fix orientation, detect inconsistency, check coverage.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from gsblender.core.gaussian import (
    GaussianObject, mat_to_quat_batch, matrix_to_quat_wxyz, quat_wxyz_to_matrix,
    rodrigues_to_mat_batch,
)
from gsblender.core.mathutils import normalize, rotation_axis_angle
from gsblender.core.pointcloud import knn
from gsblender.core.results import GSBlenderError


def _coverage_summary(cov: Dict[str, Any]) -> Dict[str, float]:
    keys = ("solid_fraction", "empty_fraction", "mean_alpha")
    return {k: float(cov.get(k, 0.0)) for k in keys}


def _rotation_to_z(normals: np.ndarray) -> np.ndarray:
    """wxyz quaternions taking the local +Z axis onto each unit ``normal``."""
    tgt = np.asarray(normals, dtype=np.float64)
    tgt = tgt / np.maximum(np.linalg.norm(tgt, axis=1, keepdims=True), 1e-12)
    z = np.zeros_like(tgt)
    z[:, 2] = 1.0
    c = np.clip(np.sum(z * tgt, axis=1), -1.0, 1.0)
    axis = np.cross(z, tgt)
    s = np.linalg.norm(axis, axis=1)
    axis = np.where(s[:, None] > 1e-9, axis / np.maximum(s[:, None], 1e-9), np.array([1.0, 0.0, 0.0]))
    half = np.arccos(c) * 0.5
    return np.stack([np.cos(half), axis[:, 0] * np.sin(half), axis[:, 1] * np.sin(half),
                     axis[:, 2] * np.sin(half)], axis=1)


def _fvec(v) -> List[float]:
    """A vector as JSON-safe floats."""
    return [float(x) for x in np.asarray(v, dtype=np.float64).reshape(-1)]


class GeometryEngine:
    def __init__(self, session):
        self.session = session
        #: actions whose edit is currently running (nested edits inherit them)
        self._running_approved: list = []

    # ------------------------------------------------------------ plumbing
    def _resolve(self, object_id, region_id, indices):
        if object_id is None and region_id is not None:
            # a region name alone names its object: resolve it rather than
            # falling back to whatever object happens to be active
            for oname, rset in self.session.regions.items():
                if rset.exists(region_id):
                    object_id = oname
                    break
        g = self.session.get(object_id)
        if region_id is not None:
            rs = self.session.regions.get(g.name)
            if rs is None:
                raise GSBlenderError(f"object {g.name!r} has no regions", code="no_regions")
            return g, np.nonzero(rs.mask(region_id))[0]
        return g, self.session.selection.indices(g.name, indices)

    def _pending_token(self, action: str) -> Optional[str]:
        pending = getattr(self.session, "pending_approval", None)
        if pending and getattr(self.session, "pending_approval_action", None) == action:
            self.session.pending_approval = None
            self.session.pending_approval_action = None
            return pending
        return None

    def _edit(self, action: str, target: str, idx: np.ndarray, fn, object_id: Optional[str] = None,
              before: Optional[Dict[str, Any]] = None, *, pose: bool = False) -> Dict[str, Any]:
        # the safety layer can refuse the edit before anything is touched; a
        # destructive call may arrive with an approval token (``approval=``)
        # a destructive edit may arrive under an approval handed down by
        # ``execute_action``; nested edits inherit it (``running_approved``),
        # which is only true while *another* edit is on the stack
        self.session.control.gate_edit(action, object_id or self.session.active_object)
        token = self._pending_token(action)
        # no outer call handed one down: if this tool itself was granted one it
        # stands on it; only a token that exists is spent
        name = object_id or self.session.active_object
        claimed = token is None and not self.session.safety.running_approved
        if claimed:
            token = self.session.safety.claim_approval(action, name)
        guard_args = {"indices": np.asarray(idx)}
        if name is not None:
            # the guard must look at the object the edit was resolved on, not
            # at whatever happens to be active
            guard_args["object_id"] = name
        safety = self.session.safety
        if safety.is_destructive(action) and token is None and not safety.running_approved:
            # nothing was granted for this direct call
            safety.refuse_without_approval(action, guard_args, name)
        safety.guard(action, guard_args, token, inherited=bool(safety.running_approved), target=name,
                     pose=pose)
        if before is None:
            before = self.session.actions.snapshot()
        self.session.safety.running_approved.append(action)
        try:
            out = fn()
        except Exception:
            from gsblender.history.actions import _set_field

            for oid, snap in before.items():
                gg = self.session.objects.get(oid)
                if gg is None:
                    continue
                for f, v in snap.items():
                    if v is not None:
                        _set_field(gg, f, v.copy())
            raise
        finally:
            self.session.safety.running_approved.pop()
        rec = self.session.actions.commit(action, target, {"indices": idx}, before, indices=idx)
        out["action_id"] = rec.action_id
        out["state_version"] = self.session.version
        return out

    # ------------------------------------------------------- GE-01 .. GE-10
    def set_position(self, position, indices=None, object_id: Optional[str] = None,
                     region_id: Optional[str] = None, delta: bool = False) -> Dict[str, Any]:
        """GE-01: set (or offset) gaussian positions."""
        g, idx = self._resolve(object_id, region_id, indices)
        pos = np.asarray(position, dtype=np.float64).reshape(-1, 3)

        def fn():
            p = np.array(g.position)
            if delta:
                p[idx] += pos
            else:
                p[idx] = pos if len(pos) == 1 else pos
            g.position = p
            return {"updated": int(len(idx))}

        return self._edit("set_position", region_id or g.name, idx, fn)

    def set_rotation(self, quaternion=None, euler_deg=None, indices=None, object_id: Optional[str] = None,
                     region_id: Optional[str] = None, delta: bool = False) -> Dict[str, Any]:
        """GE-02: set gaussian orientation (quaternion wxyz or XYZ euler degrees)."""
        g, idx = self._resolve(object_id, region_id, indices)
        if euler_deg is not None:
            from gsblender.core.mathutils import euler_zyx_deg

            R = euler_zyx_deg(np.asarray(euler_deg, float))
            q = matrix_to_quat_wxyz(R[None])[0]
        elif quaternion is not None:
            # wxyz everywhere: the documented API, GaussianObject.rotation and PLY
            q = np.asarray(quaternion, float).reshape(-1)
        else:
            raise GSBlenderError("provide quaternion or euler_deg", code="bad_args")
        q = q / max(np.linalg.norm(q), 1e-12)

        def fn():
            if delta:
                # rotate about a world axis: R_new = R_delta @ R_current
                # (dq @ R would apply the delta about the gaussian's own axis)
                if q.size != 4:
                    raise GSBlenderError("a quaternion needs 4 components", code="bad_args")
                dq = quat_wxyz_to_matrix(q[None])              # (1, 3, 3)
                R = quat_wxyz_to_matrix(g.rotation[idx].astype(np.float64))  # (k, 3, 3)
                newR = dq @ R
                g.rotation[idx] = matrix_to_quat_wxyz(newR).astype(np.float32)
            else:
                if q.size != 4:
                    raise GSBlenderError("a quaternion needs 4 components", code="bad_args")
                g.rotation[idx] = q
            return {"updated": int(len(idx)), "quaternion": q.tolist()}

        return self._edit("set_rotation", region_id or g.name, idx, fn)

    def set_scale(self, scale, indices=None, object_id: Optional[str] = None,
                  region_id: Optional[str] = None, relative: bool = False) -> Dict[str, Any]:
        """GE-03: set (absolute or relative) gaussian scale."""
        g, idx = self._resolve(object_id, region_id, indices)
        s = np.asarray(scale, dtype=np.float64).reshape(-1)
        if s.size == 1:
            s = np.repeat(s, 3)
        if s.size != 3:
            raise GSBlenderError("scale must be a scalar or [sx, sy, sz]", code="bad_args")

        def fn():
            arr = np.array(g.scale)
            arr[idx] = np.maximum(arr[idx] * s if relative else s, 1e-9)
            g.scale = arr
            return {"updated": int(len(idx)), "scale": s.tolist()}

        return self._edit("set_scale", region_id or g.name, idx, fn)

    def set_opacity(self, opacity, indices=None, object_id: Optional[str] = None,
                    region_id: Optional[str] = None, relative: bool = False) -> Dict[str, Any]:
        """GE-04."""
        g, idx = self._resolve(object_id, region_id, indices)

        def fn():
            arr = np.array(g.opacity)
            arr[idx] = np.clip(arr[idx] * opacity if relative else opacity, 0, 1)
            g.opacity = arr
            return {"updated": int(len(idx)), "opacity": float(opacity)}

        return self._edit("set_opacity", region_id or g.name, idx, fn)

    def set_normal(self, normals, indices=None, object_id: Optional[str] = None,
                   region_id: Optional[str] = None) -> Dict[str, Any]:
        """GE-05: write surface normals (also stores ``disk_normal`` for 2DGS)."""
        g, idx = self._resolve(object_id, region_id, indices)
        n = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        if len(n) == 1:
            n = np.repeat(n, len(idx), axis=0)

        def fn():
            nrm = g.ensure_normal().copy()
            nrm[idx] = normalize(n)
            g.normal = nrm
            g.normal_estimated = False
            return {"updated": int(len(idx))}

        return self._edit("set_normal", region_id or g.name, idx, fn)

    def transform_region(self, region_id: str, translation=None, rotation_deg=None, scale=None,
                         pivot=None, object_id: Optional[str] = None) -> Dict[str, Any]:
        """GE-06: rigid transform of a whole region around its pivot."""
        g = self.session.get(object_id)
        rs = self.session.regions.get(g.name)
        if rs is None:
            raise GSBlenderError(f"object {g.name!r} has no regions", code="no_regions")
        idx = np.nonzero(rs.mask(region_id))[0]
        if len(idx) == 0:
            return {"region": region_id, "updated": 0}
        if pivot is None:
            pivot = g.position[idx].mean(0)
        pivot = np.asarray(pivot, float)
        M = np.eye(4)
        if rotation_deg is not None:
            # accept the documented XYZ euler in degrees -- [rx, ry, rz] or a
            # scalar (Z only) -- and also an explicit axis+angle [ax, ay, az, deg]
            r = np.atleast_1d(np.asarray(rotation_deg, float)).ravel()
            if r.size == 4:
                R = rotation_axis_angle(r[:3], np.deg2rad(float(r[3])))
            elif r.size in (1, 3):
                from gsblender.core.mathutils import euler_zyx_deg

                R = euler_zyx_deg(np.zeros(3) if r.size == 1 else r)
            else:
                raise GSBlenderError(
                    "rotation_deg must be [rx, ry, rz], a Z angle, or [axis_x, axis_y, axis_z, deg]",
                    code="bad_args")
            M[:3, :3] = R
        if scale is not None:
            M[:3, :3] = M[:3, :3] * float(scale)
        M[:3, 3] = pivot - M[:3, :3] @ pivot + (np.asarray(translation, float) if translation is not None else 0.0)

        def fn():
            g.apply_transform(M, idx)
            # keep the material region aligned with the moved geometry
            if rs is not None and region_id in rs.material:
                reg = rs.material[region_id]
                reg.material_target.setdefault("transform", {}).update(
                    {"matrix": M, "pivot": pivot})
            return {"region": region_id, "updated": int(len(idx)), "matrix": M}

        return self._edit("transform_region", region_id, idx, fn)

    def delete_gaussians(self, indices=None, object_id: Optional[str] = None,
                         region_id: Optional[str] = None) -> Dict[str, Any]:
        """GE-07: mark gaussians deleted (compacted lazily; ids stay stable until then).

        The rows are not removed, only flagged: the flag is part of the record
        so ``undo_action`` brings them back.
        """
        g, idx = self._resolve(object_id, region_id, indices)
        deleted_before = np.array(g.deleted)

        def fn():
            n = g.delete(idx)
            return {"deleted": n, "remaining": int((~g.deleted).sum())}

        action = "delete_gaussians"
        before = self.session.actions.snapshot()
        before[g.name]["_deleted"] = deleted_before
        return self._edit(action, region_id or g.name, idx, fn, object_id=g.name, before=before)

    def delete_gaussians_scored(self, indices=None, object_id: Optional[str] = None,
                                region_id: Optional[str] = None, keep_fraction: Optional[float] = None,
                                score=None) -> Dict[str, Any]:
        """GE-22: delete rows a score selected (a scan repair, a lightening pass).

        Unlike GE-07 this is not the token-guarded "remove what I named": the
        rows were chosen by a classifier from a keep fraction or a score, the
        call reports how many it removed out of how many candidates, and it is
        one ``undo_action`` away.  ``keep_fraction`` and ``score`` are recorded
        with the action so a replay can see why these rows went.
        """
        g, idx = self._resolve(object_id, region_id, indices)
        if len(idx) == 0:
            return {"deleted": 0, "candidates": 0, "remaining": int((~g.deleted).sum())}
        deleted_before = np.array(g.deleted)

        def fn():
            n = g.delete(idx)
            return {"deleted": n, "candidates": int(len(idx)), "remaining": int((~g.deleted).sum()),
                    "keep_fraction": keep_fraction,
                    "score_range": None if score is None else [float(np.min(score)), float(np.max(score))]}

        before = self.session.actions.snapshot()
        before[g.name]["_deleted"] = deleted_before
        return self._edit("delete_gaussians_scored", region_id or g.name, idx, fn, object_id=g.name, before=before)

    def duplicate_gaussians(self, indices=None, object_id: Optional[str] = None, region_id: Optional[str] = None,
                            offset=(0.0, 0.0, 0.0), positions=None,
                            attribute_offsets: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """GE-08: append copies of the selected gaussians (ids of copies = appended tail).

        ``offset`` is one vector added to every copy.  ``positions`` places the
        copies one by one (same order as ``indices``) and replaces ``offset``.
        ``attribute_offsets`` adds per-copy deltas to any copyable attribute --
        ``rotation`` (quaternions), ``scale`` (multiplied), ``opacity`` (added
        then clipped) and ``normal``.  Splat completion needs per-point
        placement; a uniform offset alone leaves the new splats stacked on
        their sources.
        """
        g, idx = self._resolve(object_id, region_id, indices)
        if len(idx) == 0:
            return {"duplicated": 0}

        def fn():
            sub = g.subset(idx)
            n0 = g.count
            if positions is not None:
                pos = np.asarray(positions, dtype=np.float64)
                if pos.shape != (len(idx), 3):
                    raise GSBlenderError(f"positions must be ({len(idx)}, 3), got {pos.shape}", code="bad_shape")
            else:
                pos = sub.position + np.asarray(offset, float)
            g.position = np.concatenate([g.position, pos.astype(np.float32)])
            g.rotation = np.concatenate([g.rotation, sub.rotation])
            g.scale = np.concatenate([g.scale, sub.scale])
            g.opacity = np.concatenate([g.opacity, np.clip(sub.opacity, 0.0, 1.0)])
            g.sh_dc = np.concatenate([g.sh_dc, sub.sh_dc])
            if g.sh_rest.size:
                g.sh_rest = np.concatenate([g.sh_rest, sub.sh_rest])
            g.albedo = np.concatenate([g.albedo, sub.albedo])
            g.roughness = np.concatenate([g.roughness, sub.roughness])
            g.metallic = np.concatenate([g.metallic, sub.metallic])
            if g.normal is not None:
                g.normal = np.concatenate([g.normal, sub.normal])
            tail = slice(n0, n0 + len(idx))
            if attribute_offsets:
                for name, delta in attribute_offsets.items():
                    field = {"rotation_override": "rotation", "scale_override": "scale",
                             "opacity_override": "opacity"}.get(name, name)
                    arr = getattr(g, field, None)
                    if arr is None:
                        raise GSBlenderError(f"cannot offset {field!r}: the asset has no such field", code="bad_field")
                    d = np.asarray(delta, dtype=arr.dtype)
                    try:
                        d = np.broadcast_to(d, arr[tail].shape)
                    except ValueError:
                        raise GSBlenderError(
                            f"{name} offset of shape {d.shape} does not broadcast to {arr[tail].shape}",
                            code="bad_shape") from None
                    updated = arr.copy()
                    if name.endswith("_override"):
                        updated[tail] = d
                    elif name == "scale":
                        updated[tail] = np.maximum(arr[tail] * d, 1e-8)
                    elif name == "opacity":
                        updated[tail] = np.clip(arr[tail] + d, 0.0, 1.0)
                    else:
                        updated[tail] = arr[tail] + d
                    setattr(g, field, updated)
            g.deleted = np.concatenate([g.deleted, np.zeros(len(idx), dtype=bool)])
            from gsblender.core.identity import new_ids, register_duplicates, ensure_lineage

            start = max(int(g.stable_id.max()), -1) + 1 if g.stable_id.size else 0
            g.stable_id = np.concatenate([g.stable_id, new_ids(start, len(idx))])
            old_lin = g.lineage
            g.lineage = np.concatenate([old_lin, np.full((len(idx), old_lin.shape[1]), -1, dtype=np.int64)])
            register_duplicates(g, idx, np.arange(n0, n0 + len(idx)))
            rs = self.session.regions.get(g.name)
            if rs is not None:
                # a copy belongs to whatever its source belonged to
                rs.copies_appended(idx, np.arange(n0, n0 + len(idx)))
            rs = self.session.regions.get(g.name)
            if rs is not None:
                # the copies belong to whatever the sources belonged to
                rs.copies_appended(idx, np.arange(n0, n0 + len(idx)))
            # appended rows change the median splat scale, which sizes the
            # surfel footprint; the rasterizer keys that cache on it and would
            # otherwise keep projecting the copies with the old value
            g.compute_covariance_scale()
            floor = getattr(g, "_flat_radius", None)
            if isinstance(floor, dict):
                floor["n"] = -1
            self.session._bump()
            return {"duplicated": int(len(idx)), "new_ids": [start, start + len(idx) - 1],
                    "row_range": [n0, n0 + len(idx) - 1]}

        out = self._edit("duplicate_gaussians", region_id or g.name, idx, fn)
        return out

    def filter_gaussians(self, predicate: str = "opacity", low: Optional[float] = None, high: Optional[float] = None,
                         action: str = "select", object_id: Optional[str] = None, region_id: Optional[str] = None) -> Dict[str, Any]:
        """GE-09: rule-based filter; ``action`` is ``select``, ``delete`` or ``hide`` (opacity 0)."""
        g = self.session.get(object_id)
        if region_id is not None:
            base = np.nonzero(self.session.regions[g.name].mask(region_id))[0]
        else:
            base = np.nonzero(~g.deleted)[0]
        vals = {
            "opacity": g.opacity,
            "scale": g.scale.max(axis=1),
            "roughness": g.roughness,
            "metallic": g.metallic,
            "luminance": g.albedo @ np.array([0.2126, 0.7152, 0.0722]),
        }.get(predicate)
        if vals is None:
            raise GSBlenderError(f"unknown predicate {predicate!r}", code="bad_predicate")
        keep = np.ones(len(base), dtype=bool)
        if low is not None:
            keep &= vals[base] >= low
        if high is not None:
            keep &= vals[base] <= high
        hit = base[~keep]
        if action == "select":
            m = np.zeros(g.count, dtype=bool)
            m[hit] = True
            self.session.selection.masks[g.name] = m
            return {"filtered": int(len(hit)), "selected": int(m.sum())}
        if action == "delete":
            return self.delete_gaussians(hit, g.name)
        if action == "hide":
            return self.set_opacity(0.0, hit, g.name)
        raise GSBlenderError(f"unknown action {action!r}", code="bad_action")

    def repair_gaussians(self, object_id: Optional[str] = None, max_scale_ratio: float = 600.0,
                         min_opacity: float = 0.005, clamp_scales: bool = True) -> Dict[str, Any]:
        """GE-10: fix NaNs, sub-pixel splats, extreme scales and invisible splats.

        A flat 2DGS surfel *is* the representation, so the "degenerate" scale
        test is only *counted* there (``issues["flat_surfels"]``) and never
        rewrites the disks.  Where a 3DGS ellipse has grown a spike the clamp
        targets its **longest** axis; clamping every axis to ``med * 8`` would
        shorten the legitimate ones and turn an ellipsoid into a flatter one.
        """
        g = self.session.get(object_id)

        def fn():
            issues = {}
            s = np.asarray(g.scale, dtype=np.float64)
            bad = ~np.isfinite(g.position).all(1) | ~np.isfinite(s).all(1) | ~np.isfinite(g.rotation).all(1)
            issues["nonfinite"] = int(bad.sum())
            ratio = s.max(1) / np.maximum(s.min(1), 1e-12)
            flat = ratio > max_scale_ratio
            if getattr(g, "representation", "3DGS").upper() == "2DGS":
                issues["flat_surfels"] = int(flat.sum())
                flat = np.zeros_like(flat)
            issues["degenerate"] = int(flat.sum())
            tiny = s.max(1) < 1e-7
            issues["subpixel"] = int(tiny.sum())
            invisible = g.opacity < min_opacity
            issues["invisible"] = int(invisible.sum())
            if clamp_scales and (flat | tiny).any():
                fixed = s.copy()
                med = float(np.median(fixed[np.isfinite(fixed)]))
                fixed[tiny] = max(med * 1e-3, 1e-8)
                if flat.any():
                    rows = np.nonzero(flat)[0]
                    longest = np.argmax(fixed[rows], axis=1)
                    fixed[rows, longest] = np.minimum(fixed[rows, longest], med * 8)
                g.scale = fixed.astype(np.float32)
            n = g.delete(bad | tiny)
            return {"objects": g.name, "issues": issues, "deleted": int(n), "remaining": int((~g.deleted).sum())}

        return self._edit("repair_gaussians", g.name, np.zeros(0, np.int64), fn, object_id=g.name)

    def _disk_basis(self, g, rows: np.ndarray, normals: np.ndarray) -> Dict[str, np.ndarray]:
        """Scale and rotation for surfel copies: flat in the tangent plane of ``normal``.

        The local frame is (t1, t2, n): the first two axes carry the source's
        in-plane scales (swapped in order if that keeps the disk thinner along
        z), the third is the thinnest axis.
        """
        src_scale = np.asarray(g.scale[rows], dtype=np.float64)
        top2 = np.sort(src_scale, axis=1)[:, 1:]
        if (top2[:, 0] > top2[:, 1]).all():
            top2 = top2[:, ::-1]
        thin = np.maximum(np.minimum(top2.min(axis=1), np.median(np.abs(g.scale))) * 0.2, 1e-7)
        target = np.stack([top2[:, 0], top2[:, 1], thin], axis=1)
        ratio = (target / np.maximum(src_scale, 1e-9)).astype(np.float32)
        rotation = _rotation_to_z(normals)
        return {"scale_ratio": ratio, "rotation": rotation.astype(np.float32)}

    def fill_surface_holes(self, object_id: Optional[str] = None, cameras=None, num_views: int = 24,
                           elevations=None, resolution: int = 768, max_hole_radius: Optional[float] = None,
                           exclusion_regions=None, max_added_ratio: float = 0.5,
                           verify: bool = True) -> Dict[str, Any]:
        """GE-21: append splats where the rendered surface is under-covered.

        The copies inherit the source splat's colour, opacity, scale and
        material and are placed in its tangent plane; the originals are not
        touched.  One action, so one undo removes the fill.  Real openings
        (equivalent radius above ``max_hole_radius``, or a boundary that is not
        one sheet) are reported and left empty.
        """
        from gsblender.geometry.coverage_metrics import measure_surface_coverage
        from gsblender.geometry.surface_completion import fill_surface_holes as _plan

        g = self.session.get(object_id)
        plan = _plan(self.session, object_id=g.name, cameras=cameras, num_views=num_views,
                     elevations=elevations, resolution=resolution, max_hole_radius=max_hole_radius,
                     exclusion_regions=exclusion_regions, max_added_ratio=max_added_ratio)
        cams = list(cameras) if cameras is not None else None
        before = measure_surface_coverage(self.session, cams, object_id=g.name, num_views=num_views,
                                          elevations=elevations, resolution=resolution) if verify else None
        added = int(plan["added"])
        n0 = g.count
        added_rows = list(range(n0, n0))
        if added:
            src = plan["source_rows"]
            # the copies become the splats themselves: they are re-oriented
            # into the tangent plane (disk normal + a thin axis) and their
            # rotation is the quaternion that maps local +Z onto that normal,
            # so a copy renders with the same footprint as its source
            prims = self._disk_basis(g, src, plan["normals"])
            out = self.duplicate_gaussians(indices=src, positions=plan["positions"], object_id=g.name,
                                           attribute_offsets={"scale": prims["scale_ratio"],
                                                              "rotation_override": prims["rotation"]})
            added_rows = list(range(n0, g.count))
            if out.get("duplicated") != added:  # pragma: no cover - defensive
                raise GSBlenderError("duplicate_gaussians appended a different number of rows",
                                     code="inconsistent_state")
        after = measure_surface_coverage(self.session, cams, object_id=g.name, num_views=num_views,
                                         elevations=elevations, resolution=resolution) if verify else None
        return {
            "object": g.name,
            "added": added,
            "source_rows": added and [int(v) for v in plan["source_rows"]],
            "added_rows": [int(v) for v in added_rows],
            "holes": plan["holes"],
            "openings": plan["openings"],
            "spacing": float(plan["spacing"]),
            "max_hole_radius": float(plan["max_hole_radius"]),
            "coverage_before": None if before is None else _coverage_summary(before),
            "coverage_after": None if after is None else _coverage_summary(after),
        }

    # ------------------------------------------------------- GE-11 .. GE-18
    def _ensure_disk(self, g: GaussianObject) -> np.ndarray:
        if g.disk_normal is None:
            if g.representation == "2DGS":
                g.disk_normal = g.ensure_normal().copy()
            else:
                g.disk_normal = g.estimate_normal()
        return g.disk_normal

    def get_disk_normal(self, object_id: Optional[str] = None, region_id: Optional[str] = None) -> Dict[str, Any]:
        """GE-11."""
        g, idx = self._resolve(object_id, region_id, None)
        d = self._ensure_disk(g)[idx]
        return {"object": g.name, "representation": g.representation, "count": int(len(idx)),
                "mean": _fvec(d.mean(0)) if len(idx) else None, "sample": d[:10].tolist()}

    def set_disk_normal(self, normals, indices=None, object_id: Optional[str] = None,
                        region_id: Optional[str] = None) -> Dict[str, Any]:
        """GE-12."""
        g, idx = self._resolve(object_id, region_id, indices)
        n = normalize(np.asarray(normals, dtype=np.float64).reshape(-1, 3))

        def fn():
            self._ensure_disk(g)
            dn = np.array(g.disk_normal)
            dn[idx] = n if len(n) > 1 else n[0]
            g.disk_normal = dn
            # 2DGS: the thinnest gaussian axis must follow the disk normal
            Rs = quat_wxyz_to_matrix(g.rotation[idx].astype(np.float64))
            thin = np.argmin(g.scale[idx], axis=1)
            target = dn[idx]
            for k in range(len(idx)):
                axis = Rs[k][:, thin[k]]
                cur = axis / max(np.linalg.norm(axis), 1e-12)
                c = float(np.clip(np.dot(cur, target[k]), -1, 1))
                if abs(c) < 1:
                    ax = np.cross(cur, target[k])
                    if np.linalg.norm(ax) > 1e-9:
                        R = rotation_axis_angle(ax, np.arccos(c))
                        Rs[k] = R @ Rs[k]
            g.rotation[idx] = matrix_to_quat_wxyz(Rs).astype(np.float32)
            g.normal = None
            return {"updated": int(len(idx))}

        return self._edit("set_disk_normal", region_id or g.name, idx, fn)

    def get_tangent_frame(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                          indices=None) -> Dict[str, Any]:
        """GE-13: tangent frame (n, t1, t2, 2D scale) for 2DGS disks."""
        g, idx = self._resolve(object_id, region_id, indices)
        n = self._ensure_disk(g)[idx]
        helper = np.where(np.abs(n[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 1.0, 0.0]]))
        t1 = normalize(np.cross(n, helper))
        t2 = np.cross(n, t1)
        in_plane = np.sort(g.scale[idx], axis=1)[:, 1:]
        return {
            "object": g.name, "count": int(len(idx)),
            "normals": n[:10].tolist(), "t1": t1[:10].tolist(), "t2": t2[:10].tolist(),
            "disk_scale_mean": _fvec(in_plane.mean(0)) if len(idx) else None,
            "thickness_mean": float(np.sort(g.scale[idx], axis=1)[:, 0].mean()) if len(idx) else None,
        }

    def adjust_disk_scale(self, scale_factor: float = 1.0, indices=None, object_id: Optional[str] = None,
                          region_id: Optional[str] = None) -> Dict[str, Any]:
        """GE-14: scale only the two in-plane axes of each disk."""
        g, idx = self._resolve(object_id, region_id, indices)

        def fn():
            s = np.array(g.scale)
            order = np.argsort(s[idx], axis=1)
            sub = s[idx].copy()
            rows = np.arange(len(idx))
            sub[rows[:, None], order[:, 1:]] *= scale_factor
            s[idx] = sub
            g.scale = s
            return {"updated": int(len(idx)), "scale_factor": scale_factor}

        return self._edit("adjust_disk_scale", region_id or g.name, idx, fn)

    def estimate_surface_normal(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                                k: int = 12, orient_outward: bool = True) -> Dict[str, Any]:
        """GE-15: re-estimate surface normals from local PCA (noise robust)."""
        g, idx = self._resolve(object_id, region_id, None)
        if len(idx) < 3:
            return {"updated": int(len(idx)), "method": "too few points"}
        pts = g.position[idx].astype(np.float64)
        nn, _ = knn(pts, pts, min(k, len(idx) - 1))
        out = np.zeros_like(pts)
        center = pts.mean(0)
        for i in range(len(idx)):
            nb = nn[i]
            nb = nb[nb >= 0]
            if len(nb) < 3:
                out[i] = g.ensure_normal()[idx[i]]
                continue
            q = pts[nb] - pts[nb].mean(0)
            _, _, vt = np.linalg.svd(q, full_matrices=False)
            nvec = vt[-1]
            if orient_outward and np.dot(nvec, pts[nb].mean(0) - center) < 0:
                nvec = -nvec
            out[i] = nvec

        def fn():
            nrm = g.ensure_normal().copy()
            nrm[idx] = normalize(out)
            g.normal = nrm
            g.normal_estimated = True
            return {"updated": int(len(idx)), "method": "local_pca", "k": k}

        return self._edit("estimate_surface_normal", region_id or g.name, idx, fn)

    def detect_surface_inconsistency(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                                     k: int = 8, angle_threshold: Optional[float] = None) -> Dict[str, Any]:
        """GE-16: find gaussians whose normal disagrees with their neighbours."""
        g, idx = self._resolve(object_id, region_id, None)
        if len(idx) < 3:
            return {"inconsistent": 0}
        pts = g.position[idx]
        nb, _ = knn(pts, pts, min(k, len(pts) - 1))
        nrm = g.ensure_normal()[idx]
        # pairwise normal agreement with the neighbour set (padded -1 ids
        # contribute dot = 1 so they never flag a gaussian)
        padded = nrm[np.maximum(nb, 0)]
        dots = np.einsum("nkd,nkd->nk", padded, np.broadcast_to(nrm[:, None, :], padded.shape))
        dots = np.where(nb >= 0, dots, 1.0)
        mean_dot = dots.mean(axis=1)
        # count disagreement per edge, not per vertex: a per-vertex mean lets
        # a noisy neighbour cancel a clear majority (curvature and oblique
        # surfaces give normals spread over a cone, whose average shrinks and
        # drifts in sign).  A vertex disagrees when most of its neighbours
        # point the other way, optionally requiring a larger angle from every
        # disagreeing neighbour.  ``repair_surface_orientation`` uses the same
        # rule, so a repair pass clears what this check reports.
        against = dots < 0
        if angle_threshold is not None:
            against &= dots < np.cos(np.deg2rad(angle_threshold))
        bad = against.sum(axis=1) * 2 > (nb >= 0).sum(axis=1)
        # ``flipped`` keeps its old meaning: neighbours whose mean normal
        # points the other way
        return {
            "object": g.name,
            "region": region_id,
            "checked": int(len(idx)),
            "inconsistent": int(bad.sum()),
            "ratio": float(bad.mean()),
            "indices_sample": idx[bad][:50].tolist(),
            "flipped": int((mean_dot < 0).sum()),
        }

    def repair_surface_orientation(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                                   k: int = 8) -> Dict[str, Any]:
        """GE-17: flip normals that oppose their neighbourhood majority."""
        g, idx = self._resolve(object_id, region_id, None)
        if len(idx) < 3:
            return {"fixed": 0}

        def fn():
            pts = g.position[idx]
            nrm = g.ensure_normal().copy()
            # Flip every point that disagrees with the majority of its
            # neighbours in one sweep, and repeat until a sweep flips nothing:
            # the interior of a patch only turns after its rim, so one pass
            # leaves it half-repaired.  The neighbourhood is built once --
            # positions do not move -- and ``-1`` marks an unresolved slot.
            nb, _ = knn(pts, pts, min(k, len(pts) - 1))
            valid = nb >= 0
            padded = np.maximum(nb, 0)
            vcount = np.maximum(valid.sum(axis=1), 1)
            sub = nrm[idx].astype(np.float64)
            total = 0
            for _ in range(32):
                # same majority rule as detect_surface_inconsistency
                dots = np.einsum("nkd,nd->nk", sub[padded], sub)
                flip = (dots < 0).sum(axis=1) * 2 > vcount
                fixed = int(flip.sum())
                if fixed == 0:
                    break
                sub[flip] = -sub[flip]
                total += fixed
            nrm[idx] = sub.astype(np.float32)
            g.normal = nrm
            return {"fixed": int(total), "checked": int(len(idx))}

        # the region already names its object; without one, the edit (and its
        # undo record) must land on that object, not on whichever object
        # happens to be active
        return self._edit("repair_surface_orientation", g.name, idx, fn, object_id=g.name)

    def check_surface_coverage(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                               cells: int = 12) -> Dict[str, Any]:
        """GE-18: occupancy of a voxel grid over the bounding box.

        This is a *volume* statistic: it says which cells of the bounding box
        hold points, so densifying a surface barely moves it.  For "is the
        surface closed in a render" use :meth:`measure_surface_coverage`.
        """
        g, idx = self._resolve(object_id, region_id, None)
        if len(idx) == 0:
            return {"coverage": 0.0}
        p = g.position[idx]
        lo, hi = p.min(0), p.max(0)
        ext = np.maximum(hi - lo, 1e-9)
        ijk = np.floor((p - lo) / ext * cells).astype(int)
        ijk = np.clip(ijk, 0, cells - 1)
        key = (ijk[:, 0] * cells + ijk[:, 1]) * cells + ijk[:, 2]
        occupied = len(np.unique(key))
        cells_total = cells ** 3
        # occupied shell cells vs. all: report density relative to occupied
        counts = np.bincount(key, minlength=cells_total)
        occ = counts[counts > 0]
        return {
            "object": g.name,
            "region": region_id,
            "occupied_cells": int(occupied),
            "total_cells": int(cells_total),
            "bbox_fill_ratio": float(occupied / cells_total),
            "sparse_cells": int((occ < np.median(occ) * 0.25).sum()),
            "mean_points_per_occupied_cell": float(occ.mean()),
            "measures": "volume_occupancy",
            "note": "volume statistic; use measure_surface_coverage for rendered surface closure",
        }

    def measure_surface_coverage(self, object_id: Optional[str] = None, cameras=None, num_views: int = 24,
                                 elevations=None, resolution: int = 1024,
                                 alpha_threshold: float = 0.999, spread: int = 0) -> Dict[str, Any]:
        """GE-19: rendered surface coverage over orbit views (solid / empty silhouette area)."""
        from gsblender.geometry.coverage_metrics import measure_surface_coverage as _measure

        g = self.session.get(object_id)
        return _measure(self.session, cameras, object_id=g.name, num_views=num_views,
                        elevations=elevations, resolution=resolution, alpha_threshold=alpha_threshold,
                        spread=spread)

    # ----------------------------------------------------------- GE-19-ish
    def validate_material_geometry(self, region_id: Optional[str] = None, object_id: Optional[str] = None,
                                   check_normal: bool = True, check_surface_connectivity: bool = True,
                                   check_boundary: bool = True) -> Dict[str, Any]:
        """Geometry/material pre-flight checks used before a region edit is committed."""
        g = self.session.get(object_id)
        if region_id is None:
            # no region named: the checks apply to the whole object, which is
            # what a caller without regions can still ask for
            idx = np.nonzero(~g.deleted)[0]
        else:
            rs = self.session.regions.get(g.name)
            if rs is None:
                raise GSBlenderError(f"object {g.name!r} has no regions", code="no_regions")
            m = rs.mask(region_id)
            idx = np.nonzero(m)[0]
        result: Dict[str, Any] = {"region": region_id, "count": int(len(idx)), "checks": {}, "ok": True}
        if len(idx) == 0:
            # not a failure of the geometry: the region covers nothing, and an
            # edit "on" it would silently write nothing.  Say what produced it.
            result["ok"] = False
            result["checks"]["size"] = {"ok": False, "message": "the region has no gaussians; "
                                        "create it from a non-empty selection, mask or box"}
            return result
        if len(idx) < 2:
            result["ok"] = False
            result["checks"]["size"] = {"ok": False, "message": "region is empty or trivially small"}
            return result
        nrm = g.ensure_normal()[idx]
        if check_normal:
            mc = float(np.linalg.norm(nrm.mean(0)))
            consistent = mc > 0.3
            result["checks"]["normal"] = {"ok": consistent, "mean_normal_length": mc}
            result["ok"] &= consistent
        if check_surface_connectivity:
            from gsblender.selection.regions import _connected_components

            comps = _connected_components(g, idx)
            ok = len(comps) <= 3
            result["checks"]["connectivity"] = {"ok": ok, "components": len(comps),
                                                "sizes": sorted([len(c) for c in comps], reverse=True)[:5]}
            result["ok"] &= ok
        if check_boundary and region_id is not None:
            from gsblender.core.selection_util import boundary_band

            band = boundary_band(g, m)
            mixed = 0
            if band.any():
                nb, _ = knn(g.position, g.position[np.nonzero(band)[0]], 4)
                for k in range(nb.shape[0]):
                    v = nb[k][nb[k] >= 0]
                    mixed += int(sum(1 for j in v if not m[j]))
            ratio = mixed / max(1, band.sum() * 4)
            ok = ratio < 0.9
            result["checks"]["boundary"] = {"ok": ok, "boundary_gaussians": int(band.sum()),
                                            "cross_region_edges": int(mixed), "cross_ratio": ratio}
            result["ok"] &= ok
        return result
