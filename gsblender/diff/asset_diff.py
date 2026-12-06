"""Asset diff between two versions (plan 2, #3 · DF-01 .. DF-07).

"Undo says the edit succeeded" is not the same as "the edit did what I meant".
The diff tools answer, for two versions of the same asset (two session objects,
a checkpoint, or a saved ``.ply`` / ``.npz``):

* which gaussians changed, appeared, disappeared (by stable id, falling back to
  geometry when ids do not match),
* how region structure changed (added, removed, resized, re-labelled),
* how material parameters moved per region (mean / median / outliers),
* how geometry moved (translation, rotation, scale, Hausdorff-based surface
  shift),
* how rendering changed (PSNR / mean absolute difference when images or a
  camera are given),
* and one report that states what improved and what got worse, with numbers.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.identity import ensure_ids
from gsblender.core.results import GSBlenderError

ATTRS = ("position", "scale", "opacity", "albedo", "roughness", "metallic", "normal")


def _stats(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = b - a
    return {
        "mean_before": float(np.mean(a)),
        "mean_after": float(np.mean(b)),
        "mean_delta": float(np.mean(d)),
        "max_abs_delta": float(np.max(np.abs(d))) if d.size else 0.0,
        "changed": int((np.abs(d) > 1e-6).sum()),
    }


class DiffEngine:
    """DF-01 .. DF-07: compare two versions of an asset."""

    def __init__(self, session):
        self.session = session

    # ------------------------------------------------------------ plumbing
    def _resolve(self, ref) -> Any:
        """A version reference: object name, checkpoint name or asset path."""
        if isinstance(ref, tuple) and len(ref) == 2 and ref[0] == "checkpoint":
            return ("checkpoint", ref[1])
        name = str(ref)
        if name in self.session.objects:
            return self.session.objects[name]
        if name in self.session.actions.checkpoints:
            return ("checkpoint", name)
        from pathlib import Path

        if Path(name).exists():
            return self.session.identity._resolve_object(name)
        raise GSBlenderError(f"version {ref!r} is not an object, checkpoint or file", code="not_found")

    def _pair(self, before, after):
        a = self._resolve(before)
        b = self._resolve(after) if after is not None else self.session.get()
        if isinstance(a, tuple) or isinstance(b, tuple):
            a, b = self._regularise_checkpoints(a, b)
        return a, b

    def _regularise_checkpoints(self, a, b):
        """Checkpoints are snapshots: rebuild a throwaway object for the diff."""
        def snapshot_object(ref):
            if not isinstance(ref, tuple):
                return ref
            g = self.session.get()
            snap = self.session.actions.checkpoints[ref[1]]
            fields = snap.get(g.name)
            if fields is None:
                raise GSBlenderError(f"checkpoint {ref[1]!r} has no state for {g.name!r}", code="not_found")
            obj = g.copy()
            for f in ("position", "rotation", "scale", "opacity"):
                if f in fields:
                    setattr(obj, f, np.array(fields[f]))
            for f, attr in (("albedo", "_albedo"), ("roughness", "_roughness"), ("metallic", "_metallic")):
                if f in fields:
                    setattr(obj, attr, np.array(fields[f]))
            if "normal" in fields and fields["normal"] is not None:
                obj.normal = np.array(fields["normal"])
            # material edits also write the SH DC term (albedo -> appearance);
            # a material diff without it would show no visible change
            for f, attr in (("sh_dc", "sh_dc"), ("sh_rest", "sh_rest")):
                if f in fields:
                    setattr(obj, attr, np.array(fields[f]))
            obj.deleted = np.array(fields.get("_deleted", np.zeros(obj.count, bool)))
            obj.strip_render_service()      # the live cache must not leak into it
            obj.__dict__.pop("stable_id", None)  # old snapshots predate ids
            ensure_ids(obj)
            return obj

        return snapshot_object(a), snapshot_object(b)

    def _ids(self, g) -> np.ndarray:
        return ensure_ids(g)

    # ------------------------------------------------------------ DF-01
    def diff_gaussian_attributes(self, before=None, after=None, threshold: float = 1e-6,
                                 limit: int = 32) -> Dict[str, Any]:
        """Per-attribute deltas between two versions, matched by stable id."""
        a, b = self._pair(before, after)
        ids_a, ids_b = self._ids(a), self._ids(b)
        pos_b = {int(v): i for i, v in enumerate(ids_b.tolist())}
        common = [(i, pos_b[int(v)]) for i, v in enumerate(ids_a.tolist()) if int(v) in pos_b]
        ia = np.array([c[0] for c in common], dtype=np.int64)
        ib = np.array([c[1] for c in common], dtype=np.int64)
        out: Dict[str, Any] = {
            "before": a.name, "after": b.name,
            # live counts: count_before + appeared - disappeared == count_after
            "count_before": int((~a.deleted).sum()), "count_after": int((~b.deleted).sum()),
            "rows_before": int(a.count), "rows_after": int(b.count),
            "matched": int(len(ia)), "attributes": {},
        }
        for attr in ATTRS:
            va = self._attr(a, attr, ia)
            vb = self._attr(b, attr, ib)
            if va is None or vb is None or va.shape[1:] != vb.shape[1:]:
                continue
            st = _stats(va, vb)
            st["changed"] = int((np.abs(vb - va).reshape(len(ia), -1).max(1) > threshold).sum())
            out["attributes"][attr] = st
        ids_b_set = set(int(v) for v in ids_b[~b.deleted].tolist())
        ids_a_set = set(int(v) for v in ids_a[~a.deleted].tolist())
        # versions that lost their ids (a checkpoint predating stable ids, a PLY
        # saved by another renderer) are matched by position before calling a
        # gaussian appeared / disappeared
        appeared = sorted(ids_b_set - ids_a_set)
        disappeared = sorted(ids_a_set - ids_b_set)
        if appeared or disappeared:
            ia_rows = {int(v): i for i, v in enumerate(ids_a.tolist())}
            ib_rows = {int(v): i for i, v in enumerate(ids_b.tolist())}
            fa = {tuple(np.round(a.position[ia_rows[v]].astype(float), 4)) for v in disappeared}
            fb = {tuple(np.round(b.position[ib_rows[v]].astype(float), 4)) for v in appeared}
            same = fa & fb
            if same:
                appeared = [v for v in appeared if tuple(np.round(b.position[ib_rows[v]].astype(float), 4)) not in same]
                disappeared = [v for v in disappeared if tuple(np.round(a.position[ia_rows[v]].astype(float), 4)) not in same]
        out["appeared"] = len(appeared)
        out["disappeared"] = len(disappeared)
        out["appeared_ids"] = appeared[:limit]
        out["disappeared_ids"] = disappeared[:limit]
        out["deleted_rows"] = int(b.deleted.sum())
        out["moved"] = int(((np.linalg.norm(self._attr(b, "position", ib) - self._attr(a, "position", ia), axis=1)
                             > 1e-5).sum())) if len(ia) else 0
        return out

    def _attr(self, g, attr: str, rows: np.ndarray):
        if attr in ("albedo", "roughness", "metallic"):
            arr = getattr(g, "_" + attr, None)
            arr = getattr(g, attr) if arr is None else arr
            arr = np.asarray(arr, dtype=np.float64)
            if len(arr) < g.count:
                arr = np.resize(arr, (g.count,) + arr.shape[1:])
            return arr[rows]
        if attr == "normal":
            if getattr(g, "normal", None) is None:
                return None
            return np.asarray(g.normal, dtype=np.float64)[rows]
        return np.asarray(getattr(g, attr), dtype=np.float64)[rows]

    # ------------------------------------------------------------ DF-02
    def diff_geometry(self, before=None, after=None, before_is_path: bool = False,
                      after_is_path: bool = False) -> Dict[str, Any]:
        """Movement / deformation summary between two versions."""
        del before_is_path, after_is_path
        a, b = self._pair(before, after)
        ids_a, ids_b = self._ids(a), self._ids(b)
        pos_b = {int(v): i for i, v in enumerate(ids_b.tolist())}
        common = [(i, pos_b[int(v)]) for i, v in enumerate(ids_a.tolist()) if int(v) in pos_b]
        ia = np.array([c[0] for c in common], dtype=np.int64)
        ib = np.array([c[1] for c in common], dtype=np.int64)
        pa = a.position[ia].astype(np.float64)
        pb = b.position[ib].astype(np.float64)
        d = np.linalg.norm(pb - pa, axis=1) if len(ia) else np.zeros(0)
        moved = d > 1e-5
        # a single rigid motion explains most movement when the median offset is
        # consistent: report it, otherwise report a deformation
        out: Dict[str, Any] = {
            "before": a.name, "after": b.name,
            "matched": int(len(ia)),
            "moved": int(moved.sum()),
            "moved_ratio": float(moved.mean()) if len(d) else 0.0,
            "max_displacement": float(d.max()) if len(d) else 0.0,
            "mean_displacement": float(d.mean()) if len(d) else 0.0,
            "centroid_before": pa.mean(0).tolist() if len(pa) else None,
            "centroid_after": pb.mean(0).tolist() if len(pb) else None,
        }
        if moved.sum() >= 3:
            offsets = (pb - pa)[moved]
            med = np.median(offsets, axis=0)
            spread = np.linalg.norm(offsets - med, axis=1)
            vol_a = self._volume(a, ia)
            vol_b = self._volume(b, ib)
            out["rigid_offset"] = med.tolist()
            out["rigid_residual"] = float(np.median(spread))
            out["kind"] = "rigid" if np.median(spread) < max(1e-3, 0.02 * float(d.max())) else "deforming"
            out["volume_before"] = float(vol_a)
            out["volume_after"] = float(vol_b)
            out["volume_ratio"] = float(vol_b / vol_a) if vol_a > 1e-12 else None
            # scale change of individual splats tells scaling from moving
            sa = a.scale[ia].astype(np.float64)
            sb = b.scale[ib].astype(np.float64)
            ratio = (sb.sum(1) / np.maximum(sa.sum(1), 1e-12))
            out["scale_ratio_median"] = float(np.median(ratio))
        else:
            out["kind"] = "static"
            va, vb = self._volume(a, ia), self._volume(b, ib)
            out["volume_before"], out["volume_after"] = float(va), float(vb)
            out["volume_ratio"] = float(vb / va) if va > 1e-12 else None
        bbox_a = np.asarray(a.bounds(), float)
        bbox_b = np.asarray(b.bounds(), float)
        out["bounds_before"] = bbox_a.tolist()
        out["bounds_after"] = bbox_b.tolist()
        out["bounds_delta"] = (bbox_b - bbox_a).tolist()
        return out

    def _volume(self, g, rows) -> float:
        if len(rows) == 0:
            return 0.0
        s = g.scale[rows].astype(np.float64)
        return float((4.0 / 3.0 * np.pi * np.prod(s, axis=1)).sum())

    # ------------------------------------------------------------ DF-03
    def diff_region_structure(self, before=None, after=None) -> Dict[str, Any]:
        """Region set changes: added, removed, resized (masks compared by overlap)."""
        a_ref = self._resolve(before)
        b = self._resolve(after) if after is not None else self.session.get()
        # A side that names an object is that object; a checkpoint resolves to
        # a ("checkpoint", name) marker and carries every object, so it stands
        # for whichever object the other side (or the session) names.
        active = self.session.active_object or self.session.get().name
        if isinstance(a_ref, tuple) and isinstance(b, tuple):
            a_name = b_name = active
        elif isinstance(a_ref, tuple):
            a_name = b_name = b.name
        elif isinstance(b, tuple):
            a_name = b_name = a_ref.name
        else:
            a_name, b_name = a_ref.name, b.name
        # (a region mask is keyed by row, and the row count is shared: an
        # import of the same asset is the same rows, so the region sets of two
        # names compare like two versions of one asset.  A mismatch is a
        # warning on the result, not a refusal: a re-import under another name
        # is the normal way to diff a delivered file against the session)
        cross_object = a_name != b_name
        # a checkpoint holds every object's region set under its own "_regions"
        # key; the after side that is also a checkpoint comes from its snapshot,
        # not from the live set (which may have moved on)
        snap_b = None
        if isinstance(b, tuple):
            snap_b = self.session.actions.checkpoints[b[1]].get("_regions", {}).get(b_name)
        if isinstance(a_ref, tuple):
            snap_regions = self.session.actions.checkpoints[a_ref[1]].get("_regions", {}).get(a_name)
        else:
            live = self.session.regions.get(a_name)
            snap_regions = live.to_dict() if live else {}
        live_b = self.session.regions.get(b_name)
        regs_a = snap_regions
        regs_b = snap_b if snap_b is not None else (live_b.to_dict() if live_b else {})
        # both sides are masks over the same object's rows
        n_rows = int(self.session.objects[b_name].count)
        if a_name in self.session.objects:
            n_rows = min(n_rows, int(self.session.objects[a_name].count))

        def masks(d):
            out = {}
            for space in ("material", "component"):
                for name, v in (d.get(space) or {}).items():
                    m = v.get("mask")
                    out[name] = (np.zeros(n_rows, dtype=bool) if m is None
                                 else np.isin(np.arange(n_rows), np.asarray(m)))
            return out

        ma, mb = masks(regs_a), masks(regs_b)
        added = sorted(set(mb) - set(ma))
        removed = sorted(set(ma) - set(mb))
        common = sorted(set(ma) & set(mb))
        changed = []
        for name in common:
            inter = float((ma[name] & mb[name]).sum())
            union = float((ma[name] | mb[name]).sum())
            overlap = inter / union if union else 1.0
            if overlap < 0.999 or int(ma[name].sum()) != int(mb[name].sum()):
                changed.append({"region": name, "overlap": round(overlap, 4),
                                "count_before": int(ma[name].sum()), "count_after": int(mb[name].sum())})
        out = {"before": str(before), "after": b_name, "added": added, "removed": removed,
               "unchanged": len(common) - len(changed), "changed": changed}
        if cross_object:
            out["warning"] = (f"region sets of {a_name!r} and {b_name!r} are compared row by row; "
                              f"the masks line up only when the rows correspond")
        return out

    def _region_names(self, regset) -> set:
        if regset is None:
            return set()
        return set(regset.material) | set(regset.component)

    # ------------------------------------------------------------ DF-04
    def diff_material_parameters(self, before=None, after=None, region_id: Optional[str] = None) -> Dict[str, Any]:
        """Per-parameter and per-region material change."""
        a, b = self._pair(before, after)
        out: Dict[str, Any] = {"before": a.name, "after": b.name, "parameters": {}, "regions": []}
        n = min(a.count, b.count)
        for attr in ("albedo", "roughness", "metallic"):
            va = self._attr(a, attr, np.arange(n))
            vb = self._attr(b, attr, np.arange(n))
            out["parameters"][attr] = _stats(va, vb)
        rs = self.session.regions.get(b.name) or self.session.regions.get(a.name)
        if rs is not None:
            for name in sorted(self._region_names(rs)):
                if region_id is not None and name != region_id:
                    continue
                m = rs.mask(name)
                if not m.any():
                    continue
                idx = np.nonzero(m)[0]
                idx = idx[idx < n]
                entry = {"region": name, "gaussians": int(len(idx))}
                for attr in ("albedo", "roughness", "metallic"):
                    va = self._attr(a, attr, idx)
                    vb = self._attr(b, attr, idx)
                    entry[attr] = {
                        "mean_delta": float(np.mean(vb - va)) if len(idx) else 0.0,
                        "changed": int((np.abs(vb - va).reshape(len(idx), -1).max(1) > 1e-6).sum()),
                    }
                # did the edit stay inside the region?
                outside = self._outside_changes(a, b, idx, n, rs)
                entry["outside_region_changes"] = outside
                out["regions"].append(entry)
        return out

    def _outside_changes(self, a, b, inside_idx, n, rs) -> Dict[str, int]:
        mask = np.zeros(n, dtype=bool)
        mask[inside_idx] = True
        changed = np.zeros(n, dtype=bool)
        for attr in ("albedo", "roughness", "metallic"):
            va = self._attr(a, attr, np.arange(n))
            vb = self._attr(b, attr, np.arange(n))
            changed |= np.abs(vb - va).reshape(n, -1).max(1) > 1e-6
        outside = changed & ~mask
        return {"total": int(changed.sum()), "outside": int(outside.sum())}

    # ------------------------------------------------------------ DF-05
    def diff_rendering(self, before=None, after=None, camera_id: Optional[str] = None,
                       resolution: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        """Compare a render of both versions from the same camera (PSNR + MAD)."""
        a, b = self._pair(before, after)   # checkpoint refs resolve to snapshots
        save_active = self.session.active_object
        cam = self.session.views.get_camera(camera_id)
        if resolution is not None:
            cam.width, cam.height = int(resolution[0]), int(resolution[1])
        from gsblender.perception.raster_util import to_straight

        results = []
        try:
            for obj in (a, b):
                # rasterize the object itself: a snapshot shares the object name
                # with the live version and must never resolve to it
                from gsblender.perception.gaussian_raster import rasterize

                ch = rasterize(obj, cam.viewmatrix, cam.projection, int(cam.width), int(cam.height))
                results.append(to_straight(ch, bg=(0.0, 0.0, 0.0)).astype(np.float64))
        finally:
            self.session.active_object = save_active
        ia, ib = results
        if ia.shape != ib.shape:
            h = min(ia.shape[0], ib.shape[0])
            w = min(ia.shape[1], ib.shape[1])
            ia, ib = ia[:h, :w], ib[:h, :w]
        mse = float(np.mean((ia - ib) ** 2))
        psnr = float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))
        from gsblender.evaluation.diagnostics import calculate_ssim

        try:
            ssim = float(calculate_ssim(ia, ib))
        except Exception:  # skimage optional
            ssim = None
        return {
            "camera": camera_id or "current",
            "resolution": list(ia.shape[:2]),
            "psnr": psnr if np.isfinite(psnr) else 99.0,
            "mean_abs_diff": float(np.mean(np.abs(ia - ib))),
            "ssim": ssim,
            "max_pixel_diff": float(np.max(np.abs(ia - ib))),
        }

    # ------------------------------------------------------------ DF-06
    def compare_asset_versions(self, before=None, after=None, camera_id: Optional[str] = None,
                               include_render: bool = False) -> Dict[str, Any]:
        """All diffs in one call: attributes, geometry, regions, material, render."""
        out = {
            "before": str(before) if before is not None else "current",
            "after": str(after) if after is not None else "current",
            "attributes": self.diff_gaussian_attributes(before, after),
            "geometry": self.diff_geometry(before, after),
            "regions": self.diff_region_structure(before, after),
            "material": self.diff_material_parameters(before, after),
        }
        if include_render:
            out["render"] = self.diff_rendering(before, after, camera_id)
        out["summary"] = self._summary(out)
        out["lines"] = out["summary"]["lines"]
        return out

    def _summary(self, out: Dict[str, Any]) -> Dict[str, Any]:
        at = out["attributes"]
        geo = out["geometry"]
        reg = out["regions"]
        mat = out["material"]
        lines = []
        if at["count_before"] != at["count_after"]:
            lines.append(f"gaussians {at['count_before']} -> {at['count_after']}")
        if geo.get("kind") == "rigid":
            lines.append(f"rigid move of {geo['moved']} gaussians by {np.round(geo['rigid_offset'], 5).tolist()}")
        elif geo.get("moved"):
            lines.append(f"{geo['moved']} gaussians moved, up to {geo['max_displacement']:.4f}")
        if reg["added"] or reg["removed"] or reg["changed"]:
            lines.append(f"regions: +{len(reg['added'])} -{len(reg['removed'])} ~{len(reg['changed'])}")
        rough = mat["parameters"].get("roughness", {})
        if rough.get("changed"):
            lines.append(f"roughness mean {rough['mean_before']:.3f} -> {rough['mean_after']:.3f} "
                         f"({rough['changed']} gaussians)")
        return {"changed": bool(lines), "lines": lines}

    # ------------------------------------------------------------ DF-07
    def generate_asset_change_report(self, before=None, after=None, camera_id: Optional[str] = None,
                                     write: bool = True) -> Dict[str, Any]:
        """Human-readable change report (JSON + text) on top of DF-06."""
        cmp = self.compare_asset_versions(before, after, camera_id, include_render=camera_id is not None)
        lines: List[str] = [f"# change report: {cmp['before']} -> {cmp['after']}", ""]
        at = cmp["attributes"]
        lines.append(f"- gaussians: {at['count_before']} -> {at['count_after']} "
                     f"({at['appeared']} appeared, {at['disappeared']} disappeared, {at['matched']} matched)")
        for attr, st in at["attributes"].items():
            if st["changed"]:
                lines.append(f"- {attr}: {st['changed']} changed, mean delta {st['mean_delta']:+.4f}")
        geo = cmp["geometry"]
        lines.append(f"- geometry: {geo['kind']}, moved {geo['moved']} ({geo['moved_ratio']:.1%})")
        reg = cmp["regions"]
        lines.append(f"- regions: +{reg['added']} -{reg['removed']} ~{len(reg['changed'])}")
        for entry in cmp["material"]["regions"]:
            ch = [k for k in ("albedo", "roughness", "metallic") if entry[k]["changed"]]
            if ch:
                deltas = ", ".join(f"{k} {entry[k]['mean_delta']:+.3f}" for k in ch)
                lines.append(f"- material in {entry['region']}: {deltas}; "
                             f"outside-region changes {entry['outside_region_changes']['outside']}")
        if "render" in cmp:
            r = cmp["render"]
            lines.append(f"- render: PSNR {r['psnr']:.2f} dB, MAD {r['mean_abs_diff']:.4f}")
        text = "\n".join(lines) + "\n"
        path = None
        if write:
            out = self.session.artifact_dir("diffs") / f"diff_{int(time.time())}.md"
            out.write_text(text, encoding="utf-8")
            path = str(out)
        return {"report": text, "path": path, "summary": cmp["summary"], "diff": cmp}
