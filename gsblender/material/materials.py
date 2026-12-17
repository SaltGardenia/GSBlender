"""PBR material editing (ME-01 ... ME-35).

Three operation granularities are accepted everywhere, either explicitly as
``indices``/``target`` or implicitly as the current selection:

- a single gaussian (``indices=[i]``),
- a gaussian set (``indices=[...]`` / ``target="selection"``),
- a whole material region (``region_id="metal_handle"``).

All mutating tools record before/after snapshots in the action log through
:meth:`MaterialEngine._edit`, so undo / redo / checkpoints apply unchanged.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from gsblender.core.gaussian import GaussianObject, rgb_to_sh_dc
from gsblender.core.pointcloud import build_graph, knn
from gsblender.core.results import GSBlenderError, TargetNotFound


def _as_rgb(value) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    # a per-gaussian array (one row per edited row) is the colour itself:
    # flattening an (n, 3) array would read the first three rows as one colour
    if a.ndim == 2 and a.shape[1] == 3:
        return a
    a = a.reshape(-1)
    if a.size == 3:
        return a
    if a.size == 1:
        return np.repeat(a, 3)
    raise GSBlenderError(f"albedo must be [r, g, b] or a scalar, got {value}", code="bad_albedo")


def _fvec(v) -> List[float]:
    """A vector as JSON-safe floats."""
    return [float(x) for x in np.asarray(v, dtype=np.float64).reshape(-1)]


class MaterialEngine:
    def __init__(self, session):
        self.session = session
        self.brdf_name = "metallic_ggx"

    # ------------------------------------------------------------ plumbing
    def _sync_sh(self, g: GaussianObject, idx: np.ndarray, enabled: bool = True) -> None:
        """Keep the SH DC term equal to the edited albedo.

        ``render_rgb`` is the delivery path and reads SH; ``render_material_preview``
        reads albedo.  After a material edit the two used to disagree, so an
        image "before vs after" proved nothing.  The SH rest term is left alone
        (it still carries the view-dependent part); only the DC term follows
        the new base colour.  The write is inside the caller's snapshot, so undo
        restores both fields.
        """
        if not enabled or idx is None or len(idx) == 0:
            return
        sh = np.array(g.sh_dc, copy=True)
        sh[idx] = rgb_to_sh_dc(np.asarray(g.albedo, dtype=np.float32)[idx])
        g.sh_dc = sh
        g.metadata["sh_synced_from_albedo"] = True

    def _resolve(self, object_id: Optional[str], region_id: Optional[str], indices) -> Tuple[GaussianObject, np.ndarray]:
        g = self.session.get(object_id)
        # what this edit targets, for the safety layer in ``_edit``
        self._last_target = {"region_id": region_id, "object_id": g.name}
        if region_id is not None:
            rs = self.session.regions.get(g.name)
            if rs is None:
                raise TargetNotFound(f"object {g.name!r} has no regions", code="no_regions")
            return g, np.nonzero(rs.mask(region_id))[0]
        return g, self.session.selection.indices(g.name, indices)

    def _pending_token(self, action: str) -> Optional[str]:
        """The approval ``execute_action`` handed down for this exact call."""
        pending = getattr(self.session, "pending_approval", None)
        if pending and getattr(self.session, "pending_approval_action", None) == action:
            self.session.pending_approval = None
            self.session.pending_approval_action = None
            return pending
        return None

    def _edit(self, action: str, target: str, details: Dict[str, Any], fn) -> Dict[str, Any]:
        """Run ``fn`` inside the action log (snapshot -> mutate -> commit)."""
        # only the value actually written goes to the range check: editors pass
        # the raw argument, which may be a relative ``scale``
        guard = {"indices": details.get("indices")}
        last = getattr(self, "_last_target", None) or {}
        # callers that name the rows themselves (a workflow edit pins its
        # region in ``details``) are judged on that region
        rid = details.get("region_id") or last.get("region_id")
        if rid:
            guard["region_id"] = rid
        # the engine resolved the object; the guard judges rows of the same one
        # even when the caller left it to the active object, and an edit that
        # names its own object (a workflow edit) keeps it
        target = last.get("object_id") or target
        if last.get("object_id"):
            guard["object_id"] = last["object_id"]
        elif details.get("object_id"):
            guard["object_id"] = details["object_id"]
        for key in ("albedo", "roughness", "metallic"):
            if key in details and details.get("scale", 1.0) == 1.0:
                value = details[key]
                try:
                    guard[key] = float(value)
                except (TypeError, ValueError):
                    guard[key] = value
        # a paused / stopped task refuses every edit; a budget is spent here,
        # so a run stops after the number of operations it was given
        self.session.control.gate_edit(action, target)
        token = self._pending_token(action)
        if token is None and not self.session.safety.running_approved:
            # no outer call handed one down: this tool stands on its own
            # approval, which its call ring guarded before reaching here
            token = self.session.safety.claim_approval(action, target)
        self.session.safety.guard(action, guard, token=token,
                                  inherited=bool(self.session.safety.running_approved),
                                  target=target)
        before = self.session.actions.snapshot()
        try:
            out = fn()
        except Exception:
            for oid, snap in before.items():
                gg = self.session.objects.get(oid)
                if gg is None:
                    continue
                from gsblender.history.actions import _set_field

                for f, v in snap.items():
                    if v is not None:
                        _set_field(gg, f, v.copy())
            raise
        idx = np.asarray(details.get("indices", []), dtype=np.int64) if "indices" in details else None
        rec = self.session.actions.commit(action, target, details, before, indices=idx)
        out["action_id"] = rec.action_id
        out["state_version"] = self.session.version
        return out

    def _region_key(self, region_id: Optional[str], oid: str) -> str:
        return f"{oid}:{region_id}" if region_id else oid

    def _region_target(self, oid: str, region_id: Optional[str]) -> str:
        # the object whose rows are edited: a region is a scope inside it, not
        # a different target (``_edit`` passes the region separately)
        return oid

    def _baseline(self, g: GaussianObject, field: str) -> Dict[str, np.ndarray]:
        store = g.metadata.setdefault("region_baseline", {})
        if field not in store:
            store[field] = getattr(g, field).copy() if field != "albedo" else g.albedo.copy()
        return store

    # ------------------------------------------------------- ME-01 .. ME-08
    def get_material(self, object_id: Optional[str] = None, region_id: Optional[str] = None) -> Dict[str, Any]:
        """ME-01."""
        g, idx = self._resolve(object_id, region_id, None)
        mat = g.material
        return {
            "object": g.name,
            "region": region_id,
            "gaussian_count": int(len(idx)),
            "albedo": _fvec(mat.albedo[idx].mean(0)) if len(idx) else None,
            "roughness": float(mat.roughness[idx].mean()) if len(idx) else None,
            "metallic": float(mat.metallic[idx].mean()) if len(idx) else None,
            "brdf": self.brdf_name,
        }

    def get_albedo(self, object_id: Optional[str] = None, region_id: Optional[str] = None) -> Dict[str, Any]:
        """ME-02: mean albedo (linear) per region."""
        g, idx = self._resolve(object_id, region_id, None)
        a = g.albedo[idx]
        return {
            "object": g.name, "region": region_id, "count": int(len(idx)),
            "mean_linear_rgb": _fvec(a.mean(0)) if len(idx) else None,
            "srgb": _fvec(_srgb8(a.mean(0))) if len(idx) else None,
            "median_linear_rgb": _fvec(np.median(a, axis=0)) if len(idx) else None,
        }

    def get_roughness(self, object_id: Optional[str] = None, region_id: Optional[str] = None) -> Dict[str, Any]:
        """ME-03."""
        g, idx = self._resolve(object_id, region_id, None)
        r = g.roughness[idx]
        return {"object": g.name, "region": region_id, "count": int(len(idx)),
                "mean": float(r.mean()) if len(idx) else None,
                "median": float(np.median(r)) if len(idx) else None,
                "sample": r[:20].tolist()}

    def get_metallic(self, object_id: Optional[str] = None, region_id: Optional[str] = None) -> Dict[str, Any]:
        """ME-04."""
        g, idx = self._resolve(object_id, region_id, None)
        m = g.metallic[idx]
        return {"object": g.name, "region": region_id, "count": int(len(idx)),
                "mean": float(m.mean()) if len(idx) else None,
                "median": float(np.median(m)) if len(idx) else None,
                "high_metallic_ratio": float((m > 0.6).mean()) if len(idx) else None}

    def get_brdf_type(self) -> Dict[str, Any]:
        """ME-05."""
        from gsblender.renderer.brdf import ADAPTERS

        return {"active": self.brdf_name, "available": sorted(ADAPTERS),
                "description": ADAPTERS[self.brdf_name]().describe()}

    def get_material_distribution(self, object_id: Optional[str] = None, region_id: Optional[str] = None) -> Dict[str, Any]:
        """ME-06: material parameter distribution inside a region (albedo clusters + maps)."""
        g, idx = self._resolve(object_id, region_id, None)
        if len(idx) == 0:
            return {"object": g.name, "region": region_id, "count": 0}
        a = g.albedo[idx]
        lum = a @ np.array([0.2126, 0.7152, 0.0722])
        return {
            "object": g.name, "region": region_id, "count": int(len(idx)),
            "albedo_luminance": _hist(lum),
            "roughness": _hist(g.roughness[idx]),
            "metallic": _hist(g.metallic[idx]),
            "albedo_chroma": _hist(a.max(1) - a.min(1)),
            "spatial_extent": [g.position[idx].min(0).tolist(), g.position[idx].max(0).tolist()],
        }

    def get_material_histogram(self, field: str = "roughness", bins: int = 32,
                               object_id: Optional[str] = None, region_id: Optional[str] = None) -> Dict[str, Any]:
        """ME-07."""
        g, idx = self._resolve(object_id, region_id, None)
        mat = g.material
        if field in ("albedo", "albedo_luminance", "luminance"):
            v = mat.albedo[idx] @ np.array([0.2126, 0.7152, 0.0722])
        elif field in ("roughness", "metallic", "opacity"):
            v = getattr(mat, field, None) if field != "opacity" else g.opacity[idx]
        else:
            raise GSBlenderError(f"unknown field {field!r}", code="bad_field")
        return {"object": g.name, "region": region_id, "field": field, **_hist(v, bins=bins)}

    def get_material_uncertainty(self, object_id: Optional[str] = None, region_id: Optional[str] = None) -> Dict[str, Any]:
        """ME-08: material parameter uncertainty (from reconstruction confidence)."""
        g, idx = self._resolve(object_id, region_id, None)
        conf = g.metadata.get("material_confidence")
        if conf is None:
            # no pass has written a confidence yet.  That is an answer, not a
            # failure: report the field as unknown so a plan can act on it
            # instead of dying on a read
            return {
                "object": g.name, "region": region_id, "count": int(len(idx)),
                "available": False,
                # the tools that actually write it: estimate_roughness and
                # estimate_metallic do not (they only record what they wrote),
                # so naming "estimate_*" sent a plan round a loop
                "message": "no material confidence recorded yet; run estimate_material_confidence "
                           "or estimate_sh_base_colour (sh_to_base_colour also writes it) to record one",
                "writers": ["estimate_material_confidence", "estimate_sh_base_colour"],
                "mean_confidence": None, "low_confidence_ratio": None,
                "uncertainty_roughness": None,
            }
        c = np.asarray(conf)[idx]
        return {
            "object": g.name, "region": region_id, "count": int(len(idx)),
            "available": True,
            "writers": ["estimate_material_confidence", "estimate_sh_base_colour"],
            "mean_confidence": float(c.mean()) if len(c) else None,
            "low_confidence_ratio": float((c < 0.5).mean()) if len(c) else None,
            "uncertainty_roughness": _hist(1.0 - c),
        }

    # ------------------------------------------------------- ME-09 .. ME-18
    def set_albedo(self, albedo, indices=None, object_id: Optional[str] = None,
                   region_id: Optional[str] = None, scale: float = 1.0,
                   sync_sh: bool = True) -> Dict[str, Any]:
        """ME-09: set base colour; ``scale`` multiplies the per-gaussian albedo."""
        g, idx = self._resolve(object_id, region_id, indices)
        rgb = _as_rgb(albedo)
        if rgb.ndim == 2 and rgb.shape[0] != len(idx):
            raise GSBlenderError(f"albedo has {rgb.shape[0]} rows for {len(idx)} gaussians", code="bad_albedo")
        if region_id:
            self._baseline(g, "albedo")

        def fn():
            # a *copy*: ``g.albedo = np.array(g.albedo)`` is a no-op, and until
            # this was fixed every ME-09 edit was silently dropped
            # a copy: ``g.albedo = np.array(g.albedo)`` is a no-op (until this
            # was fixed, a set that restored the current values silently did
            # nothing, and a "write the whole field" never wrote anything)
            a = np.array(g.albedo, copy=True)
            if scale != 1.0:
                a[idx] = np.clip(a[idx] * float(scale), 0.0, 1.0)
                rgb_eff = a[idx].mean(0)
            else:
                a[idx] = rgb
                rgb_eff = rgb
            g.albedo = a
            # The delivery render reads SH, the material preview reads albedo.
            # A base-colour edit must move both, or before/after RGB is blind.
            self._sync_sh(g, idx, enabled=sync_sh)
            g.metadata["albedo_source"] = "edited"
            g.metadata["material_status"] = "edited"
            return {"updated": int(len(idx)), "albedo": np.round(np.asarray(rgb_eff), 4).tolist(),
                    "scale": scale, "sync_sh": bool(sync_sh)}

        return self._edit("set_albedo", self._region_target(g.name, region_id), {"indices": idx, "albedo": rgb}, fn)

    def set_roughness(self, roughness, indices=None, object_id: Optional[str] = None,
                      region_id: Optional[str] = None, scale: float = 1.0) -> Dict[str, Any]:
        """ME-10: set roughness; ``scale`` multiplies the per-gaussian value."""
        g, idx = self._resolve(object_id, region_id, indices)
        if region_id:
            self._baseline(g, "roughness")

        def fn():
            r = np.array(g.roughness, copy=True)
            r[idx] = np.clip(r[idx] * float(scale) if scale != 1.0 else float(roughness), 0.0, 1.0)
            g.roughness = r
            g.metadata["material_status"] = "edited"
            return {"updated": int(len(idx)), "roughness": float(r[idx].mean()), "scale": scale}

        return self._edit("set_roughness", self._region_target(g.name, region_id), {"indices": idx, "roughness": roughness}, fn)

    def set_metallic(self, metallic, indices=None, object_id: Optional[str] = None,
                     region_id: Optional[str] = None, scale: float = 1.0) -> Dict[str, Any]:
        """ME-11: set metallic; ``scale`` multiplies the per-gaussian value."""
        g, idx = self._resolve(object_id, region_id, indices)
        if region_id:
            self._baseline(g, "metallic")

        def fn():
            m = np.array(g.metallic, copy=True)  # copy: in-place edit below
            m[idx] = np.clip(m[idx] * float(scale) if scale != 1.0 else float(metallic), 0.0, 1.0)
            g.metallic = m
            g.metadata["material_status"] = "edited"
            return {"updated": int(len(idx)), "metallic": float(m[idx].mean()), "scale": scale}

        return self._edit("set_metallic", self._region_target(g.name, region_id), {"indices": idx, "metallic": metallic}, fn)

    def set_material(self, target: str = "region", region_id: Optional[str] = None, albedo=None,
                     roughness=None, metallic=None, indices=None, object_id: Optional[str] = None,
                     preserve_boundary: bool = True, albedo_scale: Optional[float] = None,
                     roughness_scale: Optional[float] = None, metallic_scale: Optional[float] = None,
                     sync_sh: bool = True) -> Dict[str, Any]:
        """ME-12: set a complete material in one call (target: region | selection | gaussian | indices).

        ``target`` decides what ``indices`` means, so it is honoured, not
        second-guessed by a non-``None`` ``indices``: ``"region"`` edits
        ``region_id``, ``"selection"`` the current selection, ``"gaussian"`` /
        ``"indices"`` exactly the rows given.
        """
        target = str(target or "region").lower()
        if target in ("gaussian", "indices"):
            if indices is None:
                raise GSBlenderError(f"target={target!r} needs indices=", code="bad_argument")
            g, idx = self._resolve(object_id, None, np.atleast_1d(indices))
        elif target == "selection":
            g, idx = self._resolve(object_id, None, None)
        elif target == "region":
            if indices is not None and region_id is None:
                # documented shorthand: a bare row set with no region named
                g, idx = self._resolve(object_id, None, np.atleast_1d(indices))
            else:
                g, idx = self._resolve(object_id, region_id, None)
        else:
            raise GSBlenderError(f"unknown target {target!r}; use 'region', 'selection', 'gaussian' "
                                 "or 'indices'", code="bad_argument")
        if region_id:
            for f in ("albedo", "roughness", "metallic"):
                if (f == "albedo" and albedo is not None) or (f == "roughness" and roughness is not None) or (
                        f == "metallic" and metallic is not None):
                    self._baseline(g, f)
        def fn():
            if albedo is not None:
                a = np.array(g.albedo, copy=True)
                a[idx] = _as_rgb(albedo)
                g.albedo = a
            elif albedo_scale is not None:
                a = np.array(g.albedo, copy=True)
                a[idx] = np.clip(a[idx] * float(albedo_scale), 0, 1)
                g.albedo = a
            if roughness is not None:
                r = np.array(g.roughness, copy=True)
                r[idx] = np.clip(roughness, 0, 1)
                g.roughness = r
            elif roughness_scale is not None:
                r = np.array(g.roughness, copy=True)
                r[idx] = np.clip(r[idx] * float(roughness_scale), 0, 1)
                g.roughness = r
            if metallic is not None:
                m = np.array(g.metallic, copy=True)  # copy: in-place edit below
                m[idx] = np.clip(metallic, 0, 1)
                g.metallic = m
            elif metallic_scale is not None:
                m = np.array(g.metallic, copy=True)  # copy: in-place edit below
                m[idx] = np.clip(m[idx] * float(metallic_scale), 0, 1)
                g.metallic = m
            # A material replacement must be visible in the delivery render,
            # not only in the albedo preview: the SH DC term follows albedo.
            if albedo is not None or albedo_scale is not None:
                self._sync_sh(g, idx, enabled=sync_sh)
            g.metadata["material_status"] = "edited"
            if region_id and preserve_boundary:
                g.metadata.setdefault("edited_regions", {})
                g.metadata["edited_regions"][region_id] = {
                    "albedo": None if albedo is None else _as_rgb(albedo).tolist(),
                    "roughness": roughness, "metallic": metallic,
                }
            return {"updated": int(len(idx)), "target": target, "region": region_id,
                    "albedo": None if albedo is None else _as_rgb(albedo).tolist(),
                    "roughness": roughness, "metallic": metallic, "sync_sh": bool(sync_sh)}

        return self._edit("set_material", self._region_target(g.name, region_id),
                          {"indices": idx, "target": target, "region_id": region_id}, fn)

    def set_material_range(self, field: str, low: float, high: float, indices=None,
                           object_id: Optional[str] = None, region_id: Optional[str] = None,
                           sync_sh: bool = True) -> Dict[str, Any]:
        """ME-13: rescale a parameter into a target range."""
        g, idx = self._resolve(object_id, region_id, indices)
        vals = np.asarray(getattr(g, field))[idx]
        if len(idx) == 0:
            return {"updated": 0}
        vmin, vmax = float(vals.min()), float(vals.max())
        norm = (vals - vmin) / max(vmax - vmin, 1e-9)
        new = low + norm * (high - low)

        def fn():
            arr = np.array(getattr(g, field))
            arr[idx] = np.clip(new, 0, 1) if field in ("roughness", "metallic") else new
            setattr(g, field, arr)
            if field == "albedo":
                self._sync_sh(g, idx, enabled=sync_sh)
            return {"updated": int(len(idx)), "field": field, "range": [low, high]}

        return self._edit("set_material_range", self._region_target(g.name, region_id), {"indices": idx, "field": field}, fn)

    def adjust_material(self, field: str = "roughness", delta: float = 0.0, scale: float = 1.0,
                        indices=None, object_id: Optional[str] = None, region_id: Optional[str] = None,
                        sync_sh: bool = True) -> Dict[str, Any]:
        """ME-14: relative change ``v -> clamp(v * scale + delta)``."""
        g, idx = self._resolve(object_id, region_id, indices)

        def fn():
            arr = np.array(getattr(g, field))
            arr[idx] = np.clip(arr[idx] * scale + delta, 0, 1)
            setattr(g, field, arr)
            if field == "albedo":
                self._sync_sh(g, idx, enabled=sync_sh)
            return {"updated": int(len(idx)), "field": field, "scale": scale, "delta": delta}

        return self._edit("adjust_material", self._region_target(g.name, region_id), {"indices": idx, "field": field}, fn)

    def copy_material(self, source_region_id: Optional[str] = None, target_region_id: Optional[str] = None,
                      source_indices=None, target_indices=None, object_id: Optional[str] = None,
                      source_object_id: Optional[str] = None) -> Dict[str, Any]:
        """ME-15: copy albedo/roughness/metallic from one region to another."""
        g_src, idx_src = self._resolve(source_object_id or object_id, source_region_id, source_indices)
        g_dst, idx_dst = self._resolve(object_id, target_region_id, target_indices)
        mat = {"albedo": np.median(g_src.albedo[idx_src], axis=0) if len(idx_src) else np.array([0.5, 0.5, 0.5]),
               "roughness": float(np.median(g_src.roughness[idx_src])) if len(idx_src) else 0.5,
               "metallic": float(np.median(g_src.metallic[idx_src])) if len(idx_src) else 0.0}

        def fn():
            a = np.array(g_dst.albedo)
            a[idx_dst] = mat["albedo"]
            g_dst.albedo = a
            self._sync_sh(g_dst, idx_dst)
            r = np.array(g_dst.roughness)
            r[idx_dst] = mat["roughness"]
            g_dst.roughness = r
            m = np.array(g_dst.metallic)
            m[idx_dst] = mat["metallic"]
            g_dst.metallic = m
            return {"updated": int(len(idx_dst)), "material": mat}

        return self._edit("copy_material", self._region_target(g_dst.name, target_region_id),
                          {"indices": idx_dst, "source": source_region_id}, fn)

    def assign_material(self, material: Dict[str, Any], region_id: str, object_id: Optional[str] = None) -> Dict[str, Any]:
        """ME-16: assign a named material dict to a region."""
        return self.set_material(target="region", region_id=region_id, object_id=object_id, **material)

    def interpolate_material(self, a_region: str, b_region: str, t: float = 0.5,
                             object_id: Optional[str] = None, indices=None) -> Dict[str, Any]:
        """ME-17: interpolate between two region materials over the given gaussians."""
        g = self.session.get(object_id)
        rs = self.session.regions.get(g.name)
        if rs is None:
            raise TargetNotFound("no regions", code="no_regions")
        ma, mb = rs.mask(a_region), rs.mask(b_region)
        ma_vals = {"albedo": g.albedo[ma].mean(0), "roughness": g.roughness[ma].mean(), "metallic": g.metallic[ma].mean()}
        mb_vals = {"albedo": g.albedo[mb].mean(0), "roughness": g.roughness[mb].mean(), "metallic": g.metallic[mb].mean()}
        idx = self.session.selection.indices(g.name, indices)

        def fn():
            mix = {k: (1 - t) * np.asarray(ma_vals[k]) + t * np.asarray(mb_vals[k]) for k in ma_vals}
            a = np.array(g.albedo, copy=True)
            a[idx] = mix["albedo"]
            g.albedo = a
            self._sync_sh(g, idx)
            r = np.array(g.roughness, copy=True)
            r[idx] = mix["roughness"]
            g.roughness = r
            m = np.array(g.metallic, copy=True)  # copy: in-place edit below
            m[idx] = mix["metallic"]
            g.metallic = m
            return {"updated": int(len(idx)), "t": t, "material": {k: np.asarray(v).tolist() for k, v in mix.items()}}

        return self._edit("interpolate_material", g.name, {"indices": idx, "t": t}, fn)

    def normalize_material(self, indices=None, object_id: Optional[str] = None, region_id: Optional[str] = None,
                           target_range=(0.0, 1.0)) -> Dict[str, Any]:
        """ME-18: clamp / rescale parameters to the physically valid range."""
        # a whole scene's material state, not whatever the last edit left in
        # ``_last_target``: the caller's own arguments scope what is written
        g = self.session.get(object_id)
        self._last_target = {"region_id": region_id, "object_id": g.name}
        if region_id is None:
            idx = self.session.selection.indices(g.name, indices)
        else:
            idx = np.nonzero(self.session.regions.get(g.name).mask(region_id))[0]

        def fn():
            a = np.clip(g.albedo, 0.0, 1.0)
            r = np.clip(g.roughness, 0.02, 1.0)
            m = np.clip(g.metallic, 0.0, 1.0)
            g.albedo = a
            g.roughness = r
            g.metallic = m
            self._sync_sh(g, np.arange(g.count, dtype=np.int64))
            return {"normalized": int(len(idx)), "range": target_range}

        # a whole-scene pass rewrites every row: say so (it declares this call's
        # rows; the guarded read of what is affordable is still the scope rule's)
        return self._edit("normalize_material", self._region_target(g.name, region_id),
                          {"indices": idx}, fn)

    # ------------------------------------------------------- ME-19 .. ME-26
    def set_material_prior(self, albedo=None, roughness: Optional[float] = None, metallic: Optional[float] = None,
                           region_id: Optional[str] = None, object_id: Optional[str] = None,
                           strength: float = 1.0) -> Dict[str, Any]:
        """ME-19: store a region material prior (used by consistency / reconstruction)."""
        g = self.session.get(object_id)
        rs = self.session.regions.get(g.name)
        reg = rs.get(region_id) if (rs is not None and region_id) else None
        prior = {"albedo": None if albedo is None else _as_rgb(albedo).tolist(),
                 "roughness": roughness, "metallic": metallic, "strength": strength}
        g.metadata.setdefault("material_prior", {})[region_id or "*"] = prior
        if reg is not None:
            reg.material_target = dict(prior)
        return {"region": region_id, "prior": prior}

    def set_parameter_constraint(self, field: str = "roughness", low: float = 0.0, high: float = 1.0,
                                 region_id: Optional[str] = None, object_id: Optional[str] = None,
                                 apply: bool = True) -> Dict[str, Any]:
        """ME-20: constrain a parameter to a range (stored + optionally applied now).

        The range is a standing rule for the object: every later edit that
        writes ``field`` to the rows this range covers is refused when the
        value falls outside it, whichever tool made the edit.  Pass
        ``apply=False`` on an object with protected regions when only the rule
        is wanted and the rows must not be touched now.
        """
        g = self.session.get(object_id)
        c = g.metadata.setdefault("constraints", {}).setdefault(region_id or "*", {})
        c[field] = [float(low), float(high)]
        # the safety layer enforces it on every edit's rows, not only here
        self.session.safety.add_param_range(g.name, field, low, high, region_id)
        out = {"region": region_id, "field": field, "range": [low, high]}
        if apply:
            g2, idx = self._resolve(g.name, region_id, None)

            def fn():
                arr = np.array(getattr(g2, field))
                arr[idx] = np.clip(arr[idx], low, high)
                setattr(g2, field, arr)
                return {"clamped": int(len(idx))}

            out.update(self._edit("set_parameter_constraint", region_id or g.name, {"indices": idx, "field": field}, fn))
        return out

    def smooth_material(self, region_id: Optional[str] = None, object_id: Optional[str] = None,
                        strength: float = 0.5, iterations: int = 2, k: int = 8,
                        max_angle_deg: float = 60.0, fields=("albedo", "roughness", "metallic"),
                        include_unobserved_only: bool = False) -> Dict[str, Any]:
        """ME-21: surface-aware material smoothing.

        Minimises sum_ij w_ij ||M_i - M_j||^2 with ``w_ij`` combining distance,
        normal agreement and region labels, so a handle is never averaged into
        the shell behind it.  Implemented as Jacobi iterations of
        ``M <- (1-s) M + s * (W M / W 1)`` over the graph.
        """
        g = self.session.get(object_id)
        rs = self.session.regions.get(g.name)
        if region_id is not None:
            if rs is None:
                raise TargetNotFound("no regions", code="no_regions")
            idx = np.nonzero(rs.mask(region_id))[0]
        else:
            idx = self.session.selection.indices(g.name, None)
        if idx.size < 2:
            return {"updated": int(idx.size), "iterations": 0}
        labels = None
        if rs is not None and region_id is None:
            labels = rs.gaussian_labels()
            sel_labels = labels[idx]
        else:
            sel_labels = None
        e = build_graph(g.position[idx], g.ensure_normal()[idx], k=k, max_angle_deg=max_angle_deg,
                        labels=sel_labels, exclude_labels=sel_labels is not None)
        if len(e) == 0:
            return {"updated": 0, "iterations": 0}
        # edges are the only place smoothing propagates
        before = self.session.actions.snapshot()

        def fn():
            changed = {}
            for field in fields:
                vals = np.array(getattr(g, field), dtype=np.float64)
                cur = vals[idx]
                w2 = e.weight[:, None] if cur.ndim == 2 else e.weight
                for _ in range(iterations):
                    acc = np.zeros_like(cur)
                    np.add.at(acc, e.src, w2 * cur[e.dst])
                    np.add.at(acc, e.dst, w2 * cur[e.src])
                    wsum = np.zeros(len(idx))
                    np.add.at(wsum, e.src, e.weight)
                    np.add.at(wsum, e.dst, e.weight)
                    avg = acc / np.maximum(wsum[:, None] if cur.ndim == 2 else wsum, 1e-9)
                    upd = wsum > 0
                    cur = cur.copy()
                    cur[upd] = (1 - strength) * cur[upd] + strength * avg[upd]
                vals[idx] = np.clip(cur, 0, 1) if field != "albedo" else cur
                setattr(g, field, vals)
                changed[field] = float(np.abs(vals[idx] - np.asarray(before[g.name][field])[idx]).mean())
            return {"updated": int(len(idx)), "iterations": iterations, "strength": strength,
                    "edges": int(len(e)), "mean_change": changed, "fields": list(fields)}

        return self._edit("smooth_material", self._region_target(g.name, region_id), {"indices": idx}, fn)

    def preserve_boundary(self, region_id: str, erode: int = 1, object_id: Optional[str] = None) -> Dict[str, Any]:
        """ME-22: lock the region's boundary band so later edits cannot bleed across it."""
        g = self.session.get(object_id)
        rs = self.session.regions.get(g.name)
        if rs is None:
            raise TargetNotFound("no regions", code="no_regions")
        m = rs.mask(region_id)
        from gsblender.core.selection_util import boundary_band

        band = boundary_band(g, m, erode)
        locked = g.metadata.setdefault("boundary_locked", {})
        locked[region_id] = np.nonzero(band)[0]
        return {"region": region_id, "locked_gaussians": int(band.sum())}

    def enforce_region_consistency(self, region_id: Optional[str] = None, object_id: Optional[str] = None,
                                   fields=("albedo", "roughness", "metallic"), max_std: float = 0.05,
                                   mode: str = "pull_to_median") -> Dict[str, Any]:
        """ME-23: reduce parameter variance inside a region towards its robust median."""
        g, idx = self._resolve(object_id, region_id, None)
        if len(idx) < 2:
            return {"region": region_id, "updated": int(len(idx))}
        def fn():
            report = {}
            for f in fields:
                v = np.array(getattr(g, f), dtype=np.float64)
                med = np.median(v[idx], axis=0)
                std = float(np.mean(np.std(v[idx] - med, axis=0)))
                for _ in range(6):
                    v[idx] = 0.5 * v[idx] + 0.5 * med
                setattr(g, f, np.clip(v, 0, 1) if f != "albedo" else v)
                report[f] = {"std_before": std, "std_after": float(np.mean(np.std(np.asarray(getattr(g, f))[idx] - med, axis=0)))}
            return {"region": region_id, "updated": int(len(idx)), "fields": report}

        return self._edit("enforce_region_consistency", self._region_target(g.name, region_id), {"indices": idx}, fn)

    def detect_material_outliers(self, region_id: Optional[str] = None, object_id: Optional[str] = None,
                                 sigma: float = 3.0, fields=("roughness", "metallic", "albedo")) -> Dict[str, Any]:
        """ME-24: robust outlier detection (median absolute deviation)."""
        g, idx = self._resolve(object_id, region_id, None)
        out = {"region": region_id, "gaussians": len(idx), "outliers": {}}
        total = np.zeros(len(idx), dtype=bool)
        for f in fields:
            v = np.asarray(getattr(g, f))[idx]
            med = np.median(v, axis=0)
            mad = np.median(np.abs(v - med), axis=0) * 1.4826 + 1e-6
            z = np.abs(v - med) / mad
            flag = np.any(z > sigma, axis=-1) if v.ndim > 1 else z > sigma
            total |= flag
            out["outliers"][f] = {"count": int(flag.sum()), "ratio": float(flag.mean()) if len(idx) else 0.0}
        out["outliers"]["any"] = {"count": int(total.sum()), "indices_sample": idx[total][:50].tolist()}
        return out

    def restore_material_region(self, region_id: str, object_id: Optional[str] = None) -> Dict[str, Any]:
        """ME-25: restore a region to the material it had before its first edit."""
        g = self.session.get(object_id)
        base = g.metadata.get("region_baseline", {})
        if not base:
            raise GSBlenderError("no baseline stored for this object", code="no_baseline")
        rs = self.session.regions.get(g.name)
        if rs is None:
            raise TargetNotFound("no regions", code="no_regions")
        idx = np.nonzero(rs.mask(region_id))[0]

        def fn():
            restored = []
            for f, arr in base.items():
                cur = np.array(getattr(g, f))
                cur[idx] = np.asarray(arr)[idx]
                setattr(g, f, cur)
                restored.append(f)
            return {"region": region_id, "restored_fields": restored, "updated": int(len(idx))}

        return self._edit("restore_material_region", region_id, {"indices": idx}, fn)

    def compare_material_versions(self, checkpoint_a: Optional[str] = None, checkpoint_b: Optional[str] = None,
                                  object_id: Optional[str] = None, region_id: Optional[str] = None) -> Dict[str, Any]:
        """ME-26: compare material parameters between two checkpoints."""
        if checkpoint_a and checkpoint_b:
            diff = self.session.actions.compare_checkpoints(checkpoint_a, checkpoint_b)
            return {"checkpoints": [checkpoint_a, checkpoint_b], "comparison": diff}
        g, idx = self._resolve(object_id, region_id, None)
        recs = self.session.actions.records
        if len(recs) < 2:
            raise GSBlenderError("need at least two recorded material actions", code="empty_history")
        return {"recent": [recs[-2].summary(), recs[-1].summary()], "metrics_after": recs[-1].metrics_after}

    # ------------------------------------------------------- ME-27 .. ME-34
    def classify_material(self, region_id: Optional[str] = None, object_id: Optional[str] = None,
                          heuristic: bool = True) -> Dict[str, Any]:
        """ME-27: material class of a region (metal / plastic / ceramic / ...)."""
        g, idx = self._resolve(object_id, region_id, None)
        if len(idx) == 0:
            return {"region": region_id, "class": "unknown"}
        mat = g.material
        a = mat.albedo[idx]
        m = float(mat.metallic[idx].mean())
        r = float(mat.roughness[idx].mean())
        chroma = float(np.mean(a.max(1) - a.min(1)))
        lum = float(np.mean(a @ np.array([0.2126, 0.7152, 0.0722])))
        if m > 0.6:
            cls = "metal" if r < 0.45 else "brushed_metal"
        elif lum > 0.6 and r > 0.55:
            cls = "ceramic"
        elif r < 0.15 and chroma < 0.08:
            cls = "glass_or_glossy_plastic"
        elif chroma > 0.25:
            cls = "painted_wood_or_plastic"
        else:
            cls = "plastic_or_matte"
        conf = g.metadata.get("material_confidence")
        return {
            "region": region_id,
            "class": cls,
            "evidence": {"metallic": m, "roughness": r, "chroma": chroma, "luminance": lum},
            "confidence": float(np.asarray(conf)[idx].mean()) if conf is not None else None,
            "method": "physical heuristic" if heuristic else "model",
        }

    # --------------------------------------------------------- ME-28 .. ME-30
    # Shared observations: the splat colour de-lit by the rig, the specular
    # share under the rig, and how many views saw each point.  ``reconstruct_
    # material`` renders once and runs the three readers on the same data.
    def _observations(self, g, views=None, num_views: Optional[int] = None,
                      resolution: Optional[int] = None) -> Dict[str, Any]:
        """Multi-view material observations, cached for the current state version.

        Rendering while a destructive edit is open hands the edit's approval to
        the renderer's nested edits, so ``estimate_*`` never render: the
        observations are prepared beforehand (here, or by the SDK wrapper of
        ``reconstruct_material``) and only read inside the edit.
        """
        from gsblender.material.observations import material_observations

        n_views = int(num_views or g.metadata.get("observation_views", 12))
        res = int(resolution or g.metadata.get("observation_resolution", 384))
        # keyed on the geometry an estimate depends on, not on the state
        # version: a material write does not move a point, so the pass a tool
        # rendered before its edits stays the pass every later edit reads
        geom = (int(g.count), id(g.position), int(np.asarray(g.deleted, dtype=bool).sum()) if g.deleted is not None else 0,
                float(np.asarray(g.position[:1]).sum()) if g.count else 0.0,
                tuple(np.round(np.asarray(g.position[-1], dtype=np.float64), 6).tolist()) if g.count else ())
        # ``_prepared_observations`` looks up the geometry tuple at index 2
        key = ("material_observations", g.name, geom, int(g.count), n_views, res)
        cache = getattr(self.session, "_material_obs", None)
        if cache is None:
            cache = {}
            self.session._material_obs = cache
        if key not in cache:
            cache.clear()
            cache[key] = material_observations(self.session, g.name, views=views, num_views=n_views,
                                               resolution=res)
        return cache[key]

    def _prepared_observations(self, g) -> Dict[str, Any]:
        """The most recent observation pass, whatever the state version.

        A material edit moves no point, so the pass a workflow tool renders
        before its first edit stays valid for every later edit of the same run.
        """
        cache = getattr(self.session, "_material_obs", None) or {}
        hits = [v for k, v in cache.items() if k[1] == g.name and k[2] == int(g.count)]
        return hits[-1] if hits else self._observations(g)

    def _estimate(self, g, idx, field, values, ok, source, method):
        return {"indices": idx, "values": values, "ok": ok, "source": source, "method": method}

    def estimate_albedo(self, region_id: Optional[str] = None, object_id: Optional[str] = None,
                        views: Optional[int] = None, remove_specular: bool = True) -> Dict[str, Any]:
        """ME-28: albedo = the splat colour with the rig's lighting divided out.

        The lighting is measured by the renderer: the asset's own diffuse
        radiance at the point over what a white Lambertian returns under the
        same rig (``gsblender.material.observations``), so the colour no longer carries
        the baked-in lighting.  ``remove_specular`` also takes the measured
        specular share out.  Points no view saw keep their previous albedo and
        are counted in ``unobserved``.  The multi-view pass renders, so it is
        prepared before the edit opens.
        """
        g, idx = self._resolve(object_id, region_id, None)
        if region_id:
            # a region edit's undo point is the region's baseline, as for the
            # editing tools: an estimator that writes a region can be undone
            # back to what it found there
            self._baseline(g, "albedo")
        obs = self._observations(g, num_views=views)

        def fn():
            a = np.array(g.albedo, dtype=np.float64)
            seen = obs["seen"][idx]
            est = obs["albedo"][idx].astype(np.float64)
            if remove_specular:
                # the measured specular share of the radiance is not albedo;
                # the remaining share of the lighting is the reflectance
                est = np.clip(est * (1.0 - np.clip(obs["gloss"][idx], 0, 1))[:, None], 0.0, 1.0)
            a[idx[seen]] = est[seen]
            g.albedo = a
            self._sync_sh(g, idx[seen])
            g.metadata["albedo_source"] = "delit_multiview"
            conf = np.array(g.metadata.get("material_confidence", np.ones(g.count, dtype=np.float32)), dtype=np.float32)
            conf[idx[seen]] = np.clip(0.5 + 0.5 * np.clip(obs["cosine"][idx[seen]], 0, 1), 0, 1)
            conf[idx[~seen]] = np.minimum(conf[idx[~seen]], 0.3)
            g.metadata["material_confidence"] = conf
            return {"updated": int(seen.sum()), "unobserved": int((~seen).sum()),
                    "mean": float(est[seen].mean()) if seen.any() else None,
                    "views": int(obs["views"]), "method": "delit_multiview"}

        return self._edit("estimate_albedo", self._region_target(g.name, region_id), {"indices": idx}, fn)

    def estimate_roughness(self, region_id: Optional[str] = None, object_id: Optional[str] = None,
                           k: int = 8) -> Dict[str, Any]:
        """ME-29: roughness from the measured specular share and strength.

        ``gloss`` is specular / (diffuse + specular) of the point under the rig,
        measured per view and averaged: a mirror returns most of its radiance as
        specular (roughness low), cloth almost none (roughness high).  A share
        alone cannot tell a blurry lobe from a bright one, so the measured
        specular strength scales it.  Points without a measurement keep their
        value.
        """
        g, idx = self._resolve(object_id, region_id, None)
        if region_id:
            # a region edit's undo point is the region's baseline, as for the
            # editing tools: an estimator that writes a region can be undone
            # back to what it found there
            self._baseline(g, "roughness")
        obs = self._observations(g)

        def fn():
            r = np.array(g.roughness, dtype=np.float64)
            seen = obs["seen"][idx]
            share = np.clip(obs["gloss"][idx][seen], 0.0, 1.0)
            strength = np.clip(obs["specular_strength"][idx][seen], 0.0, 1.0) if "specular_strength" in obs else 1.0
            # share 0 -> rough surface (0.85), a bright 75 % share -> polished (0.06)
            est = np.clip(0.85 - 1.05 * share * np.maximum(strength, 0.25), 0.05, 0.95)
            r[idx[seen]] = est
            g.roughness = r
            g.metadata["roughness_source"] = "measured_specular_share"
            return {"updated": int(seen.sum()), "unobserved": int((~seen).sum()),
                    "mean": float(est.mean()) if seen.any() else None,
                    "mean_gloss": float(share.mean()) if share.size else None,
                    "method": "measured_specular_share"}

        return self._edit("estimate_roughness", self._region_target(g.name, region_id), {"indices": idx}, fn)

    def estimate_metallic(self, region_id: Optional[str] = None, object_id: Optional[str] = None) -> Dict[str, Any]:
        """ME-30: metallic from specular strength on a low-chroma base.

        A dielectric has a weak, white specular lobe (F0 = 0.04); a metal has a
        strong one, tinted by its albedo, even when its chroma is low — which is
        why "low chroma ⇒ metal" called steel non-metal and white cloth metal.
        The measured ``gloss`` share times a low-chroma weight decides; a
        coloured, high-chroma surface (cloth, paint) stays dielectric.
        """
        g, idx = self._resolve(object_id, region_id, None)
        if region_id:
            # a region edit's undo point is the region's baseline, as for the
            # editing tools: an estimator that writes a region can be undone
            # back to what it found there
            self._baseline(g, "metallic")
        obs = self._observations(g)

        def fn():
            a = np.array(g.albedo, dtype=np.float64)
            seen = obs["seen"][idx]
            mx = a[idx].max(1)
            chroma = (mx - a[idx].min(1)) / np.maximum(mx, 1e-6)
            colourless = np.clip((0.35 - chroma) / 0.20, 0.0, 1.0)
            share = np.clip(obs["gloss"][idx], 0.0, 1.0)
            strength = np.clip((share - 0.25) / 0.45, 0.0, 1.0)
            est = np.where(seen, strength * colourless, np.zeros(len(idx)))
            m = np.array(g.metallic, copy=True)  # copy: in-place edit below
            m[idx[seen]] = est[seen]
            g.metallic = m
            g.metadata["metallic_source"] = "specular_strength_low_chroma"
            return {"updated": int(seen.sum()), "unobserved": int((~seen).sum()),
                    "mean": float(est[seen].mean()) if seen.any() else None,
                    "high_ratio": float((est[seen] > 0.6).mean()) if seen.any() else None,
                    "method": "specular_strength_low_chroma"}

        return self._edit("estimate_metallic", self._region_target(g.name, region_id), {"indices": idx}, fn)

    def reconstruct_material(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                             use_prior: bool = True, iterations: int = 2, smooth: bool = True) -> Dict[str, Any]:
        """ME-31: full per-gaussian material reconstruction (albedo, roughness, metallic, confidence)."""
        g = self.session.get(object_id)
        g, idx = self._resolve(g.name, region_id, None)
        if region_id:
            # a region edit's undo point is the region's baseline, as for the
            # editing tools: an estimator that writes a region can be undone
            # back to what it found there
            self._baseline(g, "albedo")
        # the edit this call opens edits the object it resolved, even though
        # the estimators it runs resolve themselves again
        self._last_target = {"region_id": region_id, "object_id": g.name}
        prior = g.metadata.get("material_prior", {}).get(region_id or "*")
        # one multi-view observation pass, three readers: the estimates are
        # correlated by construction and must come from the same rig.  The
        # pass renders, so it runs before the edit opens (the renderer's nested
        # edits are not what this call declares).
        n_views = int(g.metadata.get("observation_views", 12))

        def fn():
            self.estimate_albedo(region_id, g.name, views=n_views)
            self.estimate_roughness(region_id, g.name)
            self.estimate_metallic(region_id, g.name)
            if use_prior and prior:
                a = np.array(g.albedo, copy=True)
                if prior.get("albedo") is not None:
                    a[idx] = np.asarray(prior["albedo"])
                g.albedo = a
                if prior.get("roughness") is not None:
                    r = np.array(g.roughness, copy=True)
                    r[idx] = prior["roughness"]
                    g.roughness = r
                if prior.get("metallic") is not None:
                    m = np.array(g.metallic, copy=True)  # copy: in-place edit below
                    m[idx] = prior["metallic"]
                    g.metallic = m
            if smooth:
                self.smooth_material(region_id, g.name, strength=0.5, iterations=iterations)
            conf = np.asarray(g.metadata.get("material_confidence", np.ones(g.count)))
            g.metadata["material_confidence"] = np.clip(conf * 0.9, 0, 1)
            g.metadata["material_status"] = "reconstructed"
            return {
                "region": region_id, "gaussians": int(len(idx)),
                "mean_albedo": g.albedo[idx].mean(0).tolist() if len(idx) else None,
                "mean_roughness": float(g.roughness[idx].mean()) if len(idx) else None,
                "mean_metallic": float(g.metallic[idx].mean()) if len(idx) else None,
                "steps": ["estimate_albedo", "estimate_roughness", "estimate_metallic"] + (["smooth"] if smooth else []),
            }

        return self._edit("reconstruct_material", self._region_target(g.name, region_id), {"indices": idx}, fn)

    def estimate_sh_base_colour(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                                num_views: int = 12, resolution: int = 256, elevations=None,
                                remove_specular: bool = True, min_confidence: float = 0.0,
                                ) -> Dict[str, Any]:
        """ME-35: SH -> PBR base colour from the views that *show* each splat.

        The material readers ME-28..31 de-light the SH DC term with one
        lighting sample per splat.  A shaded 3DGS stores its lighting in the
        SH *as a function of the view*, so that is exactly the information
        this pass uses (``gsblender.material.base_colour``): every orbit view
        contributes the splats its owner map shows, each read along the
        splat-to-eye direction the renderer shades it with and divided by the
        renderer's own white-Lambertian probe at that splat; a splat every
        view hid is read in its normal's neighbourhood instead.  Splats a
        view hid behind another are not readings of the point (the raster's
        occlusion, not an assumption), saturated reads carry no information
        and do not vote, and a splat with no readable read takes its nearest
        well-read neighbour's value (``unexplained``).

        The pass renders, so it is prepared before the edit opens; with
        ``region_id`` only that region's splats are written.
        """
        g, idx = self._resolve(object_id, region_id, None)
        if region_id:
            # a region edit's undo point is the region's baseline, as for the
            # editing tools: an estimator that writes a region can be undone
            # back to what it found there
            self._baseline(g, "albedo")
        from gsblender.material import base_colour as bc

        # the multi-view pass renders: run it before ``_edit`` opens
        result = bc.sh_to_base_colour(self.session, g.name, num_views=num_views,
                                      resolution=resolution, elevations=elevations,
                                      remove_specular=remove_specular)

        def fn():
            a = np.array(g.albedo, dtype=np.float64)
            seen = np.asarray(result["seen"])[idx]
            conf = np.asarray(result["confidence"])[idx]
            take = seen & (conf >= float(min_confidence))
            est = np.asarray(result["albedo"], dtype=np.float64)[idx]
            a[idx[take]] = est[take]
            g.albedo = a
            g.metadata["albedo_source"] = bc.BASE_COLOUR_METHOD
            material_conf = np.array(g.metadata.get("material_confidence",
                                                    np.ones(g.count, dtype=np.float32)), dtype=np.float32)
            material_conf[idx[take]] = np.maximum(material_conf[idx[take]], np.clip(conf[take], 0, 1))
            material_conf[idx[~take]] = np.minimum(material_conf[idx[~take]], 0.3)
            g.metadata["material_confidence"] = material_conf
            out = bc.summary(result)
            out.update({"updated": int(take.sum()), "unobserved": int((~take).sum()),
                        "region": region_id})
            return out

        return self._edit("estimate_sh_base_colour", self._region_target(g.name, region_id),
                          {"indices": idx}, fn)

    def reconstruct_region_material(self, region_id: str, object_id: Optional[str] = None,
                                    use_prior: bool = True) -> Dict[str, Any]:
        """ME-32: region-level reconstruction using neighbourhood statistics."""
        g = self.session.get(object_id)
        rs = self.session.regions.get(g.name)
        if rs is None:
            raise TargetNotFound("no regions", code="no_regions")
        m = rs.mask(region_id)
        unobserved = rs.unobserved(region_id)
        out = self.reconstruct_material(g.name, region_id, use_prior=use_prior)
        filled = 0
        if unobserved.any() and m.sum() > unobserved.sum():
            src = np.nonzero(m & ~unobserved)[0]
            nn, _ = knn(g.position[src], g.position[np.nonzero(unobserved)[0]], 1)
            dst = np.nonzero(unobserved)[0]
            ok = nn[:, 0] >= 0
            for f in ("albedo", "roughness", "metallic"):
                arr = np.array(getattr(g, f))
                arr[dst[ok]] = np.asarray(getattr(g, f))[src[nn[ok, 0]]]
                setattr(g, f, arr)
            filled = int(ok.sum())
        out["filled_unobserved"] = filled
        return out

    def fuse_multiview_material(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                                num_views: int = 12, threshold: float = 0.5) -> Dict[str, Any]:
        """ME-33: multi-view fusion - keep parameters consistent across all rendered views."""
        g = self.session.get(object_id)
        idx = self._resolve(g.name, region_id, None)[1]
        cam_mgr = self.session.views.cameras
        cams = cam_mgr.generate_turntable_views(g.name, num_frames=num_views)
        from gsblender.perception.gaussian_raster import rasterize

        counts = np.zeros(g.count)
        for cam in cams:
            r = rasterize(g, cam.viewmatrix, cam.projection, int(cam.width), int(cam.height))
            vis = r.visible_counts > 0
            counts += vis
        base = g.albedo[idx].mean(0) if len(idx) else np.array([0.5, 0.5, 0.5])
        r_med = float(np.median(g.roughness[idx])) if len(idx) else 0.5
        m_med = float(np.median(g.metallic[idx])) if len(idx) else 0.0

        def fn():
            a = np.array(g.albedo, copy=True)
            a[idx] = base
            g.albedo = a
            r = np.array(g.roughness, copy=True)
            r[idx] = r_med
            g.roughness = r
            m = np.array(g.metallic, copy=True)  # copy: in-place edit below
            m[idx] = m_med
            g.metallic = m
            conf = np.full(g.count, threshold, dtype=np.float32)
            conf[idx] = np.clip(counts[idx] / max(num_views, 1), 0, 1).astype(np.float32)
            g.metadata["material_confidence"] = conf
            g.metadata["material_status"] = "fused_multiview"
            return {"region": region_id, "views": num_views, "fused_gaussians": int(len(idx)),
                    "views_per_gaussian_median": float(np.median(counts[idx])) if len(idx) else 0.0}

        return self._edit("fuse_multiview_material", self._region_target(g.name, region_id), {"indices": idx}, fn)

    def estimate_material_confidence(self, object_id: Optional[str] = None, region_id: Optional[str] = None,
                                     num_views: int = 12) -> Dict[str, Any]:
        """ME-34: confidence per gaussian from view coverage and parameter plausibility."""
        g = self.session.get(object_id)
        idx = self._resolve(g.name, region_id, None)[1]
        cams = self.session.views.cameras.generate_turntable_views(g.name, num_frames=num_views)
        from gsblender.perception.gaussian_raster import rasterize

        cov = np.zeros(g.count)
        for cam in cams:
            r = rasterize(g, cam.viewmatrix, cam.projection, int(cam.width), int(cam.height))
            cov += r.visible_counts > 0
        coverage = np.clip((cov / max(num_views, 1)) ** 0.5, 0, 1)
        conf = coverage
        if g.name in self.session.regions:
            rs = self.session.regions[g.name]
            unobserved = np.zeros(g.count, dtype=bool)
            for name in rs.material:
                unobserved |= rs.unobserved(name)
            conf = np.where(unobserved, conf * 0.5, conf)
        g.metadata["material_confidence"] = conf.astype(np.float32)
        return {
            "region": region_id, "views": num_views,
            "mean_confidence": float(conf[idx].mean()) if len(idx) else 0.0,
            "low_confidence_ratio": float((conf[idx] < 0.5).mean()) if len(idx) else 0.0,
        }


# ------------------------------------------------------------------ helpers
def _hist(v: np.ndarray, bins: int = 16) -> Dict[str, Any]:
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    if v.size == 0:
        return {"counts": [], "edges": []}
    if v.min() >= 0 and v.max() <= 1:
        h, edges = np.histogram(v, bins=bins, range=(0, 1))
    else:
        h, edges = np.histogram(v, bins=bins)
    return {"counts": h.tolist(), "edges": edges.tolist(), "mean": float(v.mean()), "std": float(v.std())}


def _srgb8(rgb: np.ndarray) -> List[int]:
    from gsblender.perception.image_io import linear_to_srgb

    return [int(round(c * 255)) for c in linear_to_srgb(np.clip(rgb, 0, 1))]


def _roughness_estimate(g: GaussianObject, idx: np.ndarray, k: int = 8) -> Dict[str, Any]:
    """Local albedo residual + SH view-dependent variance -> roughness in [0.05, 1]."""
    pts = g.position[idx]
    if len(idx) < k + 2:
        return {"roughness": np.clip(g.roughness[idx], 0, 1), "method": "fallback"}
    nn, nd = knn(pts, pts, min(k, len(pts) - 1))
    alb = g.albedo[idx].astype(np.float64)
    valid = nn >= 0
    acc = np.zeros_like(alb)
    cnt = np.zeros(len(idx))
    rows = np.repeat(np.arange(len(idx)), valid.sum(1))
    cols = nn[valid]
    acc[rows] += alb[cols]
    cnt[rows] += 1
    mean = acc / np.maximum(cnt[:, None], 1)
    resid = np.linalg.norm(alb - mean, axis=1)
    scale = np.median(nd[valid]) if valid.any() else 1.0
    rough = np.clip(0.15 + 0.85 * (resid / max(scale, 1e-6)), 0.05, 1.0)
    if g.sh_rest.size:
        vd = np.abs(g.sh_rest[idx]).reshape(len(idx), 3, -1).mean(axis=2).mean(axis=1)
        rough = np.clip(0.7 * rough + 0.3 * np.clip(vd / max(float(np.median(vd)), 1e-6) * 0.6, 0, 1), 0.05, 1.0)
    return {"roughness": rough.astype(np.float32), "method": "albedo_residual + sh_variance"}
