"""Scene Understanding (SU-01 ... SU-16).

The module's final output is meant to be an AI-readable scene description, not
raw PLY data (see the development plan, section 2).  Two sources are supported:

- **asset mode** (always available): everything is derived from the loaded
  :class:`GaussianObject` s;
- **Blender mode**: when a ``bpy`` session (or the Blender-MCP bridge) is
  passed as ``blender``, object transforms / hierarchy / lights / cameras are
  read from the Blender scene and merged with the asset data.

Every method returns plain dicts (JSON safe) so the same functions back the
Python SDK, the MCP tools and the HTTP API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np



def _vec(v) -> List[float]:
    """A numpy vector as a JSON-safe list of floats."""
    return [float(x) for x in np.asarray(v, dtype=np.float64).reshape(-1)]


def _stats(values: np.ndarray) -> Dict[str, float]:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.size == 0:
        return {"count": 0}
    q = np.percentile(v, [1, 5, 25, 50, 75, 95, 99])
    return {
        "count": int(v.size),
        "min": float(v.min()),
        "p1": float(q[0]),
        "p5": float(q[1]),
        "p25": float(q[2]),
        "median": float(q[3]),
        "p75": float(q[4]),
        "p95": float(q[5]),
        "p99": float(q[6]),
        "max": float(v.max()),
        "mean": float(v.mean()),
        "std": float(v.std()),
    }


class SceneUnderstanding:
    """Read-only inspection of gaussian assets and the Blender scene."""

    def __init__(self, session, blender=None):
        self.session = session
        self.blender = blender

    # ------------------------------------------------------------ scene info
    def get_scene_info(self) -> Dict[str, Any]:
        """SU-01: scene-level summary."""
        objs = self.session.objects
        info: Dict[str, Any] = {
            "session_id": self.session.session_id,
            "active_object": self.session.active_object,
            "object_count": len(objs),
            "objects": [],
            "regions": {name: len(rs.labels) for name, rs in self.session.regions.items()},
            "state_version": self.session.version,
            "renderer": self.session.config.renderer,
            "representation_types": sorted({o.representation for o in objs.values()}),
            "total_gaussians": int(sum(o.count for o in objs.values())),
            "cameras": sorted(self.session.cameras),
            "workdir": str(self.session.session_dir),
        }
        for o in objs.values():
            info["objects"].append(
                {
                    "id": o.name,
                    "representation": o.representation,
                    "gaussian_count": o.count,
                    "active_count": int((~o.deleted).sum()),
                }
            )
        if self.blender is not None:
            try:
                bscene = self.blender.get_scene_info() if hasattr(self.blender, "get_scene_info") else None
                if bscene is not None:
                    info["blender_scene"] = bscene if isinstance(bscene, dict) else str(bscene)
            except Exception as exc:  # pragma: no cover - bridge failures are reported, not raised
                info["blender_scene_error"] = str(exc)
        return info

    def list_objects(self) -> List[Dict[str, Any]]:
        """SU-02: all objects, gaussian assets first then (optionally) Blender objects."""
        out = []
        for o in self.session.objects.values():
            out.append(
                {
                    "id": o.name,
                    "kind": "gaussian",
                    "representation": o.representation,
                    "gaussian_count": o.count,
                    "source": o.source_path,
                    # which asset a call that leaves object_id out edits
                    "active": o.name == self.session.active_object,
                }
            )
        if self.blender is not None and hasattr(self.blender, "list_objects"):
            try:
                b = self.blender.list_objects()
                for item in b if isinstance(b, list) else []:
                    d = item if isinstance(item, dict) else {"name": str(item)}
                    d.setdefault("kind", "blender")
                    out.append(d)
            except Exception as exc:  # pragma: no cover
                out.append({"kind": "blender_error", "error": str(exc)})
        return out

    def get_object_info(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        """SU-03: detailed description of one asset (AI readable scene description)."""
        g = self.session.get(object_id)
        mat = g.material
        info = g.to_dict()
        info.update(
            {
                "attribute_ranges": {
                    "opacity": _stats(g.opacity),
                    "scale": [_stats(g.scale[:, i]) for i in range(3)],
                    "roughness": _stats(mat.roughness),
                    "metallic": _stats(mat.metallic),
                    "albedo": [_stats(mat.albedo[:, i]) for i in range(3)],
                },
                "sh_bands": int(g.sh_bands),
                "has_normals": bool(g.normal is not None),
                "regions": sorted(self.session.regions[g.name].labels) if g.name in self.session.regions else [],
                "transform": self.get_object_transform(g.name) if g.name else None,
            }
        )
        if self.blender is not None and hasattr(self.blender, "get_object_bounds"):
            try:
                info["blender_transform"] = self.get_object_transform(g.name, prefer_blender=True)
            except Exception:  # pragma: no cover
                pass
        return info

    def get_selected_objects(self) -> Dict[str, Any]:
        """SU-04: session selection (gaussians / regions) plus Blender object selection."""
        sel = {}
        for name in self.session.objects:
            mask = self.session.selection.get_selection(name)
            sel[name] = int(mask.sum())
        out: Dict[str, Any] = {
            "selected_gaussians": sel,
            "selected_total": int(sum(sel.values())),
            "selected_by_object": {
                name: self.session.regions[name].by_id() if name in self.session.regions else {}
                for name in self.session.objects
            },
        }
        if self.blender is not None:
            try:
                out["blender_selected"] = (
                    self.blender.get_selected_objects()
                    if hasattr(self.blender, "get_selected_objects")
                    else None
                )
            except Exception as exc:  # pragma: no cover
                out["blender_error"] = str(exc)
        return out

    def get_object_hierarchy(self) -> List[Dict[str, Any]]:
        """SU-05: parent/child hierarchy (assets are flat; Blender tree is merged)."""
        roots = [{"id": n, "kind": "gaussian", "children": []} for n in self.session.objects]
        if self.blender is not None and hasattr(self.blender, "get_object_hierarchy"):
            try:
                roots += self.blender.get_object_hierarchy()
            except Exception as exc:  # pragma: no cover
                roots.append({"id": "<blender>", "error": str(exc)})
        return roots

    def get_object_bounds(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        """SU-06: axis aligned bounds that include gaussian extent."""
        g = self.session.get(object_id)
        lo, hi = g.bounds()
        # plain floats: this dict is a tool result, and a caller that json.dumps
        # it directly (a Benchmark roll-out, a harness) must not have to know
        # about ndarrays
        return {
            "object": g.name,
            "min": _vec(lo),
            "max": _vec(hi),
            "center": _vec((lo + hi) * 0.5),
            "size": _vec(hi - lo),
            "radius": float(np.linalg.norm(hi - lo) * 0.5),
        }

    def get_object_transform(self, object_id: Optional[str] = None, prefer_blender: bool = False) -> Dict[str, Any]:
        """SU-07: position / rotation / scale.

        Gaussian assets loaded from PLY are stored in world space (identity
        transform).  When Blender knows the object, its matrix_world is
        reported as well.
        """
        g = self.session.get(object_id)
        out: Dict[str, Any] = {
            "object": g.name,
            "location": [0.0, 0.0, 0.0],
            "rotation_euler_deg": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
            "matrix_world": np.eye(4).tolist(),
            "center": _vec(g.center()),
        }
        if self.blender is not None and hasattr(self.blender, "get_object_transform"):
            try:
                b = self.blender.get_object_transform(g.name)
                if isinstance(b, dict):
                    out["blender"] = b
                    if prefer_blender:
                        out.update({k: b[k] for k in ("location", "rotation_euler_deg", "scale") if k in b})
            except Exception as exc:  # pragma: no cover
                out["blender_error"] = str(exc)
        return out

    def get_scene_lighting(self) -> Dict[str, Any]:
        """SU-08: current lighting configuration (assets: none by default)."""
        env = self.session.environment.describe()
        out: Dict[str, Any] = {"environment": env, "direct_lights": env.get("direct_lights", [])}
        if self.blender is not None and hasattr(self.blender, "get_scene_lighting"):
            try:
                out["blender"] = self.blender.get_scene_lighting()
            except Exception as exc:  # pragma: no cover
                out["blender_error"] = str(exc)
        return out

    # ------------------------------------------------------- gaussian reads
    def get_gaussian_count(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        """SU-09: total / active / per-visibility gaussian counts."""
        g = self.session.get(object_id)
        vis = g.metadata.get("visible_counts")
        out = {
            "object": g.name,
            "gaussian_count": int(g.count),
            "active_count": int((~g.deleted).sum()),
            "deleted_count": int(g.deleted.sum()),
        }
        if vis is not None:
            vis = np.asarray(vis)
            out["ever_visible_in_session"] = int((vis > 0).sum())
            out["frames_captured"] = len(g.metadata.get("captured_views", []))
        return out

    def get_gaussian_attributes(self, object_id: Optional[str] = None, names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """SU-10: the gaussian attribute schema and available attributes."""
        g = self.session.get(object_id)
        schema = [
            {"name": "position", "shape": ["N", 3], "unit": "world", "writable": True, "tool": "GE-01"},
            {"name": "rotation", "shape": ["N", 4], "unit": "quaternion wxyz", "writable": True, "tool": "GE-02"},
            {"name": "scale", "shape": ["N", 3], "unit": "world (linear)", "writable": True, "tool": "GE-03"},
            {"name": "opacity", "shape": ["N"], "unit": "[0,1]", "writable": True, "tool": "GE-04"},
            {"name": "normal", "shape": ["N", 3], "unit": "unit vector", "writable": True, "tool": "GE-05",
             "estimated": bool(g.normal is None)},
            {"name": "albedo", "shape": ["N", 3], "unit": "linear RGB", "writable": True, "tool": "ME-09"},
            {"name": "roughness", "shape": ["N"], "unit": "[0,1]", "writable": True, "tool": "ME-10"},
            {"name": "metallic", "shape": ["N"], "unit": "[0,1]", "writable": True, "tool": "ME-11"},
            {"name": "sh_dc", "shape": ["N", 3], "unit": "SH coefficient", "writable": True, "tool": "-"},
            {"name": "sh_rest", "shape": ["N", g.sh_rest.shape[1] if g.sh_rest.size else 0], "unit": "SH coefficients",
             "writable": True, "tool": "-"},
        ]
        extra = [{"name": k, "shape": [int(len(v))], "writable": False, "source": "ply_extra"}
                 for k, v in g.extra_properties.items()]
        if names:
            keep = set(names)
            schema = [s for s in schema if s["name"] in keep]
            extra = [e for e in extra if e["name"] in keep]
        return {
            "object": g.name,
            "representation": g.representation,
            "gaussian_count": g.count,
            "attributes": schema,
            "extra_attributes": extra,
        }

    def get_gaussian_statistics(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        """SU-11: statistics of position / scale / opacity / material parameters."""
        g = self.session.get(object_id)
        active = ~g.deleted
        mat = g.material
        return {
            "object": g.name,
            "position": [
                {"axis": "x", **_stats(g.position[active, 0])},
                {"axis": "y", **_stats(g.position[active, 1])},
                {"axis": "z", **_stats(g.position[active, 2])},
            ],
            "scale": [
                {"axis": i, **_stats(g.scale[active, i])} for i in range(3)
            ],
            "scale_volume": _stats(np.prod(g.scale[active], axis=1)),
            "opacity": _stats(g.opacity[active]),
            "albedo_luminance": _stats(mat.albedo[active] @ np.array([0.2126, 0.7152, 0.0722])),
            "roughness": _stats(mat.roughness[active]),
            "metallic": _stats(mat.metallic[active]),
            "density": {
                "gaussians_per_volume": float(active.sum() / max(np.prod(g.bounds()[1] - g.bounds()[0]), 1e-12)),
            },
        }

    def get_sh_attributes(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        """SU-12: spherical harmonics degree / coefficient statistics."""
        g = self.session.get(object_id)
        out = {
            "object": g.name,
            "degree": int(g.sh_degree),
            "bands": int(g.sh_bands),
            "coefficients_per_channel": int(g.sh_rest.shape[1] // 3) if g.sh_rest.size else 0,
            "dc": [_stats(g.sh_dc[:, i]) for i in range(3)],
            "dc_to_rgb": [_stats(dc) for dc in (np.clip(0.28209479177387814 * g.sh_dc + 0.5, 0, 1).T)],
        }
        if g.sh_rest.size:
            rest = g.sh_rest.astype(np.float64)
            out["rest_abs_mean_by_band"] = []
            start = 0
            for band in range(1, g.sh_degree + 1):
                k = 3 if band == 1 else (5 if band == 2 else 7)
                block = rest[:, start:start + k]
                out["rest_abs_mean_by_band"].append({"band": band, "abs_mean": float(np.abs(block).mean())})
                start += k
        return out

    def get_gaussian_distribution(self, object_id: Optional[str] = None, bins: int = 16) -> Dict[str, Any]:
        """SU-13: spatial distribution - PCA axes, occupancy histogram, grid density."""
        g = self.session.get(object_id)
        p = g.position[~g.deleted].astype(np.float64)
        from gsblender.core.pointcloud import principal_axes

        center, axes = principal_axes(p)
        proj = (p - center) @ axes
        lo = proj.min(0)
        hi = proj.max(0)
        hist = []
        for ax in range(3):
            h, edges = np.histogram(proj[:, ax], bins=bins)
            hist.append({"axis": ax, "counts": h.tolist(), "edges": _vec(edges)})
        return {
            "object": g.name,
            "centroid": _vec(center),
            "principal_axes": [_vec(r) for r in np.asarray(axes)],
            "axes_extent": _vec(hi - lo),
            "projected_extent": {"min": _vec(lo), "max": _vec(hi)},
            "histograms": hist,
            "extent_ratio": float((hi - lo).max() / max((hi - lo).min(), 1e-9)),
            "planarity": float(np.linalg.svd(p - center, compute_uv=False)[-1] / max((p - center).std() * np.sqrt(len(p)), 1e-9)),
        }

    def get_gaussian_visibility(self, object_id: Optional[str] = None, camera_id: Optional[str] = None) -> Dict[str, Any]:
        """SU-14: visibility statistics (from captured views or a fresh camera render)."""
        g = self.session.get(object_id)
        counts = g.metadata.get("visible_counts")
        out: Dict[str, Any] = {"object": g.name}
        if counts is not None:
            counts = np.asarray(counts)
            out.update(
                {
                    "views": int(g.metadata.get("captured_view_count", 1)),
                    "visible_gaussians": int((counts > 0).sum()),
                    "visible_ratio": float((counts > 0).mean()),
                    "mean_pixel_support": float(counts[counts > 0].mean()) if (counts > 0).any() else 0.0,
                }
            )
            if g.metadata.get("view_visible"):
                out["per_view_visible"] = [
                    {"camera_id": c, "visible": int(v)}
                    for c, v in zip(g.metadata.get("captured_views", []), g.metadata["view_visible"])
                ]
        else:
            out["message"] = "no visibility captured yet; render a view (CO-16 / CO-08) or call get_view_visibility (CO-15)"
        return out

    def get_gaussian_normal(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        """SU-15: normals / normal estimate statistics."""
        g = self.session.get(object_id)
        n = g.ensure_normal()
        active = ~g.deleted
        up = n[active, 2]
        return {
            "object": g.name,
            "source": "estimated" if g.normal_estimated else "stored",
            "mean_normal": _vec(n[active].mean(0)),
            "up_ratio": float((up > 0).mean()),
            "horizontal_ratio": float((np.abs(up) < 0.3).mean()),
            "down_ratio": float((up < 0).mean()),
            "mean_abs_components": _vec(np.abs(n[active]).mean(0)),
            "degenerate_count": int((np.linalg.norm(n[active], axis=1) < 0.5).sum()),
        }

    def get_gaussian_material(self, object_id: Optional[str] = None, region_id: Optional[str] = None) -> Dict[str, Any]:
        """SU-16: material parameters (optionally restricted to a region)."""
        g = self.session.get(object_id)
        mask = ~g.deleted
        if region_id is not None:
            mask &= self.session.regions[g.name].mask(region_id)
        mat = g.material
        return {
            "object": g.name,
            "region": region_id,
            "gaussian_count": int(mask.sum()),
            "albedo": {
                "mean": _vec(mat.albedo[mask].mean(0)) if mask.any() else [0.0, 0.0, 0.0],
                "std": _vec(mat.albedo[mask].std(0)) if mask.any() else [0.0, 0.0, 0.0],
                "stats_r": _stats(mat.albedo[mask, 0]),
            },
            "roughness": _stats(mat.roughness[mask]),
            "metallic": _stats(mat.metallic[mask]),
            "brdf_type": "disney-like metallic workflow (GGX, Smith) - see renderer/brdf",
            "material_status": g.metadata.get("material_status", "partially_reconstructed"),
            "sources": {
                "albedo": g.metadata.get("albedo_source", "initial_sh_dc"),
                "roughness": g.metadata.get("roughness_source", "heuristic"),
                "metallic": g.metadata.get("metallic_source", "heuristic"),
            },
            "uncertainty_available": "material_confidence" in g.metadata,
        }
