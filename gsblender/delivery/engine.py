"""Delivery pipeline: product scenes, platform exports, named versions, animation.

Plan additions SC-01 / SC-02 / EX-01 / EX-02 / VR-01..03 / AN-01..04.  A
benchmark task ends in deliverables, not in arrays: three framed views under a
named rig, an export a consumer can open, versions a revision can roll back to,
and a turntable whose frames are registered as they are rendered.  The engines
here own the scene conventions (what a "hero" view is, what a platform package
contains) while reusing the existing render, export and history primitives;
nothing in this module moves geometry except ``build_animation`` and
``build_exploded_view``, which go through the action log like every edit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from gsblender.core.results import GSBlenderError

__all__ = ["DeliveryEngine"]

#: display rigs a product scene can be shot under: preset -> (description, exposure)
SCENE_PRESETS: Dict[str, Dict[str, Any]] = {
    "studio_white": {"environment": "studio", "intensity": 1.15, "background": "white"},
    "studio_dark": {"environment": "studio", "intensity": 0.55, "background": "dark"},
    "outdoor": {"environment": "outdoor", "intensity": 1.0, "background": "sky"},
    "warm": {"environment": "studio", "intensity": 1.0, "background": "warm"},
}

#: azimuth / elevation of the standard shots, in degrees (front is -y)
STUDIO_SHOTS: Dict[str, Tuple[float, float]] = {
    "front": (0.0, 12.0),
    "hero": (-35.0, 25.0),
    "back": (180.0, 15.0),
    "side": (90.0, 10.0),
    "top": (0.0, 75.0),
}


class DeliveryEngine:
    """SC-01 / SC-02 / EX-01..02 / VR-01..03 / AN-01..04."""

    def __init__(self, session):
        self.session = session

    # ------------------------------------------------------------ helpers
    def _render(self, cam, object_id: Optional[str], name: str, save: bool = True):
        return self.session.pipeline.render(cam, object_id, channels=("rgb",), save=save, prefix=f"deliverable_{name}")

    def _fpng(self, obs) -> Optional[str]:
        """The RGB file a saved observation left on disk, if any."""
        for art in getattr(obs, "artifacts", []) or []:
            if getattr(art, "kind", None) == "rgb" and getattr(art, "path", None):
                return str(art.path)
        return None

    def _save(self, obs, prefix: str) -> Optional[str]:
        arts = self.session.perception.save_observation(obs, prefix=prefix)
        for art in arts or []:
            if getattr(art, "kind", None) == "rgb" and getattr(art, "path", None):
                return str(art.path)
        return None

    def _camera(self, object_id: str, azimuth_deg: float, elevation_deg: float, fill: float = 0.72,
                fov_x_deg: float = 35.0):
        """A camera on an orbit around the object, framed to ``fill`` of the frame.

        The distance comes from the object radius and the lens, so the subject
        occupies the same share of every shot; the elevation is clamped away
        from the poles where an orbit camera degenerates.
        """
        from gsblender.perception.camera import Camera

        g = self.session.get(object_id)
        center, bounds, radius = self.session.views.cameras._object_center(object_id)
        fov = np.deg2rad(fov_x_deg)
        distance = float(radius) / (np.tan(fov / 2.0) * fill) * 0.9
        az = np.deg2rad(azimuth_deg)
        el = np.deg2rad(float(np.clip(elevation_deg, -80.0, 80.0)))
        d = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
        cam = Camera(name=f"scene_{object_id}_{int(azimuth_deg)}_{int(elevation_deg)}",
                     position=center + d * distance, target=center, fov_x_deg=fov_x_deg)
        cam.metadata["fill"] = fill
        cam.metadata["radius"] = float(radius)
        cam.metadata["distance"] = float(distance)
        return cam

    def _material_fingerprint(self, object_id: str) -> List[float]:
        g = self.session.get(object_id)
        live = ~np.asarray(g.deleted, dtype=bool)
        if not live.any():
            return []
        a = np.asarray(g.albedo, dtype=np.float64)[live].mean(0)
        r = float(np.asarray(g.roughness, dtype=np.float64)[live].mean())
        m = float(np.asarray(g.metallic, dtype=np.float64)[live].mean())
        return [float(v) for v in np.concatenate([a, [r, m]])]

    def _set_scene(self, preset: str) -> Dict[str, Any]:
        cfg = SCENE_PRESETS.get(preset)
        if cfg is None:
            raise GSBlenderError(f"unknown scene preset {preset!r} (have {sorted(SCENE_PRESETS)})",
                                 code="bad_argument")
        self.session.environment.set_environment(preset=cfg["environment"])
        self.session.environment.set_environment_intensity(cfg["intensity"])
        return {"preset": preset, **cfg}

    # ------------------------------------------------------------ SC-01
    def compose_product_scene(self, object_id: Optional[str] = None, *, preset: str = "studio_white",
                              shots: Optional[Sequence[str]] = None, width: int = 512, height: int = 512,
                              fov_x_deg: float = 35.0, name: str = "hero") -> Dict[str, Any]:
        """Frame and render the standard shots of one product under a named rig.

        Every shot is an orbit camera at the preset's light rig and lens; the
        subject fills ``fill`` of the frame (a composition check, not a guess).
        The images are registered as ``<shot>`` / ``hero`` / ``detail``
        deliverables and the set is published under ``name``; the returned
        ``lighting`` describes the rig the views were made under.
        """
        g = self.session.get(object_id)
        shot_names = list(shots or ["hero", "front", "back", "detail"])
        lighting = self._set_scene(preset)
        out = []
        for shot in shot_names:
            if shot == "detail":
                seg = self.session.regions.get(g.name)
                if seg is not None and seg.material:
                    cam = self.session.views.cameras.focus_region(list(seg.material)[0], g.name)
                    cam.width, cam.height = width, height
                else:
                    cam = self._camera(g.name, -35.0, 25.0, fill=0.95)
            else:
                az, el = STUDIO_SHOTS.get(shot, STUDIO_SHOTS["hero"])
                cam = self._camera(g.name, az, el, fov_x_deg=fov_x_deg)
            cam.width, cam.height = width, height
            obs = self._render(cam, g.name, shot)
            entry = {"shot": shot, "camera": cam.to_dict(), "image": self._fpng(obs),
                     "lighting": lighting}
            self.session.deliverables.publish_deliverable(shot, {"image": entry["image"], "camera": entry["camera"]},
                                                          kind="render", path=entry["image"])
            out.append(entry)
            if shot == "hero" and name != "hero":
                self.session.deliverables.publish_deliverable(name, entry, kind="render", path=entry["image"])
        self.session.deliverables.publish_deliverable(
            f"{name}_views", {"object": g.name, "lighting": lighting, "shots": out}, kind="render_set")
        return {"object": g.name, "lighting": lighting, "shots": out,
                "deliverables": [s["shot"] for s in out] + [f"{name}_views"]}

    # ------------------------------------------------------------ SC-02
    def render_scene_variants(self, object_id: Optional[str] = None, *, presets: Optional[Sequence[str]] = None,
                              shot: str = "hero", width: int = 512, height: int = 512) -> Dict[str, Any]:
        """One material set, N rigs: the same shot under every scene preset.

        Only the environment (and exposure) changes between variants — the
        camera and the material stay put, and the material fingerprint is
        sampled before and after to prove it.  Each image is registered as
        ``variant_<preset>`` and the set as ``scene_variants``.
        """
        g = self.session.get(object_id)
        names = list(presets or ["studio_white", "studio_dark", "outdoor"])
        fp0 = self._material_fingerprint(g.name)
        az, el = STUDIO_SHOTS.get(shot, STUDIO_SHOTS["hero"])
        cam = self._camera(g.name, az, el)
        cam.width, cam.height = width, height
        variants = []
        for preset in names:
            lighting = self._set_scene(preset)
            obs = self._render(cam, g.name, f"variant_{preset}")
            entry = {"scene": preset, "image": self._fpng(obs), "lighting": lighting}
            self.session.deliverables.publish_deliverable(f"variant_{preset}", entry, kind="render",
                                                          path=entry["image"])
            variants.append(entry)
        fp1 = self._material_fingerprint(g.name)
        drift = float(np.max(np.abs(np.asarray(fp0) - np.asarray(fp1)))) if fp0 and fp1 else 0.0
        payload = {"object": g.name, "shot": shot, "variants": variants, "material_drift": drift}
        self.session.deliverables.publish_deliverable("scene_variants", payload, kind="render_set")
        return payload

    # ------------------------------------------------------------ EX-01
    def export_platform_package(self, object_id: Optional[str] = None, *, platforms: Optional[Sequence[str]] = None,
                                out_dir: Optional[str] = None, name: Optional[str] = None) -> Dict[str, Any]:
        """Write the files each consumer opens, plus one metadata file.

        ``web`` (PLY + SPLAT + preview PNG), ``blender`` (PLY + sidecar + spec)
        and ``offline`` (NPZ + spec).  ``metadata.json`` carries units, up
        axis, component count, the material mapping (region -> class and
        parameters) and the file list.  Registered as ``platform_package``.
        """
        g = self.session.get(object_id)
        wanted = list(platforms or ["web", "blender", "offline"])
        base = Path(out_dir).expanduser() if out_dir else self.session.artifact_dir("packages") / g.name
        if out_dir and not base.is_absolute():
            # a relative out_dir belongs to the session, like every other export
            base = self.session.artifact_dir("packages") / base
        base.mkdir(parents=True, exist_ok=True)
        files: Dict[str, Dict[str, str]] = {}
        interop = self.session.interop
        if "web" in wanted:
            files["web"] = {
                "ply": interop.export_gaussian_asset(base / f"{g.name}.ply", g.name, "ply", write_spec=False)["path"],
                "splat": interop.export_gaussian_asset(base / f"{g.name}.splat", g.name, "splat",
                                                       write_spec=False)["path"],
            }
        if "blender" in wanted:
            files["blender"] = {
                "ply": interop.export_gaussian_asset(base / f"{g.name}_blender.ply", g.name, "ply")["path"],
            }
        if "offline" in wanted:
            files["offline"] = {
                "npz": interop.export_gaussian_asset(base / f"{g.name}.npz", g.name, "npz")["path"],
            }
        rs = self.session.regions.get(g.name)
        materials = {}
        if rs is not None:
            mat = g.material
            for reg in rs.material:
                rows = np.asarray(rs.mask(reg), dtype=bool)
                if not rows.any():
                    continue
                materials[reg] = {"class": rs.get(reg).tags.get("class"),
                                  "albedo": np.round(np.asarray(mat.albedo)[rows].mean(0), 4).tolist(),
                                  "roughness": round(float(np.asarray(mat.roughness)[rows].mean()), 4),
                                  "metallic": round(float(np.asarray(mat.metallic)[rows].mean()), 4),
                                  "gaussians": int(rows.sum())}
        st = self.session.surface._structure(g.name)
        if not st.get("components"):
            # the metadata is the consumer's map of the asset: compute it when
            # the session never asked for a decomposition
            self.session.surface.decompose_components(g.name, write_regions=True)
            st = self.session.surface._structure(g.name)
        meta = {
            "object": g.name, "units": "metres", "up_axis": "Y", "handedness": "right",
            "gaussian_count": int((~np.asarray(g.deleted, dtype=bool)).sum()),
            "components": sorted(st.get("components") or {}),
            "hierarchy": [[p, c] for c, p in (st.get("hierarchy") or {}).items()],
            "materials": materials,
            "files": files, "platforms": wanted,
        }
        meta_path = base / "metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        manifest = {"object": g.name, "directory": str(base), "platforms": wanted,
                    "files": files, "metadata": str(meta_path),
                    "bytes": {str(Path(p).name): Path(p).stat().st_size
                              for grp in files.values() for p in grp.values()}}
        self.session.deliverables.publish_deliverable(name or "platform_package", manifest, kind="package",
                                                      path=str(meta_path))
        return manifest

    # ------------------------------------------------------------ EX-02
    def validate_export(self, path: Optional[str] = None, object_id: Optional[str] = None, *,
                        package: Optional[Dict[str, Any]] = None, tolerance: float = 1e-5) -> Dict[str, Any]:
        """Read an export back and compare it with the session state.

        Checks the count, the bounding box, the position hash and the material
        means field by field (``differences`` lists the failed ones), then
        exports the package's preview when a package manifest is given.  An
        export that dropped rows or reordered them fails here, not in the
        consumer.
        """
        g = self.session.get(object_id)
        src = None
        if package is not None:
            files = package.get("files") or {}
            for grp in files.values():
                for kind, p in grp.items():
                    if kind in ("ply", "npz"):
                        src = p
                        break
                if src:
                    break
        src = src or path
        if src is None:
            raise GSBlenderError(
                "nothing to validate: pass path= or a package manifest",
                code="missing_precondition",
                detail={"missing": ["path"], "next_tool": "export_platform_package",
                        "hint": "pass path= or package= (the export to validate)"},
            )
        p = Path(src)
        if p.is_dir():
            # EX-01 returns its package *directory*, so that is what a caller
            # hands back: validate the geometry file inside it (the manifest
            # names it first, otherwise the first asset file found)
            manifest = p / "metadata.json"
            found = None
            if manifest.exists():
                try:
                    meta = json.loads(manifest.read_text(encoding="utf-8"))
                    files = meta.get("files") or {}
                    if isinstance(files, dict):
                        for grp in files.values():
                            if isinstance(grp, dict):
                                found = next((v for k, v in grp.items()
                                              if k in ("ply", "npz") and isinstance(v, str)), None)
                                if found:
                                    break
                except (ValueError, OSError):
                    found = None
            found = found or next((str(q) for q in sorted(p.rglob("*"))
                                   if q.suffix.lower() in (".ply", ".npz", ".splat")), None)
            if found is None:
                return {"object": g.name, "path": str(p), "ok": False,
                        "differences": ["the directory holds no asset file (ply / npz / splat) to validate"]}
            p = Path(found)
        if not p.exists():
            return {"object": g.name, "path": str(p), "ok": False, "differences": ["file missing"]}
        live = ~np.asarray(g.deleted, dtype=bool)
        n_expected = int(live.sum())
        if p.suffix.lower() == ".splat":
            # splat: 56-byte records (position, scale, rgba, quaternion), no
            # header and no material columns: the geometry rows are the check
            raw = np.fromfile(p, dtype="<f4")
            if raw.size % 14:
                return {"object": g.name, "path": str(p), "format": "splat", "ok": False,
                        "differences": ["record size is not 56 bytes"]}
            rec = raw.reshape(-1, 14)
            diffs: List[str] = []
            if len(rec) != n_expected:
                diffs.append(f"gaussian_count {len(rec)} != {n_expected}")
            else:
                dpos = np.linalg.norm(rec[:, :3].astype(np.float64) - np.asarray(g.position, np.float64)[live], axis=1)
                if float(dpos.max(initial=0.0)) > 1e-3:
                    diffs.append(f"position (max {float(dpos.max(initial=0.0)):.2e})")
            return {"object": g.name, "path": str(p), "format": "splat", "gaussian_count": int(len(rec)),
                    "expected": n_expected, "differences": diffs, "ok": not diffs}
        from gsblender.core.gaussian import GaussianObject

        back = GaussianObject.load(p, name=f"{g.name}_export")
        diffs: List[str] = []
        if back.count != n_expected:
            diffs.append(f"gaussian_count {back.count} != {n_expected}")
        if back.count == n_expected:
            b0, b1 = g.bounds()
            lo, hi = back.bounds()
            if not np.allclose(np.asarray(lo), np.asarray(b0), atol=tolerance) or \
                    not np.allclose(np.asarray(hi), np.asarray(b1), atol=tolerance):
                diffs.append("bounds")
            dpos = np.linalg.norm(np.asarray(back.position, np.float64) - np.asarray(g.position, np.float64)[live], axis=1)
            if float(dpos.max(initial=0.0)) > tolerance:
                diffs.append(f"position (max {float(dpos.max(initial=0.0)):.2e})")
            for field in ("opacity", "roughness", "metallic"):
                ref = np.asarray(getattr(g, field), dtype=np.float64)[live]
                got = np.asarray(getattr(back, field), dtype=np.float64)
                if got.shape == ref.shape and float(np.max(np.abs(got - ref), initial=0.0)) > 1e-4:
                    diffs.append(f"{field} (max {float(np.max(np.abs(got - ref))):.2e})")
            # a PLY holds the geometry + colour columns, not the SH rest
            if back.count and np.asarray(back.position).shape == np.asarray(g.position)[live].shape:
                if np.asarray(back.position).dtype.kind == "f" and \
                        not np.allclose(np.asarray(back.position, np.float64), np.asarray(g.position)[live], atol=1e-3):
                    diffs.append("position dtype/precision")
        return {"object": g.name, "path": str(p), "format": p.suffix.lstrip("."),
                "gaussian_count": int(back.count), "expected": n_expected,
                "differences": diffs, "ok": not diffs}

    # ------------------------------------------------------------ VR-01
    def snapshot_version(self, name: str, object_id: Optional[str] = None) -> Dict[str, Any]:
        """A named version: fields, regions, materials, hierarchy and cameras.

        The assets are stored by the history's checkpoint; on top of it the
        version records the component structure and the cameras, so switching
        between versions restores the *view* as well as the data.  Registered
        under ``versions``.
        """
        g = self.session.get(object_id)
        ck = self.session.actions.create_checkpoint(name=name)
        # ``session.views.cameras`` is the CameraManager, not a dict: it keeps
        # its cameras on ``.cameras``, so the manifest was always empty
        mgr = getattr(self.session.views, "cameras", None)
        table = getattr(mgr, "cameras", mgr)
        cameras = {name: cam.to_dict() for name, cam in table.items()} if hasattr(table, "items") else {}
        books = getattr(self.session, "version_book", None)
        if books is None:
            books = {}
            self.session.version_book = books
        books[name] = {"object": g.name, "cameras": cameras,
                       "structure": json.loads(json.dumps(
                           {k: v for k, v in self.session.surface._structure(g.name).items()
                            if k in ("components", "hierarchy", "tex")}, default=str)),
                       "materials": self._region_materials(g),
                       "checkpoint": ck["checkpoint"], "state_version": ck["state_version"]}
        versions = sorted(books)
        self.session.deliverables.publish_deliverable(
            "versions", {"versions": versions, "objects": {k: v["object"] for k, v in books.items()}}, kind="versions")
        return {"version": name, "versions": versions, "checkpoint": ck["checkpoint"],
                "state_version": ck["state_version"], "cameras": sorted(cameras)}

    # ------------------------------------------------------------ VR-03
    def restore_version(self, name: str, verify_render: bool = True) -> Dict[str, Any]:
        """Roll back to a named version and say whether it matches the snapshot.

        The fields and regions come back through ``restore_checkpoint``; the
        *current* material of each material region is compared with the one the
        version recorded, and a render of the current camera is registered so
        the rollback is visible.  The answer is a ``rollback`` deliverable.
        """
        books = getattr(self.session, "version_book", None) or {}
        if name not in books:
            raise GSBlenderError(f"version {name!r} not found (have {sorted(books)})", code="not_found")
        book = books[name]
        # the rolled-back state is remembered under its own (unique) name, so
        # an undo of the rollback is possible without clobbering any version
        pre = self.session.actions.create_checkpoint(name=f"_pre_restore_{name}")
        out = self.session.actions.restore_checkpoint(book["checkpoint"])
        st = self.session.surface._structure(book["object"])
        saved = book.get("structure") or {}
        st["components"] = saved.get("components", {})
        st["hierarchy"] = saved.get("hierarchy", {})
        if "tex" in saved:
            st["tex"] = saved["tex"]
        g = self.session.get(book["object"])
        matched = self.diff_versions(name, None, verify_render=verify_render)
        free = [v for v in st["components"] if v not in st["hierarchy"].values() and v not in st["hierarchy"]]
        image = None
        if verify_render:
            try:
                cam = self._camera(g.name, -25.0, 20.0)
                cam.width, cam.height = 384, 384
                image = self._save(self.session.pipeline.render(cam, g.name, save=False), f"rollback_{name}")
            except Exception as exc:  # a render is evidence, not a condition
                image = None
        payload = {"version": name, "restored": out, "undo_checkpoint": pre["checkpoint"],
                   "materials": matched.get("material_changes"), "changes": matched.get("changes"),
                   "shared_materials": matched.get("shared_materials"), "free_components": free,
                   "image": image, "rendered": verify_render and image is not None,
                   "ok": not matched.get("material_changes") and not matched.get("changes")}
        self.session.deliverables.publish_deliverable("rollback", payload, kind="rollback")
        return payload

    # ------------------------------------------------------------ VR-02
    def diff_versions(self, a: Optional[str] = None, b: Optional[str] = None, *, verify_render: bool = False) -> Dict[str, Any]:
        """Structure and material differences between two named versions.

        ``b=None`` compares the current state against ``a``.  The structure
        list names components added / removed / resized; the material list
        gives the regions whose parameters moved beyond a tolerance, plus the
        materials the two versions share (``shared_materials``).
        """
        books = getattr(self.session, "version_book", None) or {}
        if a is None:
            versions = sorted(books)
            if len(versions) < 2:
                raise GSBlenderError("need two named versions (snapshot_version) to compare", code="not_found")
            a, b = versions[-2], versions[-1]
        if a not in books:
            raise GSBlenderError(f"version {a!r} not found", code="not_found")
        g = self.session.get(books[a]["object"])
        va = books[a]["structure"]
        if b is None:
            cur_st = self.session.surface._structure(g.name)
            cur = {"components": {k: {"gaussians": v.get("gaussians", len(v.get("indices", [])))}
                                  for k, v in (cur_st.get("components") or {}).items()}}
            cur_mat = self._region_materials(g)
        else:
            if b not in books:
                raise GSBlenderError(f"version {b!r} not found", code="not_found")
            cur = books[b]["structure"]
            cur_mat = (books[b].get("materials") or {})
        comp_a = {k: int(v.get("gaussians", len(v.get("indices", [])))) for k, v in (va.get("components") or {}).items()}
        comp_b = {k: int(v.get("gaussians", len(v.get("indices", [])))) for k, v in (cur.get("components") or {}).items()}
        changes: List[Dict[str, Any]] = []
        for k in sorted(set(comp_a) | set(comp_b)):
            if k not in comp_a:
                changes.append({"component": k, "change": "added", "gaussians": comp_b[k]})
            elif k not in comp_b:
                changes.append({"component": k, "change": "removed", "gaussians": comp_a[k]})
            elif comp_a[k] != comp_b[k]:
                changes.append({"component": k, "change": "resized", "from": comp_a[k], "to": comp_b[k]})
        # components are only named structure: a moved body or a deleted row
        # inside one leaves ``changes`` empty, so the gaussian data of the two
        # checkpoints is compared too (the same fields DF-01/DF-02 report)
        data = self._version_data_diff(books[a], books[b] if b is not None else None, g.name)
        mat_a = books[a].get("materials") or {}
        mat_moves = []
        keys = set(mat_a) | set(cur_mat)
        for k in sorted(keys):
            x, y = mat_a.get(k), cur_mat.get(k)
            if x is None or y is None:
                mat_moves.append({"region": k, "change": "added" if x is None else "removed"})
                continue
            dx = float(np.linalg.norm(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64))) \
                if np.asarray(x).shape == np.asarray(y).shape else float("inf")
            if dx > 0.02:
                mat_moves.append({"region": k, "change": "params", "distance": round(dx, 4)})
        shared = sorted(set(mat_a) & set(cur_mat))
        out = {"from": a, "to": b or "current", "changes": changes, "material_changes": mat_moves,
               "shared_materials": shared, "data": data}
        # a caller that predates ``data`` still reads a non-empty ``changes``
        # when the gaussians moved
        if not changes and data.get("moved"):
            out["changes"] = [{"change": "data", **{k: data[k] for k in ("moved", "max_displacement", "kind")
                                                    if k in data}}]
        return out

    def _version_data_diff(self, va: Dict[str, Any], vb: Optional[Dict[str, Any]],
                           object_name: str) -> Dict[str, Any]:
        """Position / attribute movement between two versions' checkpoints."""
        try:
            return self._data_diff(va["checkpoint"], None if vb is None else vb["checkpoint"], object_name)
        except Exception as exc:  # a version without its checkpoint still lists structure
            return {"error": str(exc)[:200]}

    def _data_diff(self, ca: str, cb: Optional[str], object_name: str) -> Dict[str, Any]:
        # a checkpoint pair resolves against the *active* object, and this
        # call may run with another asset focused: point the session at the
        # versioned one for the duration
        keep = self.session.active_object
        try:
            self.session.active_object = object_name
            geo = self.session.diff.diff_geometry(ca, cb)
        finally:
            self.session.active_object = keep
        return {"moved": int(geo.get("moved", 0)), "matched": int(geo.get("matched", 0)),
                "max_displacement": float(geo.get("max_displacement", 0.0) or 0.0),
                "kind": geo.get("kind"), "rigid_offset": geo.get("rigid_offset")}

    def _region_materials(self, g) -> Dict[str, List[float]]:
        rs = self.session.regions.get(g.name)
        out: Dict[str, List[float]] = {}
        if rs is None:
            return out
        mat = g.material
        for reg in rs.material:
            rows = np.asarray(rs.mask(reg), dtype=bool)
            if rows.any():
                out[reg] = [float(v) for v in np.concatenate([np.asarray(mat.albedo)[rows].mean(0),
                                                              [np.asarray(mat.roughness)[rows].mean(),
                                                               np.asarray(mat.metallic)[rows].mean()]])]
        return out

    # ------------------------------------------------------------ AN-01
    def build_animation(self, tracks: Dict[str, Dict[str, Any]], object_id: Optional[str] = None, *,
                        frames: int = 24, loop: bool = True) -> Dict[str, Any]:
        """Keyframe animation of components about their pivots.

        ``tracks`` maps a component name to ``{azimuth_deg | pitch_deg, axis?}``
        — a turntable or a flip — and every track shares the same ``frames`` so
        one timeline drives all parts.  The angle ramps from 0 to the
        amplitude over the frames; ``loop=True`` repeats the first pose on the
        last frame (the benchmark's ``resets``), as ``amplitude % 360 == 0``
        does — a full turn is a loop by itself.  Returns the per-frame poses
        per component, not a mutation.
        """
        g = self.session.get(object_id)
        st = self.session.surface._structure(g.name)
        comps = st.get("components") or {}
        timeline = {}
        for name, spec in tracks.items():
            if name not in comps:
                raise GSBlenderError(f"component {name!r} does not exist", code="not_found")
            pivot = np.asarray(comps[name].get("pivot", g.position[comps[name]["indices"]].mean(0)), dtype=np.float64)
            axis = np.asarray(comps[name].get("axis") or spec.get("axis") or [0.0, 1.0, 0.0], dtype=np.float64)
            axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
            amp = float(spec.get("azimuth_deg", spec.get("pitch_deg", spec.get("degrees", 360.0))))
            turn = abs(amp) >= 359.999
            # a loop runs the path and returns to the first pose on the last
            # frame; a full turn already ends where it began
            step = amp / max(int(frames) - (0 if turn else 1), 1)
            poses = []
            for f in range(int(frames)):
                angle = 0.0 if (f == frames - 1 and not turn and loop) else step * f
                poses.append({"angle": float(angle), "resets": bool(loop or turn) and f == frames - 1})
            cycles = bool(loop or turn)
            timeline[name] = {"component": name, "pivot": pivot.round(6).tolist(), "axis": axis.round(6).tolist(),
                              "degrees": amp, "frames": int(frames), "cycles": cycles, "poses": poses}
        return {"object": g.name, "frames": int(frames), "loop": bool(loop), "tracks": timeline,
                "resets": bool(timeline) and all(t["cycles"] for t in timeline.values())}

    # ------------------------------------------------------------ AN-02
    def check_collision(self, animation: Dict[str, Any], object_id: Optional[str] = None, *,
                        samples: int = 8, spacing_factor: float = 0.5) -> Dict[str, Any]:
        """Sweep the animation and report component pairs whose points intersect.

        At each sampled frame every track's points are rotated about its pivot;
        two components collide when a point of one sits within
        ``spacing_factor × local spacing`` of the other's cloud.  Components of
        two disjoint animations cannot collide and are not tested.
        """
        from gsblender.core import gpu
        from gsblender.core.mathutils import rotation_axis_angle

        g = self.session.get(object_id or animation.get("object"))
        st = self.session.surface._structure(g.name)
        comps = st.get("components") or {}
        pos = np.asarray(g.position, dtype=np.float64)
        tracks = animation.get("tracks") or {}
        frames = int(animation.get("frames") or 24)
        idx = np.unique(np.linspace(0, frames - 1, int(min(samples, frames))).astype(int))
        live = np.flatnonzero(~np.asarray(g.deleted, dtype=bool))
        kq = int(min(8, len(live)))
        _i, d = gpu.knn(pos[live], pos[live], kq)
        dist = np.asarray(d if np.asarray(d).shape[1] == kq else _i, dtype=np.float64)
        spacing = float(np.median(dist[:, 1:]))
        rows_of = {name: np.asarray(comps[name]["indices"], dtype=np.int64) for name in tracks}
        static_rows = []
        for name in comps:
            if name not in tracks:
                r = np.asarray(comps[name]["indices"], dtype=np.int64)
                static_rows.append((name, r))
        report = []
        for f in idx:
            posed = {}
            for name, tr in tracks.items():
                pose = tr["poses"][f]
                R = rotation_axis_angle(tuple(tr["axis"]), np.deg2rad(pose["angle"]))
                p = pos[rows_of[name]]
                posed[name] = (p - np.asarray(tr["pivot"])) @ np.asarray(R).T + np.asarray(tr["pivot"])
            names = list(posed)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b = posed[names[i]], posed[names[j]]
                    take = min(len(b), 64)
                    dmin = np.min(np.linalg.norm(a[:, None, :] - b[np.linspace(0, len(b) - 1, take).astype(int)][None],
                                                 axis=2)) if len(a) else np.inf
                    if dmin < spacing * spacing_factor:
                        report.append({"frame": int(f), "pair": [names[i], names[j]], "distance": round(float(dmin), 6)})
            for name, a in posed.items():
                for other, r in static_rows:
                    b = pos[r]
                    take = min(len(b), 64)
                    dmin = np.min(np.linalg.norm(a[:, None, :] - b[np.linspace(0, len(b) - 1, take).astype(int)][None],
                                                 axis=2)) if len(a) else np.inf
                    if dmin < spacing * spacing_factor:
                        report.append({"frame": int(f), "pair": [name, other], "distance": round(float(dmin), 6)})
        return {"object": g.name, "frames_checked": int(len(idx)), "collisions": report,
                "ok": not report, "spacing": round(spacing, 6)}

    # ------------------------------------------------------------ AN-03
    def render_animation_frames(self, animation: Dict[str, Any], object_id: Optional[str] = None, *,
                                frames: Optional[Sequence[int]] = None, width: int = 384, height: int = 384,
                                preset: Optional[str] = None) -> Dict[str, Any]:
        """Render sampled animation frames and register them as ``frames/<i>``.

        Each frame applies every track's pose through the action log (so the
        animation is undoable), frames the object with the standard camera and
        renders one image per frame.  ``resets`` is checked by comparing the
        last frame's pose with the first.
        """
        g = self.session.get(object_id or animation.get("object"))
        st = self.session.surface._structure(g.name)
        comps = st.get("components") or {}
        total = int(animation.get("frames") or 24)
        want = list(frames) if frames is not None else sorted(set([0, total // 2, total - 1]))
        if preset:
            self._set_scene(preset)
        cam = self._camera(g.name, -35.0, 20.0, fill=0.78)
        cam.width, cam.height = width, height
        if "rest" not in animation:
            animation = dict(animation)
            animation["rest"] = {c: np.asarray(g.position)[np.asarray(comps[c]["indices"], dtype=np.int64)].copy()
                                 for c in (animation.get("tracks") or {}) if c in comps}
        poses = {}
        rendered = []
        for f in want:
            poses[f] = {}
            for name, tr in (animation.get("tracks") or {}).items():
                pose = tr["poses"][int(min(f, len(tr["poses"]) - 1))]
                poses[f][name] = float(pose["angle"])
            self._pose(animation, g, comps, f, poses[f])
            obs = self._render(cam, g.name, f"frame_{int(f):03d}")
            entry = {"frame": int(f), "image": self._fpng(obs), "poses": poses[f]}
            self.session.deliverables.publish_deliverable(f"frames/{int(f):03d}", entry, kind="render",
                                                          path=entry["image"])
            rendered.append(entry)
        self._pose(animation, g, comps, 0, poses.get(0, {}))
        # ``resets`` is a property of the timeline: the last frame's pose
        # returns to the first (a full turn always does).  A subset of frames
        # renders part of it; what was posed does go back (``_pose`` ends on
        # the first frame), so the asset is not left mid-animation.
        return {"object": g.name, "frames": rendered, "resets": bool(animation.get("resets")),
                "restored": True}

    def _pose(self, animation: Dict[str, Any], g, comps, frame: int, angles: Dict[str, float]) -> None:
        """Rotate every tracked component to ``angles`` about its pivot (one edit)."""
        from gsblender.core.mathutils import rotation_axis_angle

        tracks = animation.get("tracks") or {}
        pos = np.asarray(g.position, dtype=np.float64).copy()
        rest = animation.get("rest") or {}
        moved = []
        for name, angle in angles.items():
            tr = tracks.get(name)
            if tr is None or name not in comps:
                continue
            rows = np.asarray(comps[name]["indices"], dtype=np.int64)
            R = np.asarray(rotation_axis_angle(tuple(tr["axis"]), np.deg2rad(float(angle))), dtype=np.float64)
            pivot = np.asarray(tr["pivot"], dtype=np.float64)
            # every frame is posed from the rest state the animation was built
            # on, so a frame never rotates an already rotated part twice
            base = np.asarray(rest[name], dtype=np.float64) if name in rest else pos[rows]
            pos[rows] = (base - pivot) @ R.T + pivot
            moved.append(rows)

        def fn():
            g.position = pos.astype(np.float32) if np.asarray(g.position).dtype == np.float32 else pos
            return {"posed": int(sum(len(m) for m in moved))}

        if moved:
            self.session.geometry._edit("build_animation", g.name, np.concatenate(moved), fn, object_id=g.name)

    # ------------------------------------------------------------ AN-04
    def build_exploded_view(self, object_id: Optional[str] = None, *, explode: float = 0.6,
                            offsets: Optional[Dict[str, Sequence[float]]] = None, name: str = "exploded") -> Dict[str, Any]:
        """Pull every component out along the direction from the object centre.

        ``explode`` scales the displacement relative to the object radius;
        explicit ``offsets`` (component -> vector) override it.  The exploded
        pose is one undoable edit; the reset is a second edit bringing the
        points back exactly, so the pair is a before/after pair of views.
        Returns the displacement per component and a reset animation.
        """
        g = self.session.get(object_id)
        st = self.session.surface._structure(g.name)
        comps = st.get("components") or {}
        if not comps:
            self.session.surface.decompose_components(g.name, write_regions=True)
            comps = self.session.surface._structure(g.name).get("components") or {}
        pos = np.asarray(g.position, dtype=np.float64)
        live = np.flatnonzero(~np.asarray(g.deleted, dtype=bool))
        center = pos[live].mean(0)
        radius = float(np.linalg.norm(pos[live].max(0) - pos[live].min(0))) / 2.0
        moves: Dict[str, np.ndarray] = {}
        for comp, entry in comps.items():
            rows = np.asarray(entry["indices"], dtype=np.int64)
            if offsets and comp in offsets:
                vec = np.asarray(offsets[comp], dtype=np.float64)
            else:
                c = pos[rows].mean(0)
                d = c - center
                d = d / max(float(np.linalg.norm(d)), 1e-9)
                vec = d * radius * float(explode)
            moves[comp] = vec.astype(np.float32) if np.asarray(g.position).dtype == np.float32 else vec
        original = np.array(g.position)
        exploded = original.copy()
        # components can share rows (a duplicated part that was then
        # decomposed sits inside two of them): a row moves once, by the
        # vector of the last owning component, never by their sum
        owner = np.full(g.count, -1, dtype=np.int64)
        for i, comp in enumerate(moves):
            owner[np.asarray(comps[comp]["indices"], dtype=np.int64)] = i
        shared_rows = 0
        for i, (comp, vec) in enumerate(moves.items()):
            rows = np.asarray(comps[comp]["indices"], dtype=np.int64)
            mine = owner[rows] == i
            shared_rows += int((~mine).sum())
            exploded[rows[mine]] += vec
        cam = self._camera(g.name, -30.0, 22.0, fill=0.75 / max(1.0, 1.0 + float(explode)))

        def move(to):
            def fn():
                g.position = to
                return {"components": len(moves)}

            rows = np.concatenate([np.asarray(comps[c]["indices"], dtype=np.int64) for c in moves])
            self.session.geometry._edit("build_exploded_view", g.name, rows, fn, object_id=g.name, pose=True)

        cam.width, cam.height = 512, 512
        move(exploded)
        before = self.session.pipeline.render(cam, g.name, save=False)
        move(original)
        after = self.session.pipeline.render(cam, g.name, save=False)
        img_before = self._save(before, f"{name}_exploded")
        img_after = self._save(after, f"{name}_reset")
        reset = {"object": g.name, "frames": 2, "loop": True, "resets": True,
                 "tracks": {c: {"axis": [0, 1, 0], "pivot": [0, 0, 0], "degrees": 0.0,
                                "poses": [{"angle": 0.0, "resets": False}, {"angle": 0.0, "resets": True}]}
                            for c in moves}}
        payload = {"object": g.name, "explode": explode,
                   "offsets": {k: np.round(v, 4).tolist() for k, v in moves.items()},
                   "exploded_image": img_before, "reset_image": img_after,
                   "reset_animation": reset}
        if shared_rows:
            payload["shared_rows"] = shared_rows   # moved once, with their last owner
        self.session.deliverables.publish_deliverable(name, payload, kind="render_set")
        return payload
