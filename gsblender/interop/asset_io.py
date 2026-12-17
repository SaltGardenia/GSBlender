"""Asset import / export and the versioned asset description (plan 2, #9).

The toolkit should not only work on Blender-internal data.  This module speaks
the common gaussian containers and, more importantly, writes a *specified*
description next to them:

* gaussians: PLY (INRIA / 2DGS layout, using the existing reader / writer),
  ``.npz`` tables and the compact ``.splat`` (fixed 32-byte records),
* material metadata: per-region PBR values and the active BRDF adapter,
* region annotations: names, kinds, semantics and the gaussian ids they cover,
* a **GSAssetSpec** JSON: representation, attributes and units, coordinate
  frame, SH degree, 2DGS normal convention, material parameter space, id and
  region maps and renderer compatibility, plus a content digest so two files
  can be compared.

Compatibility is checked against the spec rather than guessed from the file
name: an asset whose spec says "2DGS, normals in world space, SH degree 3" can
be imported by a consumer that needs exactly that and reported as
incompatible otherwise.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core import ply_io
from gsblender.core.gaussian import GaussianObject, rgb_to_sh_dc, sh_dc_to_rgb
from gsblender.core.results import GSBlenderError

SPEC_FORMAT = "gsblender/asset-spec/1"
#: the files an asset can be stored in (a path with one of these names an
#: asset, anything else is a spec / annotation json)
ASSET_SUFFIXES = (".ply", ".npz", ".splat")
SPLAT_RECORD = 56          # 3 pos + 3 scale + 4 rgba + 4 quaternion (14 float32 = 56 bytes)


def _digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a)
        h.update(str(a.shape).encode())
        h.update(a.astype(np.float32).tobytes())
    return h.hexdigest()[:16]


def _describe_ply(p: Path) -> Dict[str, Any]:
    """IO-07 on a PLY: what the vertex element says, without loading it.

    ``2dgs`` is the convention, not a guess: the ``2dgs_normal_*`` properties
    a 2DGS asset stores its disk normals in once they are estimated (an
    untouched 2DGS file only records its representation in the side spec).
    """
    data = ply_io.read_ply(p)
    vertex = data.get("vertex") or next(iter(data.values()))
    props = [name for name, _ in vertex.properties]
    rest = len([k for k in props if k.startswith("f_rest_")])
    return {"format": "ply", "gaussian_count": int(vertex.count), "sh_degree": _sh_degree(rest // 3),
            "2dgs": any(k.startswith("2dgs_normal_") for k in props), "properties": len(props)}


class InteropEngine:
    """IO-01 .. IO-07: import, export, convert, annotate, validate."""

    def __init__(self, session):
        self.session = session

    # ------------------------------------------------------------ spec
    def _spec(self, g, rows: Optional[np.ndarray] = None) -> Dict[str, Any]:
        rows = np.nonzero(~g.deleted)[0] if rows is None else np.asarray(rows)
        rs = self.session.regions.get(g.name)
        regions = {}
        if rs is not None:
            for space in ("material", "component"):
                for name, reg in getattr(rs, space).items():
                    mask = reg.mask
                    ids = []
                    if mask is not None:
                        m = mask[rows]
                        ids = [int(v) for v in g.stable_id[rows][m].tolist()]
                    # the membership goes with the spec, so an import of the
                    # file can rebuild the regions instead of losing them
                    regions[name] = {"kind": space, "description": reg.description,
                                     "tags": dict(reg.tags), "gaussian_count": len(ids),
                                     "parent": reg.parent, "stable_ids": ids}
        return {
            "format": SPEC_FORMAT,
            "object": g.name,
            "representation": g.representation,          # 3DGS | 2DGS
            "frame": {"up": "Z", "handedness": "right", "units": "metre",
                      "gaussian_space": "world"},
            "gaussian_count": int(len(rows)),
            "attributes": {
                "position": {"dtype": "float32", "shape": [3], "unit": "m"},
                "rotation": {"dtype": "float32", "shape": [4], "order": "wxyz", "frame": "world"},
                "scale": {"dtype": "float32", "shape": [3], "note": "linear, metres"},
                "opacity": {"dtype": "float32", "shape": [1], "range": [0, 1]},
                "sh": {"degree": int(g.sh_degree), "layout": "dc + rest (rgb interleaved)"},
                "albedo": {"dtype": "float32", "shape": [3], "space": "linear_rec709"},
                "roughness": {"dtype": "float32", "range": [0, 1]},
                "metallic": {"dtype": "float32", "range": [0, 1]},
                "normal": {"dtype": "float32", "shape": [3], "frame": "world",
                           "convention": ("disk normal (unit, +normal faces the camera side)"
                                          if g.representation == "2DGS" else "surface normal")},
            },
            "material": {"parameter_space": "pbr_metallic_roughness_linear",
                         "brdf": "metallic_ggx"},
            "ids": {"stable": True, "identity": "gsblender.stable_id",
                    "sample": [int(v) for v in g.stable_id[rows][:8].tolist()]},
            "regions": regions,
            "renderers": {"raster": True, "blender": True, "irgs": g.sh_degree >= 0},
            "digest": _digest(g.position[rows], g.sh_dc[rows], g.scale[rows]),
        }

    def get_asset_spec(self, object_id: Optional[str] = None) -> Dict[str, Any]:
        return self._spec(self.session.get(object_id))

    # ------------------------------------------------------------ IO-01
    def import_gaussian_asset(self, path, name: Optional[str] = None,
                              representation: Optional[str] = None,
                              apply_spec: bool = True) -> Dict[str, Any]:
        """Load a PLY / NPZ / SPLAT asset, honouring an adjacent spec file."""
        p = Path(path)
        if not p.exists():
            raise GSBlenderError(f"asset not found: {p}", code="not_found")
        suffix = p.suffix.lower()
        if suffix in (".ply",):
            g = GaussianObject.load(p, name or p.stem)
        elif suffix in (".npz",):
            # ``GaussianObject.load`` reads back the full table ``save`` writes
            # (scales, rotations, SH rest, material); a bare derived table has
            # no ``name`` key and falls back to ``from_table`` there
            g = GaussianObject.load(p, name or p.stem)
        elif suffix in (".splat",):
            g = self._read_splat(p, name or p.stem)
        else:
            raise GSBlenderError(f"unsupported asset type {suffix!r} (ply, npz, splat)", code="bad_format")
        spec_path = p.with_suffix(".spec.json")
        spec = None
        if apply_spec and spec_path.exists():
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            if spec.get("representation"):
                g.representation = spec["representation"]
            if spec.get("ids", {}).get("stable"):
                g.metadata["id_persistent"] = True
            # regions come with the asset: a re-import of the exported file
            # carries the material / component structure the export captured,
            # so a delivered file can be resumed instead of re-segmented
            saved_regions = spec.get("regions")
            if isinstance(saved_regions, dict) and saved_regions:
                g.metadata["_asset_regions"] = saved_regions
        if name:
            g.name = name                    # readers may pick their own default name
        if representation:
            g.representation = representation.upper()
        if g.name in self.session.objects:
            i = 2
            while f"{g.name}_{i}" in self.session.objects:
                i += 1
            g.name = f"{g.name}_{i}"
        from gsblender.perception.render_service import get_service

        g.render_service = get_service(self.session)
        self.session.objects[g.name] = g
        self.session.active_object = g.name
        self.session.selection.masks[g.name] = np.ones(g.count, dtype=bool)
        restored = self._restore_asset_regions(g)
        out = {"object": g.name, "path": str(p), "format": suffix.lstrip("."),
               "representation": g.representation, "gaussian_count": int(g.count),
               "spec": spec_path.name if spec else None, "regions_restored": restored}
        if spec:
            problems = self.validate_asset_compatibility(spec, spec)
            out["spec_problems"] = problems["problems"]
        return out

    # ---------------------------------------------------------- IO-02
    def load_benchmark_npz(self, path, name: Optional[str] = None,
                           create_regions: bool = True) -> Dict[str, Any]:
        """Read a Benchmark ``asset.npz`` as it is, without a converter.

        The Benchmark writes ``xyz/normal/scale/rotation/opacity/sh`` and keeps
        its colours in ``albedo``; ``GaussianObject.load`` expects this
        toolkit's own table (``position``, ``sh_dc``, …), so a Benchmark asset
        used to fail on the first key.  This reads both spellings.

        Ground truth is *dropped, not loaded*: every ``*_gt`` array is left on
        disk, and the metadata keeps only **how many** were withheld plus a
        digest of their names -- not the names, which would themselves say
        which properties are being scored.
        ``region_ids`` / ``region_names`` are **not** ground truth -- the
        Benchmark publishes them as the asset's own segmentation -- so they
        become real regions the agent may select by name.
        """
        import numpy as np

        p = Path(path)
        if not p.exists():
            raise GSBlenderError(f"asset not found: {p}", code="not_found")
        with np.load(p, allow_pickle=False) as z:
            files = list(z.files)
            gt_keys = sorted(k for k in files if k.endswith("_gt"))
            # read only the keys that are not ground truth
            table = {k: z[k] for k in files if not k.endswith("_gt")}

        pos = table.get("xyz")
        if pos is None:
            pos = table.get("position")
        if pos is None:
            raise GSBlenderError(
                "no gaussian positions: expected 'xyz' (Benchmark) or 'position'",
                code="bad_format")
        n = len(pos)

        # colours: Benchmark keeps them in albedo; sh may be all-zero
        color = table.get("albedo")
        if color is None:
            color = table.get("color")
        sh = table.get("sh")
        if color is None and sh is not None:
            sh = np.asarray(sh, np.float32)
            color = sh[:, 0, :] if sh.ndim == 3 else sh.reshape(n, -1)[:, :3]
            # an SH dc term is radiance: convert back to the rgb it came from
            color = np.clip(color + 0.5, 0.0, 1.0)
        if color is None:
            color = np.full((n, 3), 0.5, np.float32)
        color = np.asarray(color, np.float32)

        rot = table.get("rotation")
        if rot is None:
            rot = np.zeros((n, 4), np.float32)
            rot[:, 3] = 1.0
        rot = np.asarray(rot, np.float32)
        if np.any(np.abs(np.linalg.norm(rot[:, :3], axis=1) - 1.0) > 1e-3) and rot.shape[1] == 4:
            norms = np.linalg.norm(rot[:, :3], axis=1, keepdims=True)
            rot[:, :3] = np.divide(rot[:, :3], norms, out=np.zeros_like(rot[:, :3]), where=norms > 1e-8)

        scale = table.get("scale")
        if scale is None:
            extent = float(np.linalg.norm(pos.max(0) - pos.min(0))) if n else 1.0
            r = max(extent / max(n ** (1.0 / 3.0), 1.0) * 0.6, 1e-4)
            scale = np.full((n, 3), r, np.float32)
        scale = np.asarray(scale, np.float32)

        opacity = np.clip(np.asarray(table.get("opacity", np.full(n, 0.9, np.float32)),
                                     np.float32), 0.02, 0.999)

        sh_dc = None
        if sh is not None:
            sh = np.asarray(sh, np.float32)
            dc = sh[:, 0, :] if sh.ndim == 3 else sh.reshape(n, -1)[:, :3]
            # a real SH asset keeps its baked lighting; an all-zero SH table is
            # a placeholder and the albedo is the only colour it has
            if np.any(np.abs(dc) > 1e-8):
                sh_dc = dc
        if sh_dc is None:
            sh_dc = rgb_to_sh_dc(color)
        # only a count and a digest of the names: a list of the GT fields is
        # itself a hint ("there is a roughness_gt, so roughness is scored, and
        # there is a visible_gt, so visibility is"), and it would be written
        # into every export and sidecar after it
        metadata = {
            "source": "benchmark_npz",
            "asset_file": p.name,
            "gt_isolated": len(gt_keys),
            "gt_isolation_digest": hashlib.sha256("\n".join(gt_keys).encode()).hexdigest()[:16],
            "region_source": "region_ids" if "region_ids" in table else None,
        }
        g = GaussianObject(
            name or p.parent.name or p.stem, representation="3DGS",
            position=np.asarray(pos, np.float32), rotation=rot, scale=scale,
            opacity=opacity, sh_dc=sh_dc, albedo=color,
            roughness=np.asarray(table["roughness"], np.float32) if "roughness" in table else None,
            metallic=np.asarray(table["metallic"], np.float32) if "metallic" in table else None,
            normal=np.asarray(table["normal"], np.float32) if "normal" in table else None,
            metadata=metadata,
        )
        g.compute_covariance_scale()

        from gsblender.perception.render_service import get_service

        g.render_service = get_service(self.session)
        self.session.objects[g.name] = g
        self.session.active_object = g.name
        self.session.selection.masks[g.name] = np.ones(g.count, dtype=bool)

        regions: List[str] = []
        if create_regions:
            regions = self._regions_from_table(g, table)

        lo, hi = g.bounds()
        return {"object": g.name, "path": str(p), "format": "benchmark_npz",
                "gaussian_count": int(g.count), "regions": regions,
                "gt_isolated": len(gt_keys), "gt_isolation_digest": metadata["gt_isolation_digest"],
                "bounds": [lo.tolist(), hi.tolist()]}

    def export_benchmark_npz(self, path, object_id: Optional[str] = None) -> Dict[str, Any]:
        """IO-10: write the Benchmark ``asset.npz`` layout (``xyz``/``sh``).

        The inverse of :meth:`load_benchmark_npz`.  Ground truth is never
        written: the file carries only the asset the agent produced, its
        material arrays and the regions it defined.
        """
        import numpy as np

        g = self.session.get(object_id)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        rs = self.session.regions.get(g.name)
        region_ids = np.full(g.count, -1, dtype=np.int32)
        names: List[str] = []
        if rs is not None:
            for index, (name, region) in enumerate(rs.material.items()):
                mask = np.asarray(region.mask, dtype=bool)
                if mask.shape[0] != g.count:
                    continue
                region_ids[mask] = index
                names.append(str(name))
        np.savez_compressed(
            p,
            xyz=np.asarray(g.position, dtype=np.float32),
            # the same table under the SDK name: a consumer reading either
            # convention gets the asset, and the round-trip stays lossless
            position=np.asarray(g.position, dtype=np.float32),
            normal=np.asarray(g.ensure_normal(), dtype=np.float32),
            scale=np.asarray(g.scale, dtype=np.float32),
            rotation=np.asarray(g.rotation, dtype=np.float32),
            opacity=np.asarray(g.opacity, dtype=np.float32),
            sh=np.asarray(g.sh_dc, dtype=np.float32)[:, None, :],
            albedo=np.asarray(g.albedo, dtype=np.float32),
            roughness=np.asarray(g.roughness, dtype=np.float32),
            metallic=np.asarray(g.metallic, dtype=np.float32),
            region_ids=region_ids,
            region_names=np.asarray(names, dtype=str),
        )
        return {"object": g.name, "path": str(p), "format": "benchmark_npz",
                "gaussian_count": int(g.count), "regions": names,
                "bytes": int(p.stat().st_size)}

    def _regions_from_table(self, g: GaussianObject, table) -> List[str]:
        """Turn ``region_ids`` + ``region_names`` into named regions."""
        import numpy as np

        ids = table.get("region_ids")
        if ids is None:
            return []
        ids = np.asarray(ids).reshape(-1)
        if len(ids) != g.count:
            raise GSBlenderError(
                f"region_ids has {len(ids)} rows, the asset has {g.count}", code="count_mismatch")
        names = table.get("region_names")
        made: List[str] = []
        for rid in sorted(set(int(v) for v in np.unique(ids) if v >= 0)):
            if names is not None and rid < len(names):
                label = str(names[rid])
            else:
                label = f"region_{rid}"
            self.session.region_manager.create_region(
                label, indices=np.flatnonzero(ids == rid), object_id=g.name,
                description=f"benchmark region {label}")
            made.append(label)
        return made

    def _restore_asset_regions(self, g: GaussianObject) -> List[str]:
        """Re-create the regions an exported asset's spec recorded."""
        saved = g.metadata.pop("_asset_regions", None)
        if not saved:
            return []
        from gsblender.selection.regions import RegionSet

        # spec entries name regions by stable id: rows survive the export's
        # soft-deleted rows, ids survive a re-import under another name
        pos = {int(v): i for i, v in enumerate(np.asarray(g.stable_id).tolist())}
        # build the serialised form ``RegionSet.from_dict`` reads (it is also
        # what a checkpoint stores), then hand the live masks to it
        material, component = {}, {}
        for name, entry in saved.items():
            if not isinstance(entry, dict):
                continue
            ids = [int(v) for v in entry.get("stable_ids") or [] if int(v) in pos]
            kind = str(entry.get("kind") or "material")
            member = [pos[i] for i in ids]
            (component if kind == "component" else material)[str(name)] = {
                "name": str(name), "parent": entry.get("parent"), "mask": member,
                "description": str(entry.get("description") or ""),
                "tags": dict(entry.get("tags") or {}),
            }
        try:
            rs = RegionSet.from_dict(self.session, g.name, {"material": material, "component": component})
        except Exception:   # a spec written by another version: keep loading the asset
            import logging

            logging.getLogger(__name__).debug("could not restore asset regions", exc_info=True)
            return []
        self.session.regions[g.name] = rs
        return sorted(material) + sorted(component)

    # ------------------------------------------------------------ IO-02
    def export_gaussian_asset(self, path=None, object_id: Optional[str] = None, format: Optional[str] = None,
                              write_spec: bool = True) -> Dict[str, Any]:
        """Write gaussians + the asset spec next to the file."""
        g = self.session.get(object_id)
        fmt = (format or "ply").lower()
        if path is None:
            path = self.session.artifact_dir("exports") / f"{g.name}.{fmt}"
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "ply":
            g.save(p)
        elif fmt == "npz":
            g.save(p)
        elif fmt == "splat":
            self._write_splat(g, p)
        else:
            raise GSBlenderError(f"unsupported export format {fmt!r} (ply, npz, splat)", code="bad_format")
        spec_path = None
        if write_spec:
            spec_path = p.with_suffix(".spec.json")
            spec_path.write_text(json.dumps(self._spec(g), indent=2, default=str), encoding="utf-8")
        return {"object": g.name, "path": str(p), "format": fmt, "spec": str(spec_path) if spec_path else None,
                "gaussian_count": int((~g.deleted).sum()), "bytes": p.stat().st_size}

    def _write_splat(self, g: GaussianObject, path: Path) -> None:
        rows = np.nonzero(~g.deleted)[0]
        n = len(rows)
        pos = g.position[rows].astype(np.float32)
        scale = g.scale[rows].astype(np.float32)
        rgb = sh_dc_to_rgb(g.sh_dc[rows]).astype(np.float32)
        alpha = np.clip(g.opacity[rows], 0, 1).astype(np.float32)
        quat = g.rotation[rows].astype(np.float32)
        rgba = np.concatenate([rgb, alpha[:, None]], axis=1)
        rec = np.concatenate([pos, scale, rgba, quat], axis=1).astype("<f4")
        path.write_bytes(rec.tobytes())

    def _read_splat(self, path: Path, name: str) -> GaussianObject:
        raw = np.fromfile(path, dtype="<f4").reshape(-1, SPLAT_RECORD // 4)
        if raw.shape[1] != 14:
            raise GSBlenderError("splat file is not a multiple of 56 bytes", code="bad_format")
        pos, scale = raw[:, :3], raw[:, 3:6]
        rgb, alpha, quat = raw[:, 6:9], raw[:, 9], raw[:, 10:14]
        # the record stores SH DC (what ``_write_splat`` writes), so it is not
        # converted to RGB and back; the RGB is the albedo either way
        return GaussianObject(name, position=pos, rotation=quat, scale=scale, opacity=alpha,
                              sh_dc=rgb, albedo=rgb)

    # ------------------------------------------------------------ IO-03
    def convert_gaussian_representation(self, target: str = "2DGS", object_id: Optional[str] = None) -> Dict[str, Any]:
        """3DGS <-> 2DGS: flatten the thinnest axis (to 2DGS) or restore it (to 3DGS)."""
        g = self.session.get(object_id)
        target = target.upper()
        if target not in ("3DGS", "2DGS"):
            raise GSBlenderError("target must be 3DGS or 2DGS", code="bad_argument")
        if target == g.representation:
            return {"object": g.name, "representation": g.representation, "changed": False}
        if target == "2DGS":
            scale = g.scale.copy()
            thin = np.argmin(scale, axis=1)
            normals = g.ensure_normal().copy()
            idx = np.arange(g.count)
            scale[idx, thin] = np.minimum(scale[idx, thin], scale.max(1) * 0.02)
            g.scale = scale
            g.disk_normal = normals
            g.representation = "2DGS"
        else:
            scale = g.scale.copy()
            # a disk has no thickness: give it the median in-plane radius * 0.25
            thin = np.argmin(scale, axis=1)
            median = np.median(np.sort(scale, axis=1)[:, 1])
            scale[np.arange(g.count), thin] = max(float(median) * 0.25, 1e-6)
            g.scale = scale
            g.disk_normal = None
            g.representation = "3DGS"
        self.session._bump()
        return {"object": g.name, "representation": g.representation, "changed": True,
                "note": "flattened/restored the thinnest axis; the spec records the convention"}

    # ------------------------------------------------------------ IO-04
    def _export_path(self, path, default_name: str) -> Path:
        """A relative export path lands in the session's ``exports/``.

        ``export_material_metadata("materials.json")`` used to write into
        whatever directory the process happened to start in; an agent's
        artifacts must stay with the session it can later find again.
        """
        base = Path(self.session.artifact_dir("exports"))
        if path is None:
            return base / default_name
        p = Path(path).expanduser()
        return p if p.is_absolute() else base / p

    def save_material_metadata(self, path=None, object_id: Optional[str] = None) -> Dict[str, Any]:
        """Material per region plus the BRDF adapter, as a portable JSON."""
        g = self.session.get(object_id)
        rs = self.session.regions.get(g.name)
        out: Dict[str, Any] = {"format": "gsblender/material-metadata/1", "object": g.name,
                               "parameter_space": "pbr_metallic_roughness_linear",
                               "brdf": "metallic_ggx", "regions": {}}
        if rs is not None:
            for name in list(rs.material):
                stats = rs.get(name).stats(g)
                out["regions"][name] = stats["material"]
        mat = g.material
        out["global"] = {"albedo_mean": mat.albedo.mean(0).tolist(),
                         "roughness_mean": float(mat.roughness.mean()),
                         "metallic_mean": float(mat.metallic.mean())}
        p = self._export_path(path, f"{g.name}.material.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        return {"object": g.name, "path": str(p), "regions": len(out["regions"])}

    # ------------------------------------------------------------ IO-05
    def save_region_annotations(self, path=None, object_id: Optional[str] = None) -> Dict[str, Any]:
        """Region names, kinds, semantics and the gaussian ids they cover."""
        g = self.session.get(object_id)
        rs = self.session.region_manager.set_for(g.name)
        annotations = {}
        for space in ("material", "component"):
            for name, reg in getattr(rs, space).items():
                rows = np.nonzero(reg.mask)[0] if reg.mask is not None else np.array([], int)
                annotations[name] = {
                    "kind": space, "parent": reg.parent, "description": reg.description,
                    "tags": reg.tags, "material_target": reg.material_target,
                    "gaussian_count": int(len(rows)),
                    "stable_ids": [int(v) for v in g.stable_id[rows].tolist()],
                    # rows are what the importers below can rebuild without
                    # assuming the stable ids survived a third-party re-export
                    "rows": [int(v) for v in rows.tolist()],
                }
        out = {"format": "gsblender/region-annotations/1", "object": g.name,
               "gaussian_count": int(g.count), "regions": annotations}
        p = self._export_path(path, f"{g.name}.regions.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        return {"object": g.name, "path": str(p), "regions": len(annotations),
                "gaussians": int(sum(v["gaussian_count"] for v in annotations.values()))}

    def import_region_annotations(self, path, object_id: Optional[str] = None,
                                  rename_existing: bool = False) -> Dict[str, Any]:
        """Read back what :meth:`save_region_annotations` wrote.

        Regions are matched by ``rows`` when the annotation carries them,
        otherwise by ``stable_ids``.  An existing region of the same name is
        kept (and the import reports it) unless ``rename_existing`` asks for a
        suffix instead of a silent overwrite.
        """
        from gsblender.selection.regions import Region

        g = self.session.get(object_id)
        p = Path(path)
        if not p.exists():
            raise GSBlenderError(
                f"region annotations not found: {p}; write them with export_region_annotations(...) "
                "or check the path", code="not_found")
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GSBlenderError(
                f"{p} is not a region-annotation JSON ({exc}); write one with export_region_annotations(...)",
                code="bad_format") from exc
        if not isinstance(payload, dict) or "regions" not in payload:
            raise GSBlenderError(
                f"{p} has no 'regions' table; it is not one written by export_region_annotations()",
                code="bad_format")
        if payload.get("gaussian_count") != int(g.count):
            raise GSBlenderError(
                f"{p} was written for {payload.get('gaussian_count')} gaussians, object {g.name!r} has "
                f"{int(g.count)}: the rows no longer line up (re-save the annotations from the current object)",
                code="count_mismatch")
        rs = self.session.region_manager.set_for(g.name)
        ids = g.stable_id
        restored, skipped, conflicts = [], [], []
        for name, spec in (payload.get("regions") or {}).items():
            if "rows" in spec:
                rows = np.asarray(spec["rows"], dtype=np.int64)
                rows = rows[(rows >= 0) & (rows < int(g.count))]
            else:
                wanted = np.asarray(spec.get("stable_ids", []), dtype=np.int64)
                rows = np.nonzero(np.isin(ids, wanted))[0] if wanted.size else np.array([], np.int64)
            if not rows.size:
                skipped.append(name)
                continue
            target = name
            if rs.exists(target):
                if rename_existing:
                    i = 2
                    while rs.exists(f"{name}_{i}"):
                        i += 1
                    target = f"{name}_{i}"
                else:
                    conflicts.append(name)
                    continue
            mask = np.zeros(int(g.count), dtype=bool)
            mask[rows] = True
            kind = spec.get("kind") or "material"
            rs._space(kind)[target] = Region(
                name=target, kind=kind, parent=spec.get("parent"), mask=mask,
                description=spec.get("description", ""), tags=dict(spec.get("tags") or {}),
                material_target=dict(spec.get("material_target") or {}),
            )
            restored.append(target)
        self.session._bump()
        return {"object": g.name, "path": str(path), "restored": restored,
                "skipped": skipped, "conflicts": conflicts, "regions": len(rs.material) + len(rs.component)}

    # ------------------------------------------------------------ IO-06
    def validate_asset_compatibility(self, spec=None, required=None, object_id: Optional[str] = None) -> Dict[str, Any]:
        """Can a consumer with ``required`` needs load this asset?"""
        if spec is None:
            spec = self._spec(self.session.get(object_id))
        elif isinstance(spec, (str, Path)) and Path(spec).suffix.lower() in ASSET_SUFFIXES:
            # an asset file is not a spec: a PLY says what it stores (its
            # side spec / disk-normal columns), a binary asset nothing here
            if str(spec).lower().endswith(".ply"):
                return self._validate_ply(Path(spec), dict(required or {}))
            warnings: List[str] = []
            if required and required.get("regions"):
                warnings.append("regions requested but a bare asset file carries none")
            return {"compatible": True, "problems": [], "warnings": warnings,
                    "representation": None, "gaussian_count": None}
        elif isinstance(spec, str) and Path(spec).exists():
            spec = json.loads(Path(spec).read_text(encoding="utf-8"))
        required = dict(required or {})
        problems: List[str] = []
        warnings: List[str] = []
        if spec.get("format") != SPEC_FORMAT:
            problems.append(f"spec format is {spec.get('format')!r}, expected {SPEC_FORMAT!r}")
        rep = required.get("representation")
        if rep and spec.get("representation") != rep:
            problems.append(f"needs {rep}, asset is {spec.get('representation')}")
        sh = required.get("sh_degree")
        if sh is not None and int(spec.get("attributes", {}).get("sh", {}).get("degree", -1)) < int(sh):
            problems.append(f"needs SH degree >= {sh}")
        normal = required.get("normal")
        if normal and spec.get("attributes", {}).get("normal", {}).get("convention") != normal:
            warnings.append(f"normal convention differs ({normal} requested)")
        needs_regions = required.get("regions")
        if needs_regions and not spec.get("regions"):
            warnings.append("regions requested but the asset has none")
        return {"compatible": not problems, "problems": problems, "warnings": warnings,
                "representation": spec.get("representation"), "gaussian_count": spec.get("gaussian_count")}

    @staticmethod
    def _validate_ply(p: Path, required: Dict[str, Any]) -> Dict[str, Any]:
        """What can be checked of a bare PLY: its `representation` and the
        normals it stores."""
        if not p.exists():
            raise GSBlenderError(f"asset not found: {p}", code="not_found")
        described = _describe_ply(p)
        side = p.with_suffix(".spec.json")
        if side.exists():
            # the side spec the export writes is the file's own statement
            stated = json.loads(side.read_text(encoding="utf-8")).get("representation")
            described["2dgs"] = stated == "2DGS"
        problems: List[str] = []
        warnings: List[str] = []
        rep = required.get("representation")
        if rep and described.get("2dgs") != (str(rep).upper() == "2DGS"):
            # a 3DGS file cannot serve a 2DGS consumer (and the reverse): a
            # warning that left ``compatible: true`` told the caller it could
            problems.append(f"needs {rep}, the file is "
                            f"{'2DGS' if described.get('2dgs') else '3DGS'} (its side spec / disk normals)")
        normal = required.get("normal")
        if normal and not described.get("2dgs"):
            warnings.append(f"normal convention {normal} requested; the file stores no normals")
        if required.get("regions"):
            has_regions = False
            if side.exists():
                has_regions = bool(json.loads(side.read_text(encoding="utf-8")).get("regions"))
            if not has_regions:
                warnings.append("regions requested but a bare PLY carries none")
        return {"compatible": not problems, "problems": problems, "warnings": warnings,
                "representation": "2DGS" if described.get("2dgs") else "3DGS",
                "gaussian_count": described["gaussian_count"]}

    # ------------------------------------------------------------ IO-07
    def describe_asset_file(self, path) -> Dict[str, Any]:
        """Read what a file contains without loading it into the session."""
        p = Path(path)
        if not p.exists():
            raise GSBlenderError(f"asset not found: {p}", code="not_found")
        spec_path = p.with_suffix(".spec.json")
        if p.suffix.lower() == ".json":
            # a spec / annotation file describes itself
            return json.loads(p.read_text(encoding="utf-8"))
        if spec_path.exists() and p.suffix.lower() != ".splat":
            # a splat carries no SH rest and fixed-size records; its own size
            # is the authority on how many gaussians it holds
            return json.loads(spec_path.read_text(encoding="utf-8"))
        if p.suffix.lower() == ".ply":
            return _describe_ply(p)
        if p.suffix.lower() == ".splat":
            size = p.stat().st_size
            return {"format": "splat", "gaussian_count": size // SPLAT_RECORD,
                    "record_bytes": SPLAT_RECORD, "sh_degree": 0}
        return {"format": p.suffix.lstrip("."), "bytes": p.stat().st_size}


def _sh_degree(rest_triplets: int) -> int:
    return {0: 0, 3: 1, 8: 2, 15: 3}.get(int(rest_triplets), -1)
