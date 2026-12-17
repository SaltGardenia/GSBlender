"""Unified Gaussian asset abstraction (3DGS and 2DGS).

The plan asks for one interface regardless of representation::

    class GaussianObject:  geometry / appearance / material / visibility / metadata
    class GaussianGeometry: position / rotation / scale / opacity / normal
    class GaussianMaterial: albedo / roughness / metallic

:class:`GaussianObject` owns *raw* arrays exactly as stored in the PLY
(log-scales, logit opacity, ``f_dc``/``f_rest`` SH coefficients) plus a small
set of derived, semantic ones:

- ``albedo``     — RGB reflectance, i.e. what the Gaussian looks like under an
  ideal Lambertian white light estimate.  Initialised from SH DC and refreshed
  by material reconstruction (ME-28).
- ``roughness``  — physical roughness, initialised from multi-view albedo
  residual statistics (``estimate``).
- ``metallic``   — physical metallic, initialised with a chroma heuristic.
- ``sh_*``       — view dependent appearance.

A :class:`GaussianMaterial` view groups the physical fields so that editing code
never touches raw tensors.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from gsblender.core import ply_io
from gsblender.core.mathutils import normalize, sigmoid
from gsblender.core.results import GSBlenderError

SH_C0 = 0.28209479177387814
SH_BANDS = {0: 0, 1: 3, 2: 8, 3: 15}

#: Attributes that may be written by editing APIs.
SEMANTIC_FIELDS = (
    "position", "rotation", "scale", "opacity",
    "albedo", "roughness", "metallic", "normal",
)


def sh_degree_from_rest(n_rest: int) -> int:
    if n_rest <= 0:
        return 0
    for deg, need in SH_BANDS.items():
        if n_rest == need:
            return deg
    raise GSBlenderError(f"unsupported SH coefficient count: {n_rest}", code="bad_sh")


def rgb_to_sh_dc(rgb: np.ndarray) -> np.ndarray:
    return (np.asarray(rgb, dtype=np.float32) - 0.5) / SH_C0


def _json_safe(value):
    """numpy arrays / scalars inside metadata -> JSON-safe python values."""
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 4096 else f"<ndarray {value.shape}>"
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def sh_dc_to_rgb(dc: np.ndarray) -> np.ndarray:
    return np.clip(SH_C0 * np.asarray(dc, dtype=np.float64) + 0.5, 0.0, 1.0)


@dataclass
class GaussianGeometry:
    position: np.ndarray          # (N, 3) world space, metres
    rotation: np.ndarray          # (N, 4) quaternion wxyz (3DGS convention)
    scale: np.ndarray             # (N, 3) linear (exp of stored log-scale)
    opacity: np.ndarray           # (N,) in [0, 1]
    normal: Optional[np.ndarray]  # (N, 3) unit normals (estimated if not stored)


@dataclass
class GaussianMaterial:
    albedo: np.ndarray            # (N, 3) linear RGB reflectance
    roughness: np.ndarray         # (N,)
    metallic: np.ndarray          # (N,)
    specular: Optional[np.ndarray] = None  # dielectric F0 multiplier (N,)


@dataclass
class VisibilityStats:
    visible_ratio: Optional[np.ndarray] = None   # per-gaussian visible frame ratio
    views_total: int = 0
    mean_coverage: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class GaussianObject:
    """A single Gaussian splatting asset (3DGS, 2DGS or hybrid)."""

    def __init__(
        self,
        name: str,
        *,
        representation: str = "3DGS",
        position: np.ndarray,
        rotation: np.ndarray,
        scale: np.ndarray,
        opacity: np.ndarray,
        sh_dc: np.ndarray,
        sh_rest: Optional[np.ndarray] = None,
        normal: Optional[np.ndarray] = None,
        albedo: Optional[np.ndarray] = None,
        roughness: Optional[np.ndarray] = None,
        metallic: Optional[np.ndarray] = None,
        disk_normal: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
        source_path: Optional[str] = None,
        extra_properties: Optional[Dict[str, np.ndarray]] = None,
    ):
        rep = representation.upper()
        if rep not in ("3DGS", "2DGS"):
            raise GSBlenderError(f"unknown representation {representation!r}", code="bad_representation")
        self.name = name
        self.representation = rep
        self.position = np.ascontiguousarray(position, dtype=np.float32).reshape(-1, 3)
        n = len(self.position)
        self.rotation = np.ascontiguousarray(rotation, dtype=np.float32).reshape(n, 4)
        self.scale = np.ascontiguousarray(scale, dtype=np.float32).reshape(n, 3)
        self.opacity = np.ascontiguousarray(opacity, dtype=np.float32).reshape(n)
        self.sh_dc = np.ascontiguousarray(sh_dc, dtype=np.float32).reshape(n, 3)
        if sh_rest is not None and sh_rest.size:
            self.sh_rest = np.ascontiguousarray(sh_rest, dtype=np.float32).reshape(n, -1)
        else:
            self.sh_rest = np.zeros((n, 0), dtype=np.float32)
        self.sh_degree = sh_degree_from_rest(self.sh_rest.shape[1] // 3)
        self.sh_bands = self.sh_degree
        # normals (per-gaussian surface normal; for 3DGS the thinnest axis)
        if normal is not None:
            self.normal = np.ascontiguousarray(normal, dtype=np.float32).reshape(n, 3)
            self.normal_estimated = False
        else:
            self.normal = None  # lazily estimated
            self.normal_estimated = True
        self.disk_normal = disk_normal if disk_normal is not None else None
        # material
        self._albedo = albedo
        self._roughness = roughness
        self._metallic = metallic
        self.deleted = np.zeros(n, dtype=bool)
        # stable identity (plan 2, #1): survives deletion, compaction and
        # duplication; ``lineage`` records origin / merge / split links
        from gsblender.core.identity import ensure_ids, ensure_lineage

        self.stable_id = ensure_ids(self)
        self.lineage = ensure_lineage(self)
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.source_path = source_path
        self.extra_properties = dict(extra_properties or {})
        self.covariance_scale = np.ones(n, dtype=np.float64)
        self.render_service = None  # set by the session (screen-space frame cache)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_ply(cls, path: str | Path, name: Optional[str] = None) -> "GaussianObject":
        path = Path(path)
        elems = ply_io.read_ply(path, elements=["vertex"])
        if "vertex" not in elems:
            raise GSBlenderError(f"{path} has no vertex element", code="bad_ply")
        v = elems["vertex"].data
        required = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        missing = [r for r in required if r not in v]
        if missing:
            raise GSBlenderError(f"{path} is not a gaussian PLY, missing {missing}", code="bad_ply")
        pos = np.stack([v["x"], v["y"], v["z"]], axis=1)
        scale = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1))
        rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1)
        opac = sigmoid(v["opacity"])
        sh_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1)
        rest_keys = sorted([k for k in v if k.startswith("f_rest_")], key=lambda s: int(s.split("_")[-1]))
        if rest_keys:
            # 3DGS stores channel-major: [R..., G..., B...]
            rest = np.stack([v[k] for k in rest_keys], axis=1)
            per = rest.shape[1] // 3
            rest = np.concatenate([rest[:, :per], rest[:, per:2 * per], rest[:, 2 * per:3 * per]], axis=1)
        else:
            rest = None
        normal = None
        if "nx" in v and "ny" in v and "nz" in v:
            nrm = np.stack([v["nx"], v["ny"], v["nz"]], axis=1)
            # Some reconstructions store unnormalised / degenerate normals.
            lens = np.linalg.norm(nrm, axis=1)
            valid = lens > 0.2
            if valid.mean() > 0.9 and (lens[valid] < 1.5).all():
                nrm[valid] /= lens[valid, None]
                nrm[~valid] = 0.0
                normal = nrm
        scale_ratio = scale.max(axis=1) / np.maximum(scale.min(axis=1), 1e-12)
        rep = "2DGS" if np.median(scale_ratio) > 20 else "3DGS"
        extra = {k: arr for k, arr in v.items() if k not in required and not k.startswith(("f_rest_", "nx", "ny", "nz"))}
        # material and 2DGS disk normals written by to_ply_columns come back as
        # semantic fields, not anonymous extra properties
        albedo = roughness = metallic = disk_normal = None
        if all(k in extra for k in ("albedo_0", "albedo_1", "albedo_2")):
            albedo = np.stack([extra.pop("albedo_0"), extra.pop("albedo_1"), extra.pop("albedo_2")], axis=1)
        if "roughness" in extra and np.asarray(extra["roughness"]).ndim == 1:
            roughness = extra.pop("roughness")
        if "metallic" in extra and np.asarray(extra["metallic"]).ndim == 1:
            metallic = extra.pop("metallic")
        if all(k in extra for k in ("2dgs_normal_0", "2dgs_normal_1", "2dgs_normal_2")):
            disk_normal = np.stack([extra.pop("2dgs_normal_0"), extra.pop("2dgs_normal_1"),
                                    extra.pop("2dgs_normal_2")], axis=1)
        # a tombstoned row (delete_gaussians) is still a row: keep the flag so a
        # save/load round trip does not resurrect it
        deleted = None
        if "deleted" in extra and np.asarray(extra["deleted"]).ndim == 1:
            deleted = np.asarray(extra.pop("deleted")).astype(bool)
        obj = cls(
            name or path.stem,
            representation=rep,
            position=pos, rotation=rot, scale=scale, opacity=opac,
            sh_dc=sh_dc, sh_rest=rest, normal=normal, source_path=str(path),
            albedo=albedo, roughness=roughness, metallic=metallic, disk_normal=disk_normal,
            extra_properties=extra,
        )
        if deleted is not None and len(deleted) == obj.count:
            obj.deleted = deleted
        obj.metadata["ply_header_properties"] = [p for p, _ in elems["vertex"].properties]
        obj.metadata["loaded_from"] = str(path)
        obj.compute_covariance_scale()
        return obj

    def to_ply_columns(self) -> Dict[str, np.ndarray]:
        cols: Dict[str, np.ndarray] = {
            "x": self.position[:, 0], "y": self.position[:, 1], "z": self.position[:, 2],
        }
        if self.normal is not None:
            cols.update({"nx": self.normal[:, 0], "ny": self.normal[:, 1], "nz": self.normal[:, 2]})
        cols.update({"f_dc_0": self.sh_dc[:, 0], "f_dc_1": self.sh_dc[:, 1], "f_dc_2": self.sh_dc[:, 2]})
        if self.sh_rest.size:
            per = self.sh_rest.shape[1] // 3
            for c in range(3):
                for i in range(per):
                    cols[f"f_rest_{c * per + i}"] = self.sh_rest[:, c * per + i]
        safe_op = np.clip(self.opacity, 1e-6, 1 - 1e-6)
        cols["opacity"] = np.log(safe_op / (1 - safe_op)).astype(np.float32)
        ls = np.log(np.maximum(self.scale, 1e-12)).astype(np.float32)
        cols.update({"scale_0": ls[:, 0], "scale_1": ls[:, 1], "scale_2": ls[:, 2]})
        q = self.rotation / np.maximum(np.linalg.norm(self.rotation, axis=1, keepdims=True), 1e-12)
        cols.update({"rot_0": q[:, 0], "rot_1": q[:, 1], "rot_2": q[:, 2], "rot_3": q[:, 3]})
        # Reconstructed / edited material lives outside the SH + scale/opacity
        # core; without these columns every ME-xx edit was lost as soon as the
        # asset was saved and reloaded (from_ply puts unknown columns into
        # ``extra_properties``).  ``2dgs_normal_*`` restores a disk normal on
        # the 2DGS path.
        if getattr(self, "_albedo", None) is not None and len(self._albedo) == self.count:
            alb = np.asarray(self._albedo, np.float32)
            cols.update({"albedo_0": alb[:, 0], "albedo_1": alb[:, 1], "albedo_2": alb[:, 2]})
        if getattr(self, "_roughness", None) is not None and len(self._roughness) == self.count:
            cols["roughness"] = np.asarray(self._roughness, np.float32)
        if getattr(self, "_metallic", None) is not None and len(self._metallic) == self.count:
            cols["metallic"] = np.asarray(self._metallic, np.float32)
        dn = getattr(self, "disk_normal", None)
        if dn is not None and len(dn) == self.count:
            cols.update({"2dgs_normal_0": dn[:, 0], "2dgs_normal_1": dn[:, 1], "2dgs_normal_2": dn[:, 2]})
        deleted = getattr(self, "deleted", None)
        if deleted is not None and np.asarray(deleted).any():
            cols["deleted"] = np.asarray(deleted).astype(np.float32)
        return cols

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        if path.suffix == ".npz":
            np.savez_compressed(
                path, position=self.position, rotation=self.rotation, scale=self.scale,
                opacity=self.opacity, sh_dc=self.sh_dc, sh_rest=self.sh_rest,
                normal=self.normal if self.normal is not None else np.zeros((0, 3)),
                albedo=self._albedo if self._albedo is not None else np.zeros((0, 3)),
                roughness=self._roughness if self._roughness is not None else np.zeros(0),
                metallic=self._metallic if self._metallic is not None else np.zeros(0),
                deleted=self.deleted, representation=self.representation,
                name=self.name, metadata=json.dumps(_json_safe(self.metadata)),
            )
            return path
        return ply_io.write_gaussian_ply(path, self)

    # a PLY carries gaussians and their material columns, not the session
    # provenance; the sidecar keeps the metadata an agent needs to resume
    SIDECAR_SUFFIX = ".gsblender.json"
    SIDECAR_FORMAT = "gsblender/asset-sidecar/1"

    def save_sidecar(self, path: str | Path) -> Path:
        """Provenance next to an asset file: metadata + stable ids + name."""
        path = Path(path)
        out = path.with_name(path.stem + self.SIDECAR_SUFFIX) if path.suffix else path.with_suffix(self.SIDECAR_SUFFIX)
        payload = {
            "format": self.SIDECAR_FORMAT,
            "name": self.name,
            "representation": self.representation,
            "gaussian_count": int(self.count),
            "metadata": _json_safe(self.metadata),
            "stable_ids": bool(getattr(self, "stable_id", np.zeros(0)).size == self.count),
        }
        out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return out

    @classmethod
    def sidecar_path(cls, path: str | Path) -> Path:
        path = Path(path)
        return path.with_name(path.stem + cls.SIDECAR_SUFFIX)

    def apply_sidecar(self, path: str | Path) -> bool:
        """Restore the provenance written by :meth:`save_sidecar`; True when found."""
        sidecar = self.sidecar_path(path)
        if not sidecar.exists():
            return False
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if payload.get("gaussian_count") not in (None, int(self.count)):
            # an asset that was re-exported by another tool: do not trust it
            return False
        meta = payload.get("metadata")
        if isinstance(meta, dict):
            self.metadata = {**meta, **self.metadata}
        if payload.get("representation"):
            self.representation = payload["representation"]
        self.metadata["sidecar"] = str(sidecar)
        return True

    @classmethod
    def from_table(cls, table, name: str = "asset", *, representation: str = "3DGS") -> "GaussianObject":
        """Build gaussians from a plain ``.npz`` table (``position`` + optional
        ``color``/``albedo``, ``roughness``, ``metallic``, ``opacity``).

        Exported reconstruction tables (see ``tools/blender/export_gaussians.py``)
        have no scales / rotations: they get an isotropic radius from the point
        spacing, which is enough for selection, material work and the rasterizer.
        """
        import json

        pos = np.asarray(table["position"], dtype=np.float32)
        n = len(pos)
        color = None
        for key in ("albedo", "color"):
            if key in table:
                color = np.asarray(table[key], dtype=np.float32)
                break
        if color is None:
            color = np.full((n, 3), 0.5, dtype=np.float32)
        extent = float(np.linalg.norm(pos.max(0) - pos.min(0))) if n else 1.0
        radius = float(table["radius"]) if "radius" in table else max(extent / max(n ** (1.0 / 3.0), 1.0) * 0.6, 1e-4)
        opacity = np.asarray(table["opacity"], np.float32) if "opacity" in table else np.full(n, 0.9, np.float32)
        rot = np.zeros((n, 4), np.float32)
        rot[:, 3] = 1.0
        metadata = {}
        if "metadata" in table:
            try:
                metadata = json.loads(str(table["metadata"]))
            except Exception:
                metadata = {}
        metadata.setdefault("source", "table")
        obj = cls(
            name, representation=representation, position=pos, rotation=rot,
            scale=np.full((n, 3), radius, np.float32), opacity=np.clip(opacity, 0.02, 0.999),
            sh_dc=rgb_to_sh_dc(color), albedo=color,
            roughness=np.asarray(table["roughness"], np.float32) if "roughness" in table else None,
            metallic=np.asarray(table["metallic"], np.float32) if "metallic" in table else None,
            metadata=metadata,
        )
        return obj

    @classmethod
    def load(cls, path: str | Path, name: Optional[str] = None) -> "GaussianObject":
        path = Path(path)
        if path.suffix == ".npz":
            z = np.load(path, allow_pickle=False)
            if "name" not in z.files:
                # derived table (e.g. exported from a Blender reconstruction)
                return cls.from_table(z, name=name or path.stem.replace("_gaussians", ""))
            obj = cls(
                str(z["name"]), representation=str(z["representation"]),
                position=z["position"], rotation=z["rotation"], scale=z["scale"],
                opacity=z["opacity"], sh_dc=z["sh_dc"],
                sh_rest=z["sh_rest"] if z["sh_rest"].size else None,
                normal=z["normal"] if z["normal"].size else None,
                albedo=z["albedo"] if z["albedo"].size else None,
                roughness=z["roughness"] if z["roughness"].size else None,
                metallic=z["metallic"] if z["metallic"].size else None,
            )
            obj.deleted = z["deleted"]
            obj.metadata = json.loads(str(z["metadata"]))
            obj.compute_covariance_scale()
            return obj
        return cls.from_ply(path)

    # ------------------------------------------------------------ material
    @property
    def albedo(self) -> np.ndarray:
        if self._albedo is None:
            self._albedo = sh_dc_to_rgb(self.sh_dc).astype(np.float32)
            self.metadata.setdefault("albedo_source", "initial_sh_dc")
        return self._albedo

    @albedo.setter
    def albedo(self, v):
        self._albedo = np.asarray(v, dtype=np.float32)

    def _heuristic_metallic(self) -> np.ndarray:
        """Chroma / brightness heuristic: achromatic + bright + low variance -> metal."""
        a = self.albedo
        mx = a.max(axis=1)
        mn = a.min(axis=1)
        chroma = (mx - mn) / np.maximum(mx, 1e-6)
        m = np.clip((0.35 - chroma) / 0.25, 0, 1) * np.clip((mx - 0.35) / 0.3, 0, 1)
        return (0.15 + 0.55 * m).astype(np.float32)

    @property
    def metallic(self) -> np.ndarray:
        if self._metallic is None:
            self._metallic = self._heuristic_metallic()
            self.metadata.setdefault("metallic_source", "chroma_heuristic")
        return self._metallic

    @metallic.setter
    def metallic(self, v):
        self._metallic = np.asarray(v, dtype=np.float32)

    @property
    def roughness(self) -> np.ndarray:
        if self._roughness is None:
            self._roughness = self._heuristic_roughness()
            self.metadata.setdefault("roughness_source", "local_albedo_variance_heuristic")
        return self._roughness

    @roughness.setter
    def roughness(self, v):
        self._roughness = np.asarray(v, dtype=np.float32)

    def _heuristic_roughness(self) -> np.ndarray:
        """High local colour variance -> rough; smooth surfaces -> low roughness."""
        a = self.albedo
        if len(a) < 2:
            return np.full(len(a), 0.5, dtype=np.float32)
        step = max(1, len(a) // 200000)
        idx = np.arange(0, len(a), step)
        # positions may have grown since the albedo was cached (duplication
        # appends rows without patching the cached material arrays): work on the
        # cached-sized prefix only
        vals = a[idx]
        pos = self.position[idx] if len(self.position) >= len(a) else self.position
        if len(pos) != len(vals):
            pos = pos[np.minimum(idx, len(pos) - 1)]
        # pick a coarse grid for a cheap neighbourhood variance
        cell = np.floor((pos - pos.min(0)) / max(1e-6, float((pos.max(0) - pos.min(0)).max()) / 64)).astype(np.int64)
        key = cell[:, 0] * 1000000 + cell[:, 1] * 1000 + cell[:, 2]
        _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
        mean = np.zeros((counts.shape[0], 3))
        np.add.at(mean, inv, vals)
        mean /= counts[:, None]
        var = np.zeros(counts.shape[0])
        np.add.at(var, inv, np.sum((vals - mean[inv]) ** 2, axis=1))
        var /= np.maximum(counts, 1)
        rough = 0.15 + 0.75 * np.clip(np.sqrt(var) / 0.25, 0, 1)
        out = np.empty(len(a), dtype=np.float32)
        out[idx] = rough[inv]
        if step > 1:
            out[:] = np.interp(np.arange(len(a)), idx, rough[inv])
        return out.astype(np.float32)

    @property
    def material(self) -> GaussianMaterial:
        return GaussianMaterial(albedo=self.albedo, roughness=self.roughness, metallic=self.metallic)

    @property
    def geometry(self) -> GaussianGeometry:
        return GaussianGeometry(
            position=self.position, rotation=self.rotation, scale=self.scale,
            opacity=self.opacity, normal=self.normal,
        )

    # ------------------------------------------------------------ geometry
    @property
    def count(self) -> int:
        return len(self.position)

    @property
    def active_mask(self) -> np.ndarray:
        return ~self.deleted

    def ensure_normal(self) -> np.ndarray:
        if self.normal is None:
            self.normal = self.estimate_normal()
            self.normal_estimated = True
        return self.normal

    def rotation_matrices(self) -> np.ndarray:
        """Per-gaussian rotation matrices with ``M @ v`` rotating a local axis v."""
        return quat_wxyz_to_matrix(self.rotation)

    def estimate_normal(self) -> np.ndarray:
        """Per-gaussian normal = normalised thinnest axis of the gaussian."""
        Rs = self.rotation_matrices()
        thinnest = np.argmin(self.scale, axis=1)  # (N,)
        # fancy indexing would pair the per-row index with the *row* axis;
        # take the thinnest local axis (a column of R) for every gaussian
        n = np.stack([Rs[i, :, thinnest[i]] for i in range(len(Rs))]) if len(Rs) else np.zeros((0, 3))
        return normalize(n).astype(np.float32)

    def compute_covariance_scale(self) -> None:
        """Per-gaussian global scale factor (median linear scale), used for distance culling."""
        self.covariance_scale = np.median(self.scale, axis=1).astype(np.float64)

    def compute_covariance(self) -> np.ndarray:
        """Full 3D covariance matrices (N, 3, 3)."""
        Rs = self.rotation_matrices()
        S = self.scale.astype(np.float64)
        M = Rs * S[:, None, :]
        return M @ np.transpose(M, (0, 2, 1))

    def covariance_cached(self) -> np.ndarray:
        """Full covariance matrices, memoised until the geometry changes.

        The key is the exact rotation/scale bytes, not sums or std: a
        permutation of the axes (or a quaternion sign change that leaves the
        summary statistics intact) changes the covariance and used to reuse a
        stale one.
        """
        key = (self.rotation.shape, self.scale.shape,
               self.rotation.tobytes(), self.scale.tobytes())
        cache = getattr(self, "_cov_cache", None)
        if cache is None:
            cache = {"key": key, "value": None}
            self._cov_cache = cache
        if cache["value"] is None or cache["key"] != key:
            cache["value"] = self.compute_covariance()
            cache["key"] = key
        return cache["value"]

    def bounds(self) -> np.ndarray:
        """Axis-aligned bbox taking gaussian extent into account -> (2, 3)."""
        ext = self.scale.max(axis=1)
        lo = (self.position - ext[:, None]).min(0)
        hi = (self.position + ext[:, None]).max(0)
        return np.stack([lo, hi]).astype(np.float64)

    def center(self) -> np.ndarray:
        lo, hi = self.bounds()
        return (lo + hi) * 0.5

    def radius(self) -> float:
        lo, hi = self.bounds()
        return float(np.linalg.norm(hi - lo)) * 0.5

    # ------------------------------------------------------------- editing
    def apply_transform(self, matrix4: np.ndarray, indices: Optional[np.ndarray] = None) -> None:
        """Apply a 4x4 rigid-ish transform to positions and (optionally) rotate gaussians."""
        from gsblender.core.mathutils import normalize as _n
        M = np.asarray(matrix4, dtype=np.float64)
        idx = np.arange(self.count) if indices is None else np.asarray(indices)
        R = M[:3, :3]
        t = M[:3, 3]
        self.position[idx] = (self.position[idx].astype(np.float64) @ R.T + t).astype(np.float32)
        # rotate normals / quaternions
        Rs = rodrigues_to_mat_batch(self.rotation[idx])
        det = float(np.linalg.det(R))
        if abs(det) > 1e-9:
            Rn = mat_to_quat_batch(R @ Rs)
            self.rotation[idx] = Rn.astype(np.float32)
        if self.normal is not None:
            self.normal[idx] = _n(self.normal[idx].astype(np.float64) @ R.T).astype(np.float32)
        s = float(np.cbrt(abs(det))) if abs(det) > 1e-9 else 1.0
        if abs(det - 1.0) > 1e-6 and abs(det) > 1e-9:
            self.scale[idx] = (self.scale[idx] * s).astype(np.float32)

    def delete(self, indices) -> int:
        idx = np.asarray(indices)
        if idx.dtype == bool:
            idx = np.nonzero(idx)[0]
        if not hasattr(self, "removed_positions"):
            self.removed_positions: Dict[int, List[float]] = {}
        for r in idx.tolist():
            self.removed_positions[int(self.stable_id[r])] = [float(x) for x in self.position[r]]
        if len(self.removed_positions) > 50000:
            self.removed_positions = dict(list(self.removed_positions.items())[-20000:])
        self.deleted[idx] = True
        self.metadata["deleted_total"] = int(self.deleted.sum())
        return int(idx.size)

    def compact(self) -> None:
        """Drop deleted gaussians in place (renumbers ids)."""
        keep = ~self.deleted
        if keep.all():
            return
        self.position = self.position[keep]
        self.rotation = self.rotation[keep]
        self.scale = self.scale[keep]
        self.opacity = self.opacity[keep]
        self.sh_dc = self.sh_dc[keep]
        if self.sh_rest.size:
            self.sh_rest = self.sh_rest[keep]
        if self._albedo is not None:
            self._albedo = self._albedo[keep]
        if self._roughness is not None:
            self._roughness = self._roughness[keep]
        if self._metallic is not None:
            self._metallic = self._metallic[keep]
        if self.normal is not None:
            self.normal = self.normal[keep]
        if self.disk_normal is not None:
            self.disk_normal = self.disk_normal[keep]

        self.stable_id = self.stable_id[keep]
        if getattr(self, 'lineage', None) is not None:
            self.lineage = self.lineage[keep]
        self.deleted = np.zeros(self.count, dtype=bool)
        self._renumber_references(keep)
        self.compute_covariance_scale()

    def _renumber_references(self, keep: np.ndarray) -> None:
        """Apply a compaction to everything that is indexed by row.

        Region masks, the current selection and the action log all store
        per-row arrays; if they are not renumbered with the same survival map
        they silently start describing different gaussians.  The session hands
        those owners over when it loads the object.
        """
        remap = np.full(len(keep), -1, dtype=np.int64)
        remap[np.nonzero(keep)[0]] = np.arange(int(keep.sum()))

        for rs in getattr(self, "_regions_ref", []) or []:
            for reg in list(rs.material.values()) + list(rs.component.values()):
                if reg.mask is not None and len(reg.mask) == len(keep):
                    reg.mask = reg.mask[keep]
                for attr in ("confidence", "observed"):
                    arr = getattr(reg, attr, None)
                    if arr is not None and len(arr) == len(keep):
                        setattr(reg, attr, arr[keep])

        sel = getattr(self, "_selection_ref", None)
        if sel is not None and self.name in getattr(sel, "masks", {}):
            mask = sel.masks[self.name]
            if len(mask) == len(keep):
                sel.masks[self.name] = mask[keep]

        actions = getattr(self, "_actions_ref", None)
        for rec in getattr(actions, "records", []) or []:
            for side in ("before", "after"):
                snap = getattr(rec, side, {}).get(self.name)
                if not snap:
                    continue
                for fname, value in list(snap.items()):
                    if isinstance(value, np.ndarray) and len(value) == len(keep):
                        snap[fname] = value[keep]
            idx_by = rec.details.get("_indices_by_object") if isinstance(rec.details, dict) else None
            if isinstance(idx_by, dict) and self.name in idx_by:
                rows = idx_by[self.name]
                if rows is not None:
                    rows = np.asarray(rows)
                    if rows.size and int(rows.max()) < len(keep):
                        new_rows = remap[rows]
                        idx_by[self.name] = new_rows[new_rows >= 0]
                    else:
                        idx_by[self.name] = None
            if rec.indices is not None and len(rec.indices) and int(np.max(rec.indices)) < len(keep):
                new_rows = remap[np.asarray(rec.indices)]
                if new_rows.size and int(new_rows.min()) >= 0:
                    # ``indices`` belong to whichever object the record targeted;
                    # only rewrite it when every row survived
                    rec.indices = new_rows

    def subset(self, indices, name: Optional[str] = None) -> "GaussianObject":
        idx = np.asarray(indices)
        return self._subset_object(idx, name)

    def strip_render_service(self) -> None:
        """Detach the shared frame cache (a snapshot must not reuse it)."""
        self.render_service = None

    def _subset_object(self, idx, name=None) -> "GaussianObject":
        sub = GaussianObject(
            name or f"{self.name}_subset", representation=self.representation,
            position=self.position[idx], rotation=self.rotation[idx], scale=self.scale[idx],
            opacity=self.opacity[idx], sh_dc=self.sh_dc[idx],
            sh_rest=self.sh_rest[idx] if self.sh_rest.size else None,
            normal=self.normal[idx] if self.normal is not None else None,
            albedo=self._albedo[idx] if self._albedo is not None else None,
            roughness=self._roughness[idx] if self._roughness is not None else None,
            metallic=self._metallic[idx] if self._metallic is not None else None,
            metadata={"subset_of": self.name},
        )
        if self.stable_id is not None:  # the subset keeps its source identities
            sub.stable_id = self.stable_id[idx].copy()
            if getattr(self, "lineage", None) is not None:
                sub.lineage = self.lineage[idx].copy()
        return sub

    def copy(self) -> "GaussianObject":
        return GaussianObject(
            self.name, representation=self.representation,
            position=self.position.copy(), rotation=self.rotation.copy(), scale=self.scale.copy(),
            opacity=self.opacity.copy(), sh_dc=self.sh_dc.copy(),
            sh_rest=self.sh_rest.copy() if self.sh_rest.size else None,
            normal=self.normal.copy() if self.normal is not None else None,
            albedo=self._albedo.copy() if self._albedo is not None else None,
            roughness=self._roughness.copy() if self._roughness is not None else None,
            metallic=self._metallic.copy() if self._metallic is not None else None,
            metadata=dict(self.metadata), source_path=self.source_path,
        )

    # ------------------------------------------------------------ summary
    def attribute_names(self) -> List[str]:
        names = ["position", "rotation", "scale", "opacity", "albedo", "roughness", "metallic", "sh"]
        if self.disk_normal is not None or self.representation == "2DGS":
            names.append("disk_normal")
        return names

    def to_dict(self) -> Dict[str, Any]:
        lo, hi = self.bounds()
        return {
            "object": self.name,
            "representation": self.representation,
            "gaussian_count": int(self.count),
            "active_count": int(self.active_mask.sum()),
            "sh_degree": int(self.sh_degree),
            "attributes": self.attribute_names(),
            "material_status": self.metadata.get("material_status", "partially_reconstructed"),
            # lists, not ndarrays: to_dict() is the description every tool
            # result is built from, and those are serialised as JSON
            "bounds": [lo.tolist(), hi.tolist()],
            "center": self.center().tolist(),
            "radius": self.radius(),
            "metadata": self.metadata,
        }


def rodrigues_to_mat_batch(q: np.ndarray) -> np.ndarray:
    """wxyz quaternion (N,4) -> rotation matrices (N,3,3), ``R @ v`` rotates v.

    ``mat_to_quat_batch`` is the inverse of this function.
    """
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def mat_to_quat_batch(R: np.ndarray) -> np.ndarray:
    """Matrix (N,3,3) -> quaternion (N,4) in wxyz order (Shepperd's method).

    ``rodrigues_to_mat_batch`` is the exact inverse (``R @ v`` rotates ``v``);
    this used to return the transposed matrix for the same quaternion, which
    made every quaternion written through :func:`matrix_to_quat_wxyz` rotate
    the opposite way.
    """
    R = np.asarray(R, dtype=np.float64)
    n = len(R)
    q = np.zeros((n, 4))
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    tr = m00 + m11 + m22
    cond0 = tr > 0
    s = np.sqrt(np.maximum(tr[cond0] + 1.0, 1e-12)) * 2
    q[cond0, 0] = 0.25 * s
    q[cond0, 1] = (m21[cond0] - m12[cond0]) / s
    q[cond0, 2] = (m02[cond0] - m20[cond0]) / s
    q[cond0, 3] = (m10[cond0] - m01[cond0]) / s
    c1 = ~cond0 & (m00 > m11) & (m00 > m22)
    s = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-12)) * 2
    q[c1, 0] = (m21[c1] - m12[c1]) / s
    q[c1, 1] = 0.25 * s
    q[c1, 2] = (m01[c1] + m10[c1]) / s
    q[c1, 3] = (m02[c1] + m20[c1]) / s
    c2 = ~cond0 & ~c1 & (m11 > m22)
    s = np.sqrt(np.maximum(1.0 + m11[c2] - m00[c2] - m22[c2], 1e-12)) * 2
    q[c2, 0] = (m02[c2] - m20[c2]) / s
    q[c2, 1] = (m01[c2] + m10[c2]) / s
    q[c2, 2] = 0.25 * s
    q[c2, 3] = (m12[c2] + m21[c2]) / s
    c3 = ~cond0 & ~c1 & ~c2
    s = np.sqrt(np.maximum(1.0 + m22[c3] - m00[c3] - m11[c3], 1e-12)) * 2
    q[c3, 0] = (m10[c3] - m01[c3]) / s
    q[c3, 1] = (m02[c3] + m20[c3]) / s
    q[c3, 2] = (m12[c3] + m21[c3]) / s
    q[c3, 3] = 0.25 * s
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    return q


def matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """3x3 matrices (N,3,3) -> wxyz quaternions (N,4); ``R @ v`` rotates ``v``."""
    return mat_to_quat_batch(R)


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """wxyz quaternions (N,4) -> 3x3 matrices (N,3,3); ``R @ v`` rotates ``v``."""
    return rodrigues_to_mat_batch(q)


def gaussian_from_sh(
    name: str,
    position: np.ndarray,
    sh_dc: np.ndarray,
    scale: np.ndarray,
    rotation: np.ndarray,
    opacity: np.ndarray,
    sh_rest: Optional[np.ndarray] = None,
    representation: str = "3DGS",
) -> GaussianObject:
    return GaussianObject(
        name, representation=representation, position=position, rotation=rotation,
        scale=scale, opacity=opacity, sh_dc=sh_dc, sh_rest=sh_rest,
    )


def _json_safe(value):
    """Metadata as JSON can hold it: arrays become lists (and round-trip as lists)."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value
