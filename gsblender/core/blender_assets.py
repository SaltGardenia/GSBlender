"""Read material / gaussian data from the project's Blender reconstructions.

The ``.blend`` assets shipped with the project store the reconstruction as
exported by the importer used to build them:

- a *proxy mesh* (the decimated surface, UV-mapped),
- textures baked for that mesh: ``BASE COLOR`` (sRGB), ``METALLIC ROUGHNESS``
  (metallic in B, roughness in G, glTF layout) and ``NORMALMAP``,
- the per-gaussian splats themselves are stored on the same mesh datablock.

This module reads the baked PBR textures so they can be **transferred to the
gaussians** by nearest-neighbour lookup (the mesh is a decimated copy of the
same surface the gaussians describe).  It is used by
:meth:`gsblender.core.scene_understanding.SceneUnderstanding.get_gaussian_material`
and by the MCP bridge; it requires ``bpy`` and is therefore only importable
inside Blender.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def _image_pixels(image) -> np.ndarray:
    """Image pixels as (H, W, C) float in the image's stored colour space."""
    w, h = image.size
    if w == 0 or h == 0:
        raise ValueError(f"image {image.name!r} is not loaded (packed/found?)")
    buf = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(buf)
    return buf.reshape(h, w, 4)


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def sample_uv(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear-ish (nearest) sample by UV; V is flipped (Blender bottom-up)."""
    h, w = image.shape[:2]
    x = np.clip((uv[:, 0] * w).astype(np.int64), 0, w - 1)
    y = np.clip(((1.0 - uv[:, 1]) * h).astype(np.int64), 0, h - 1)
    return image[y, x]


def find_textures(material) -> Dict[str, Any]:
    """Map semantic texture slots from a glTF-like Principled material."""
    out: Dict[str, Any] = {}
    if material is None or not material.use_nodes:
        return out
    for node in material.node_tree.nodes:
        if node.bl_idname != "ShaderNodeTexImage" or node.image is None:
            continue
        label = (node.label or "").upper()
        if "BASE" in label or "BASECOLOR" in label:
            out.setdefault("base_color", node.image)
        elif "METALLIC" in label or "ROUGH" in label or "ORM" in label:
            out.setdefault("metallic_roughness", node.image)
        elif "NORMAL" in label:
            out.setdefault("normal", node.image)
        elif "OCCLUSION" in label:
            out.setdefault("occlusion", node.image)
    return out


def read_baked_material(mesh_object, uv: np.ndarray) -> Dict[str, np.ndarray]:
    """Baked PBR values sampled at the given UVs.

    Returns linear base colour, roughness and metallic (glTF ORM layout:
    R = occlusion, G = roughness, B = metallic).  ``uv`` is one UV pair per
    sample, not per loop.
    """
    me = mesh_object.data
    textures = find_textures(me.materials[0] if me.materials else None)
    out: Dict[str, np.ndarray] = {}
    if "base_color" in textures:
        base = sample_uv(_image_pixels(textures["base_color"]), uv)[:, :3]
        out["albedo"] = _srgb_to_linear(np.clip(base, 0, 1)).astype(np.float32)
    if "metallic_roughness" in textures:
        orm = sample_uv(_image_pixels(textures["metallic_roughness"]), uv)
        out["roughness"] = np.clip(orm[:, 1], 0, 1).astype(np.float32)
        out["metallic"] = np.clip(orm[:, 2], 0, 1).astype(np.float32)
    if "normal" in textures:
        nrm = sample_uv(_image_pixels(textures["normal"]), uv)[:, :3] * 2 - 1
        out["tangent_normal"] = nrm.astype(np.float32)
    return out


def sample_uv_table(mesh_object, uv: np.ndarray) -> Dict[str, np.ndarray]:
    """Texture values for exactly the given UV table (one row per gaussian)."""
    return read_baked_material(mesh_object, np.asarray(uv, dtype=np.float64))


def transfer_to_gaussians(positions: np.ndarray, mesh_object, k: int = 4,
                          chunk: int = 100_000) -> Dict[str, np.ndarray]:
    """Nearest-neighbour transfer of baked material from a mesh to gaussians.

    ``positions`` are the gaussian centres (N, 3); the chunked lookup keeps the
    peak memory low for several hundred thousand gaussians.
    """
    from gsblender.core.pointcloud import knn

    me = mesh_object.data
    nv = len(me.vertices)
    co = np.empty(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    loops_vert = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", loops_vert)
    uv_all = np.zeros(len(me.loops) * 2, dtype=np.float32)
    me.uv_layers[0].data.foreach_get("uv", uv_all)
    uv_all = uv_all.reshape(-1, 2)
    first_loop = np.full(nv, -1, dtype=np.int64)
    np.maximum.at(first_loop, loops_vert, np.arange(len(loops_vert)))
    first_loop = np.maximum(first_loop, 0)
    mats = read_baked_material(mesh_object, uv=uv_all[first_loop])
    out: Dict[str, np.ndarray] = {}
    n = len(positions)
    for key, arr in mats.items():
        if key == "tangent_normal":
            continue
        res = np.zeros((n,) + arr.shape[1:], dtype=np.float32)
        for s0 in range(0, n, chunk):
            pos = positions[s0:s0 + chunk]
            nb, _ = knn(co, pos, k)
            valid = nb >= 0
            w = valid.astype(np.float64)
            gathered = np.where(valid[..., None], arr[np.maximum(nb, 0)], 0.0) if arr.ndim == 2 else np.where(valid, arr[np.maximum(nb, 0)], 0.0)
            ws = np.maximum(w.sum(1), 1.0)
            acc = (gathered * (w[..., None] if arr.ndim == 2 else w)).sum(1)
            res[s0:s0 + len(pos)] = acc / (ws[:, None] if arr.ndim == 2 else ws)
        out[key] = res
    return out
