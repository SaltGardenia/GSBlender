"""Blender 5.3 glue for GSBlender (runs inside Blender only).

The project's ``.blend`` reconstructions store everything on a single mesh
object:

- one *lazy* vertex per Gaussian (about three times the PLY splat count, with
  duplicates sharing a UV — unique UVs = visual samples),
- a ``position`` FLOAT_VECTOR attribute = the owner (sample) position,
- optional ``alpha`` FLOAT attribute = point opacity,
- a UV layer indexing a baked texture atlas,
- textures ``BASE COLOR`` (sRGB), ``METALLIC ROUGHNESS`` (R = AO, G = roughness,
  B = metallic — glTF layout) and ``NORMALMAP``.

This bridge

1. :func:`load_gaussians_from_blend` — extract the per-sample gaussian table,
2. :func:`to_gaussian_object` — turn it into a toolkit :class:`GaussianObject`,
3. :func:`render` — Cycles render from a camera dict,
4. :func:`scene_info` / :func:`list_objects` / ... — scene reads used by the
   Scene Understanding layer when a Blender connection is configured.

It must only be imported inside Blender; the pure-python parts of GSBlender
never import ``bpy`` at module import time.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _bpy():
    import bpy  # noqa: F401 - intentionally requires Blender

    return bpy


# --------------------------------------------------------------------- utils
def mesh_arrays(obj) -> Dict[str, np.ndarray]:
    me = obj.data
    nv = len(me.vertices)
    co = np.zeros(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    out: Dict[str, np.ndarray] = {"co": co.reshape(-1, 3)}
    attr = me.attributes.get("position")
    if attr is not None:
        pos = np.zeros(nv * 3, dtype=np.float32)
        attr.data.foreach_get("vector", pos)
        out["position_attr"] = pos.reshape(-1, 3)
    if me.attributes.get("alpha") is not None and me.attributes["alpha"].data_type == "FLOAT":
        a = np.zeros(nv, dtype=np.float32)
        me.attributes["alpha"].data.foreach_get("value", a)
        out["alpha"] = a
    if me.uv_layers:
        n = len(me.loops)
        uv = np.zeros(n * 2, dtype=np.float32)
        me.uv_layers[0].data.foreach_get("uv", uv)
        out["uv"] = uv.reshape(-1, 2)
        loops = np.zeros(n, dtype=np.int32)
        me.loops.foreach_get("vertex_index", loops)
        out["loops"] = loops
    return out


def image_pixels(img) -> np.ndarray:
    w, h = img.size
    if w == 0 or h == 0:
        try:
            img.reload()
        except Exception:
            pass
        w, h = img.size
    if w == 0 or h == 0:
        return np.zeros((1, 1, 4), dtype=np.float32)
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    return buf.reshape(h, w, 4)


def load_image(path: str) -> np.ndarray:
    """Decode any image Blender understands (EXR with ZIP/PIZ/RLE/B44/DWAA,
    HDR, PNG, ...) into float RGBA, row 0 = top.

    Blender's own loader is the reference decoder for OpenEXR, so the toolkit
    uses it for the compressions its built-in reader does not implement.  The
    image is loaded without changing the scene: a temporary datablock is read
    and released again.
    """
    bpy = _bpy()
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        if not img.has_data:
            img.reload()
        rgba = image_pixels(img)
        w, h = img.size
        if img.colorspace_settings.name.lower().startswith("srgb"):
            rgba[..., :3] = srgb_to_linear(rgba[..., :3])
        return rgba
    finally:
        bpy.data.images.remove(img)


def material_images(obj) -> Dict[str, Any]:
    mats = [m for m in obj.data.materials if m]
    if not mats or not mats[0].use_nodes:
        return {}
    out: Dict[str, Any] = {}
    for nd in mats[0].node_tree.nodes:
        if nd.bl_idname != "ShaderNodeTexImage" or nd.image is None:
            continue
        label = (nd.label or "").upper()
        if "BASE" in label:
            out.setdefault("base", nd.image)
        elif "METALLIC" in label or "ROUGH" in label:
            out.setdefault("mr", nd.image)
        elif "NORMAL" in label:
            out.setdefault("normal", nd.image)
    return out


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def sample_image(img_px: np.ndarray, uv: np.ndarray, linear: bool = False) -> np.ndarray:
    h, w = img_px.shape[:2]
    x = np.clip((uv[:, 0] * w).astype(np.int64), 0, w - 1)
    y = np.clip(((1.0 - uv[:, 1]) * h).astype(np.int64), 0, h - 1)
    rgb = img_px[y, x, :3]
    return srgb_to_linear(np.clip(rgb, 0, 1)) if linear else rgb


# ------------------------------------------------------------- reconstruction
def load_gaussians_from_blend(path: str, object_name: Optional[str] = None,
                              use_textures: bool = True) -> Dict[str, Any]:
    """Extract the per-sample gaussian table from a reconstruction ``.blend``."""
    bpy = _bpy()
    path = os.path.abspath(path)
    if os.path.normcase(bpy.data.filepath or "") != os.path.normcase(path):
        bpy.ops.wm.open_mainfile(filepath=path)
    obj = bpy.data.objects.get(object_name) if object_name else None
    if obj is None:
        meshes = sorted([o for o in bpy.data.objects if o.type == "MESH"], key=lambda o: -len(o.data.vertices))
        if not meshes:
            raise ValueError(f"no mesh objects in {path}")
        obj = meshes[0]
    arr = mesh_arrays(obj)
    if "uv" not in arr or "loops" not in arr:
        raise ValueError("reconstruction mesh has no UV layer")
    uniq_uv, first_idx, loop_sample = np.unique(np.round(arr["uv"], 6), axis=0, return_index=True,
                                                return_inverse=True)
    loop_sample = loop_sample.reshape(-1)
    loops = arr["loops"]
    owner = arr["position_attr"][loops[first_idx]] if "position_attr" in arr else arr["co"][loops[first_idx]]
    opacity = arr["alpha"][loops[first_idx]] if "alpha" in arr else None
    textures = material_images(obj) if use_textures else {}
    color = roughness = metallic = None
    if "base" in textures:
        color = sample_image(image_pixels(textures["base"]), uniq_uv, linear=True).astype(np.float32)
    if "mr" in textures:
        orm = sample_image(image_pixels(textures["mr"]), uniq_uv)
        roughness = np.clip(orm[:, 1], 0, 1).astype(np.float32)
        metallic = np.clip(orm[:, 2], 0, 1).astype(np.float32)
    return {
        "name": obj.name,
        "object": obj,
        "position": owner.astype(np.float32),
        "color": color,
        "roughness": roughness,
        "metallic": metallic,
        "uv": uniq_uv.astype(np.float32),
        "opacity": None if opacity is None else opacity.astype(np.float32),
        "n_gaussians": int(len(uniq_uv)),
        "source": path,
    }


def to_gaussian_object(data: Dict[str, Any], name: Optional[str] = None,
                       scale_hint: Optional[float] = None):
    """Build a toolkit :class:`GaussianObject` from :func:`load_gaussians_from_blend`."""
    from gsblender.core.gaussian import GaussianObject, rgb_to_sh_dc

    pos = data["position"]
    n = len(pos)
    color = data.get("color")
    if color is None:
        color = np.full((n, 3), 0.5, dtype=np.float32)
    extent = float(np.linalg.norm(pos.max(0) - pos.min(0))) if n else 1.0
    s = scale_hint or max(extent / max(n ** (1.0 / 3.0), 1.0) * 0.6, 1e-4)
    scale = np.full((n, 3), s, dtype=np.float32)
    rot = np.zeros((n, 4), dtype=np.float32)
    rot[:, 3] = 1.0
    opacity = data.get("opacity")
    if opacity is None:
        opacity = np.full(n, 0.9, dtype=np.float32)
    return GaussianObject(
        name or data["name"], representation="3DGS", position=pos, rotation=rot, scale=scale,
        opacity=np.clip(opacity, 0.02, 0.999), sh_dc=rgb_to_sh_dc(color),
        albedo=color, roughness=data.get("roughness"), metallic=data.get("metallic"),
        metadata={"source": "blend", "n_visual_samples": int(n),
                  "texture_status": "baked_pbr" if data.get("color") is not None else "sh_only"},
        source_path=data.get("source"),
    )


# ------------------------------------------------------------------ rendering
def configure_cycles(scene, samples: int = 32, device: Optional[str] = None) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = True
    if device:
        scene.cycles.device = device


def camera_matrix(camera_dict: Dict[str, Any]) -> "Any":
    """Camera matrix: built exactly from position / target / up, so the basis
    never depends on Euler sign conventions."""
    import numpy as np
    from mathutils import Matrix

    if "viewmatrix" in camera_dict:
        vm = np.asarray(camera_dict["viewmatrix"], dtype=np.float64).reshape(4, 4)
        return Matrix([list(r) for r in np.linalg.inv(vm)]).to_4x4()
    eye = np.asarray(camera_dict["position"], dtype=np.float64)
    tgt = np.asarray(camera_dict["target"], dtype=np.float64)
    up = np.asarray(camera_dict.get("up", (0.0, 0.0, 1.0)), dtype=np.float64)
    f = tgt - eye
    f /= max(np.linalg.norm(f), 1e-12)
    # right-handed basis (right, up, backward).  For Blender's "+Y up" camera
    # the right axis is "up x forward"; "forward x up" is the mirror image and
    # produced renders that were horizontally flipped against the rasterizer.
    r = np.cross(up, f)
    r /= max(np.linalg.norm(r), 1e-12)
    u = np.cross(f, r)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, u, -f, eye
    return Matrix([list(row) for row in m]).to_4x4()


def world_matrix(camera_dict: Dict[str, Any]) -> "Any":
    """Camera-to-world matrix (Blender basis: +Z backwards, +Y up).

    The toolkit's ``viewmatrix`` already uses the Blender camera basis
    (-Z forward, +Y up), so the camera-to-world matrix is its plain inverse.
    """
    import numpy as np
    from mathutils import Matrix

    vm = np.asarray(camera_dict["viewmatrix"], dtype=np.float64).reshape(4, 4)
    m = np.linalg.inv(vm)
    return Matrix([list(row) for row in m]).to_4x4()


def render(camera_dict: Dict[str, Any], out_path: str, samples: int = 32,
           resolution: Tuple[int, int] = (512, 512), transparent: bool = False) -> str:
    """Cycles-render the current scene from ``camera_dict``.

    Accepts either a ``viewmatrix`` (preferred, exact parity with the toolkit
    rasterizer) or ``position`` / ``target``.
    """
    bpy = _bpy()

    scene = bpy.context.scene
    configure_cycles(scene, samples)
    name = str(camera_dict.get("camera_id", "GSBCamera"))
    cam = bpy.data.objects.get(name)
    if cam is None or cam.type != "CAMERA":
        cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
        scene.collection.objects.link(cam)
    cam.hide_render = False
    cam.hide_set(False)
    mw = camera_matrix(camera_dict)
    # The pose goes in as a rotation + location.  Assigning ``matrix_world``
    # and then its quaternion is NOT equivalent in Blender 5.3: reading
    # ``matrix_world`` back after the assignment returns a transposed
    # (mirrored) TRS matrix until the depsgraph rebuilds it, and the quaternion
    # derived from that mirror is the 180-degree-flipped pose, so Cycles
    # rendered the scene upside down.
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = mw.to_quaternion()
    cam.location = mw.translation
    bpy.context.view_layer.update()  # matrix_world is lazily rebuilt
    if max(abs(a - b_) for ra, rb in zip(cam.matrix_world, mw) for a, b_ in zip(ra, rb)) > 1e-3:
        cam.matrix_world = mw
        bpy.context.view_layer.update()
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.lens = 0.5 * cam.data.sensor_width / math.tan(
        math.radians(float(camera_dict.get("fov_x_deg", 50.0))) * 0.5)
    cam.data.clip_start = float(camera_dict.get("near", 0.01))
    cam.data.clip_end = float(camera_dict.get("far", 100.0))
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = int(resolution[0]), int(resolution[1])
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = transparent
    scene.render.image_settings.file_format = "OPEN_EXR" if out_path.endswith(".exr") else "PNG"
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    return out_path


# --------------------------------------------------------- write-back (edit)
def push_material_to_blend(data: Dict[str, Any], albedo=None, roughness=None, metallic=None) -> Dict[str, Any]:
    """Store edited material on the reconstruction object as override attributes.

    Edits are per gaussian while the mesh stores a baked atlas, so the edits are
    kept as ``mat_override_albedo`` (FLOAT_COLOR) / ``mat_override_roughness`` /
    ``mat_override_metallic`` (FLOAT) point attributes: lossless, undoable and
    readable by :func:`render_overrides`.
    """
    obj = data.get("object")
    if obj is None:
        return {"updated": 0, "reason": "no blender object"}
    n = data["n_gaussians"]
    written = []
    for key, value, kind in (("albedo", albedo, "FLOAT_COLOR"), ("roughness", roughness, "FLOAT"),
                             ("metallic", metallic, "FLOAT")):
        if value is None:
            continue
        v = np.asarray(value, dtype=np.float32)
        if kind == "FLOAT_COLOR" and v.ndim == 1:
            v = np.tile(v.reshape(1, 3), (n, 1))
        values = v.reshape(-1) if kind == "FLOAT" else np.concatenate(
            [v, np.ones((len(v), 1), np.float32)], 1).reshape(-1)
        attr = obj.data.attributes.get(f"mat_override_{key}")
        if attr is None:
            attr = obj.data.attributes.new(f"mat_override_{key}", kind, "POINT")
        if len(attr.data) != n:
            raise ValueError(f"mesh is not the gaussian table ({len(attr.data)} vertices vs {n} gaussians)")
        if kind == "FLOAT_COLOR":
            attr.data.foreach_set("color", values)
        else:
            attr.data.foreach_set("value", values)
        written.append(f"mat_override_{key}")
    return {"updated": n, "attributes": written}


def render_overrides(data: Dict[str, Any], camera_dict: Dict[str, Any], out_path: str,
                     samples: int = 16, resolution: Tuple[int, int] = (512, 512)) -> str:
    """Preview render of edited material using a temporary point cloud.

    A point cloud is the honest representation here: edits are per gaussian and
    the baked texture atlas cannot be rewired without a full re-bake.  The
    toolkit's own rasterizer remains the reference for pixel-exact evaluation
    (identical poses), this preview is for humans inspecting the edit in
    Blender.
    """
    bpy = _bpy()
    pos = np.asarray(data["position"], np.float32)
    col = data.get("color")
    if col is None:
        col = np.full((len(pos), 3), 0.5, np.float32)
    col = np.asarray(col, np.float32)
    if "mat_override_albedo" in data:
        col = np.asarray(data["mat_override_albedo"], np.float32)
    me = bpy.data.meshes.new("GSBPreviewMesh")
    me.vertices.add(len(pos))
    me.vertices.foreach_set("co", pos.ravel())
    # "display_color" is a reserved built-in attribute name
    attr = me.attributes.new("gsb_display_color", "FLOAT_COLOR", "POINT")
    attr.data.foreach_set("color", np.concatenate([col, np.ones((len(col), 1), np.float32)], 1).ravel())
    obj = bpy.data.objects.new("GSBPreview", me)
    bpy.context.scene.collection.objects.link(obj)
    mat = bpy.data.materials.new("GSBPreviewMat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    attr_node = nodes.new("ShaderNodeAttribute")
    attr_node.attribute_name = "gsb_display_color"
    bsdf = next(n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    mat.node_tree.links.new(attr_node.outputs["Color"], bsdf.inputs["Base Color"])
    me.materials.append(mat)
    out = render(camera_dict, out_path, samples=samples, resolution=resolution)
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(me)
    return out


# ------------------------------------------------------------- scene reads
def get_scene_info() -> Dict[str, Any]:
    bpy = _bpy()
    sc = bpy.context.scene
    return {
        "blender_version": bpy.app.version_string,
        "scene": sc.name,
        "engine": sc.render.engine,
        "resolution": [sc.render.resolution_x, sc.render.resolution_y],
        "objects": len(bpy.data.objects),
        "file": bpy.data.filepath,
    }


def list_objects() -> List[Dict[str, Any]]:
    bpy = _bpy()
    out = []
    for o in bpy.data.objects:
        entry = {"name": o.name, "type": o.type, "parent": o.parent.name if o.parent else None,
                 "location": list(o.location), "visible": not o.hide_render}
        if o.type == "MESH":
            entry["vertices"] = len(o.data.vertices)
        out.append(entry)
    return out


def get_object_bounds(name: str) -> Dict[str, Any]:
    bpy = _bpy()
    from mathutils import Vector

    obj = bpy.data.objects[name]
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    lo = [min(c[i] for c in corners) for i in range(3)]
    hi = [max(c[i] for c in corners) for i in range(3)]
    return {"name": name, "min": lo, "max": hi}


def get_object_transform(name: str) -> Dict[str, Any]:
    bpy = _bpy()
    obj = bpy.data.objects[name]
    return {
        "name": name,
        "location": list(obj.location),
        "rotation_euler_deg": [math.degrees(a) for a in obj.rotation_euler],
        "scale": list(obj.scale),
        "matrix_world": [list(row) for row in obj.matrix_world],
    }


def get_object_hierarchy() -> List[Dict[str, Any]]:
    bpy = _bpy()
    return [
        {"id": o.name, "children": [{"id": c.name} for c in o.children]}
        for o in bpy.data.objects if o.parent is None
    ]


def get_selected_objects() -> List[str]:
    bpy = _bpy()
    return [o.name for o in bpy.context.selected_objects]


def get_scene_lighting() -> Dict[str, Any]:
    bpy = _bpy()
    sc = bpy.context.scene
    lights = []
    for o in bpy.data.objects:
        if o.type != "LIGHT":
            continue
        d = o.data
        lights.append({"name": o.name, "type": d.type, "energy": d.energy,
                       "color": list(d.color), "location": list(o.location)})
    world: Dict[str, Any] = {}
    if sc.world and sc.world.use_nodes:
        for nd in sc.world.node_tree.nodes:
            if nd.bl_idname == "ShaderNodeBackground":
                world["strength"] = float(nd.inputs["Strength"].default_value)
                world["color"] = list(nd.inputs["Color"].default_value)
            elif nd.bl_idname == "ShaderNodeTexEnvironment":
                world["hdri"] = nd.image.filepath if nd.image else None
    return {"world": world, "lights": lights}
