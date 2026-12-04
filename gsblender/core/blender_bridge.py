"""Blender-side bridge.

The toolkit runs in two modes:

- **Standalone** (default): numpy + a software gaussian rasterizer.  Everything
  works headless and is what the automated tests / Blender ``-b`` checks use.
- **Blender-backed**: inside Blender (``bpy`` importable) the same API reads and
  writes the native mesh object that a 3DGS importer (or these ``.blend`` assets)
  provides.  :func:`scene_backend` exposes scene objects / cameras / lights, and
  :class:`gsblender.blender_addon` ships the same API as an add-on with panels
  and operators.

This module is intentionally a thin shim: it never imports ``bpy`` at module
import time, so the pure-python parts stay importable anywhere.
"""

from __future__ import annotations

import importlib.util
from typing import Any


def has_bpy() -> bool:
    return importlib.util.find_spec("bpy") is not None


def get_bpy() -> Any:
    try:
        import bpy  # type: ignore

        return bpy
    except Exception:  # pragma: no cover - only hit outside Blender
        return None


def scene_backend(blender_module=None):
    """Return ``blender_module`` when available, else a headless placeholder.

    A module object is used instead of a class so that both the in-process
    Blender bridge and the Blender-MCP transport (``blender_module`` given)
    satisfy the same interface: ``get_scene_info()``, ``list_objects()`` ...
    """
    if blender_module is not None:
        return blender_module
    from gsblender.blender_addon import scene_bridge

    return scene_bridge


def object_to_gaussian(obj) -> "Any":
    """Convert a Blender mesh object into a :class:`GaussianObject`.

    The importer used for the project assets stores Gaussians as mesh vertices
    (133k-ported geometry, UV encoded albedo/rough/metal textures and SH in
    custom attributes), so the generic path here reads the mesh, its UV layers
    and attributes.  Objects that are already gaussian point clouds (one vertex
    per gaussian with a ``gaussian`` attribute or a geometry-node cloud) are read
    directly.
    """
    raise NotImplementedError("blender_addon.scene_bridge provides object_to_gaussian in Blender")
