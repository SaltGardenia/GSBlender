"""Export the gaussian table of reconstruction .blend files to .npz/.ply.

Blender assets store their material as baked textures on a proxy mesh; this
tool resolves the per-sample gaussian table (position, baked albedo / roughness
/ metallic, opacity) once so the toolkit can load it *outside* Blender.

    blender -b data/blender/kettle.blend --python tools/blender/export_gaussians.py -- \
        --out data/derived/kettle_gaussians.npz
"""
import argparse
import json
import os
import sys

import bpy  # noqa: F401
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gsblender.blender_addon import scene_bridge  # noqa: E402


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--object", default=None)
    a = ap.parse_args(argv)
    data = scene_bridge.load_gaussians_from_blend(bpy.data.filepath, a.object)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    arrays = {k: v for k, v in data.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(a.out, **arrays)
    meta = {k: v for k, v in data.items() if not isinstance(v, np.ndarray) and k != "object"}
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    print("EXPORTED", a.out, data["n_gaussians"])


if __name__ == "__main__":
    main()
