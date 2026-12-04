"""PLY reader / writer for 3D Gaussian Splatting reconstructions.

Handles both ASCII and binary PLY, the standard 3DGS layout
(``x y z nx ny nz f_dc_* f_rest_* opacity scale_* rot_*``), 2DGS variants that
store ``scale_2`` differently, and arbitrary extra per-vertex properties.  Only
numpy is required; values are returned *raw* (log scales, logit opacity,
quaternion order ``wxyz``) — conversion happens in
:mod:`gsblender.core.gaussian`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PLY_TYPES = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}
NUMPY_TO_PLY = {
    "i1": "char", "u1": "uchar", "i2": "short", "u2": "ushort",
    "i4": "int", "u4": "uint", "f4": "float", "f8": "double",
}


@dataclass
class PLYData:
    element: str
    count: int
    properties: List[Tuple[str, str]]  # (name, numpy dtype str)
    data: Dict[str, np.ndarray] = field(default_factory=dict)

    def __getitem__(self, key: str) -> np.ndarray:
        return self.data[key]

    def __contains__(self, key: str) -> bool:
        return key in self.data


def _parse_header(raw: bytes) -> Tuple[List[dict], int]:
    end = raw.find(b"end_header")
    if end < 0:
        raise ValueError("not a PLY file: missing end_header")
    line_end = raw.find(b"\n", end + len(b"end_header"))
    if line_end < 0:
        line_end = len(raw)
    else:
        line_end += 1
    header = raw[:line_end].decode("ascii", errors="replace")
    elements: List[dict] = []
    fmt = None
    for line in header.splitlines():
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "format":
            fmt = tok[1]
        elif tok[0] == "element":
            elements.append({"name": tok[1], "count": int(tok[2]), "props": []})
        elif tok[0] == "property":
            if not elements:
                raise ValueError("property before element")
            if tok[1] == "list":
                elements[-1]["props"].append((tok[-1], "list", PLY_TYPES[tok[2]], PLY_TYPES[tok[3]]))
            else:
                elements[-1]["props"].append((tok[-1], PLY_TYPES[tok[1]]))
    if fmt is None:
        raise ValueError("not a PLY file: missing format line")
    return elements, line_end


def read_ply(path: str | Path, elements: Optional[List[str]] = None) -> Dict[str, PLYData]:
    """Read a PLY file and return ``{element_name: PLYData}``."""
    raw = Path(path).read_bytes()
    elements_def, offset = _parse_header(raw)
    fmt_bin = None
    header_text = raw[:offset].decode("ascii", errors="replace")
    for line in header_text.splitlines():
        if line.startswith("format"):
            fmt_bin = line.split()[1]

    out: Dict[str, PLYData] = {}
    buf = memoryview(raw)[offset:]
    if fmt_bin == "binary_little_endian" or fmt_bin == "binary_big_endian":
        endian = "<" if fmt_bin.endswith("little_endian") else ">"
        for el in elements_def:
            name, count, props = el["name"], el["count"], el["props"]
            has_list = any(len(p) == 3 for p in props)
            if has_list:
                # Slow path: variable-size elements (faces).
                if elements and name not in elements:
                    warnings.warn(f"skipping PLY element '{name}' (list properties cannot be skipped)")
                    continue
                # cannot seek with list props; parse sequentially
                pos = 0
                cols = {p[0]: [] for p in props if len(p) == 2}
                lists = {p[0]: [] for p in props if len(p) == 3}
                for _ in range(count):
                    for p in props:
                        if len(p) == 3:
                            _, _, it, iv = p
                            it_size = np.dtype(endian + it).itemsize
                            iv_dt = np.dtype(endian + iv)
                            n = int(np.frombuffer(buf[pos:pos + it_size], dtype=endian + it)[0])
                            pos += it_size
                            lists[p[0]].append(np.frombuffer(buf[pos:pos + n * iv_dt.itemsize], dtype=iv_dt).copy())
                            pos += n * iv_dt.itemsize
                        else:
                            dt = np.dtype(endian + p[1])
                            cols[p[0]].append(np.frombuffer(buf[pos:pos + dt.itemsize], dtype=dt)[0])
                            pos += dt.itemsize
                data = {k: np.asarray(v) for k, v in cols.items()}
                data.update(lists)
                out[name] = PLYData(name, count, [(p[0], p[1]) for p in props if len(p) == 2], data)
                buf = buf[pos:]
                continue
            dtype = np.dtype([(p[0], endian + p[1]) for p in props])
            nbytes = dtype.itemsize * count
            arr = np.frombuffer(buf[:nbytes], dtype=dtype).copy()
            buf = buf[nbytes:]
            if elements and name not in elements:
                continue
            data = {p[0]: np.ascontiguousarray(arr[p[0]]) for p in props}
            out[name] = PLYData(name, count, [(p[0], p[1]) for p in props], data)
        return out

    # ASCII
    body = raw[offset:].decode("ascii", errors="replace").splitlines()
    pos = 0
    for el in elements_def:
        name, count, props = el["name"], el["count"], el["props"]
        lines = body[pos:pos + count]
        pos += count
        if elements and name not in elements:
            continue
        rows = [ln.split() for ln in lines]
        data = {}
        if not any(len(p) == 3 for p in props):
            arr = np.array(rows, dtype=np.float64)
            for i, p in enumerate(props):
                col = arr[:, i]
                data[p[0]] = col.astype(PLY_TYPES[p[1]]) if p[1] in ("i1", "u1", "i2", "u2", "i4", "u4") else col
        out[name] = PLYData(name, count, [(p[0], p[1]) for p in props if len(p) == 2], data)
    return out


def write_ply(
    path: str | Path,
    columns: Dict[str, np.ndarray],
    *,
    binary: bool = True,
    dtypes: Optional[Dict[str, str]] = None,
    comments: Optional[List[str]] = None,
) -> Path:
    """Write a single-element (``vertex``) PLY from a column dict."""
    path = Path(path)
    dtypes = dtypes or {}
    names = list(columns.keys())
    n = len(next(iter(columns.values())))
    lines = ["ply"]
    lines.append("format binary_little_endian 1.0" if binary else "format ascii 1.0")
    for c in comments or []:
        lines.append(f"comment {c}")
    ply_types = {}
    for k in names:
        arr = np.asarray(columns[k])
        ply_types[k] = dtypes.get(k) or NUMPY_TO_PLY.get(arr.dtype.str.lstrip("<>=|"), "float")
    lines.append(f"element vertex {n}")
    for k in names:
        lines.append(f"property {ply_types[k]} {k}")
    lines.append("end_header")
    header = ("\n".join(lines) + "\n").encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    if binary:
        rec = np.empty(n, dtype=[(k, "<" + PLY_TYPES[ply_types[k]]) for k in names])
        for k in names:
            rec[k] = np.asarray(columns[k]).reshape(n)
        with open(path, "wb") as f:
            f.write(header)
            f.write(rec.tobytes())
    else:
        with open(path, "w", encoding="ascii") as f:
            f.write(header.decode("ascii"))
            mat = np.stack([np.asarray(columns[k]).reshape(n) for k in names], axis=1)
            np.savetxt(f, mat, fmt="%.7g")
    return path


def is_gaussian_ply(path: str | Path) -> bool:
    """Cheap check whether a PLY looks like a Gaussian splatting asset."""
    try:
        with open(path, "rb") as f:
            head = f.read(8192)
    except OSError:
        return False
    if not head.startswith(b"ply"):
        return False
    has_dc = b"f_dc_0" in head or b"f_dc_1" in head
    has_scale = b"scale_0" in head
    has_rot = b"rot_0" in head
    return has_dc and has_scale and has_rot


def guess_num_sh_from_props(props) -> int:
    names = set(props)
    k = 0
    while f"f_rest_{k}" in names:
        k += 1
    if k == 0:
        return 0
    per_channel = k // 3
    for deg, need in ((1, 3), (2, 8), (3, 15)):
        if per_channel == need:
            return need
    warnings.warn(f"unusual number of SH rest coefficients ({k}); treating as degree 3")
    return 15


def write_gaussian_ply(path: str | Path, gaussians, **kwargs) -> Path:
    """Convenience: dump a :class:`gsblender.core.gaussian.GaussianObject` to PLY."""
    return write_ply(path, gaussians.to_ply_columns(), **kwargs)
