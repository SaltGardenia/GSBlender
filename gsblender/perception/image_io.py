"""Image artefacts and colour handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def tonemap_reinhard(x: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    return x / (1.0 + x)


def to_uint8(img: np.ndarray, gamma: bool = True) -> np.ndarray:
    x = np.asarray(img, dtype=np.float64)
    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]
    if gamma:
        x = linear_to_srgb(x)
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def normalize_colormap(x: np.ndarray) -> np.ndarray:
    """Map a scalar map to [0,1] using robust (2 %, 98 %) percentiles."""
    x = np.asarray(x, dtype=np.float64)
    lo, hi = np.percentile(x, [2, 98])
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


class ImageIO:
    """Read / write images without requiring any optional dependency.

    EXR (float, HDR) is written with a small built-in uncompressed writer;
    PNG is written through Pillow when installed, otherwise through a built-in
    PNG encoder.
    """

    @staticmethod
    def save(path: str | Path, img: np.ndarray, *, kind: str = "rgb", metadata: Optional[Dict[str, Any]] = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        img = np.asarray(img)
        if path.suffix.lower() == ".exr":
            write_exr(path, img)
        elif path.suffix.lower() in (".png", ".jpg", ".jpeg"):
            save_png(path, to_uint8(img) if img.dtype != np.uint8 else img, metadata)
        elif path.suffix.lower() == ".npy":
            np.save(path, img)
        else:
            write_exr(path.with_suffix(".exr"), img)
            return path.with_suffix(".exr")
        return path

    @staticmethod
    def load(path: str | Path) -> np.ndarray:
        path = Path(path)
        suf = path.suffix.lower()
        if suf == ".npy":
            return np.load(path)
        if suf in (".png", ".jpg", ".jpeg"):
            try:
                from PIL import Image  # type: ignore

                return np.asarray(Image.open(path)).astype(np.float64) / 255.0
            except ImportError:  # pragma: no cover
                return read_png(path).astype(np.float64) / 255.0
        if suf == ".exr":
            return read_exr(path)
        raise ValueError(f"unsupported image format {suf}")


def save_png(path: Path, img8: np.ndarray, metadata: Optional[Dict[str, Any]] = None) -> None:
    try:
        from PIL import Image, PngImagePlugin  # type: ignore

        im = Image.fromarray(img8)
        if metadata:
            info = PngImagePlugin.PngInfo()
            for k, v in metadata.items():
                info.add_text(str(k), str(v))
            im.save(path, pnginfo=info)
        else:
            im.save(path)
        return
    except ImportError:
        pass
    # minimal built-in PNG encoder (RGB / RGBA / gray, no interlace)
    import struct
    import zlib

    a = np.ascontiguousarray(img8)
    if a.ndim == 2:
        color_type, raw = 0, a
    elif a.shape[2] == 4:
        color_type, raw = 6, a
    else:
        color_type, raw = 2, a[:, :, :3]
    h, w = raw.shape[:2]
    rows = b"".join(b"\x00" + raw[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(rows, 6))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


PNG_SIGNATURE = bytes([137, 80, 78, 71, 13, 10, 26, 10])
def read_png(path: Path) -> np.ndarray:
    """Minimal PNG decoder (8-bit, non-interlaced, any colour type) - stdlib only."""
    import struct
    import zlib

    raw = Path(path).read_bytes()
    if raw[:8] != PNG_SIGNATURE:
        raise ValueError("not a PNG file")
    pos = 8
    idat = b""
    width = height = 0
    bit_depth = color_type = interlace = 0
    while pos < len(raw):
        (length,) = struct.unpack(">I", raw[pos:pos + 4])
        tag = raw[pos + 4:pos + 8]
        data = raw[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", data)
        elif tag == b"IDAT":
            idat += data
        elif tag == b"IEND":
            break
    if bit_depth != 8 or interlace != 0:
        raise ValueError("only 8-bit non-interlaced PNG is supported without Pillow")
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    stride = width * channels
    buf = zlib.decompress(idat)
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    p = 0
    for y in range(height):
        filt = buf[p]
        line = np.frombuffer(buf[p + 1:p + 1 + stride], dtype=np.uint8).astype(np.int32)
        p += 1 + stride
        if filt == 0:
            cur = line
        elif filt == 1:
            cur = np.zeros(stride, dtype=np.int32)
            for i in range(stride):
                left = cur[i - channels] if i >= channels else 0
                cur[i] = (line[i] + left) & 0xFF
        elif filt == 2:
            cur = (line + prev.astype(np.int32)) & 0xFF
        elif filt == 3:
            cur = np.zeros(stride, dtype=np.int32)
            for i in range(stride):
                left = cur[i - channels] if i >= channels else 0
                cur[i] = (line[i] + ((left + int(prev[i])) // 2)) & 0xFF
        elif filt == 4:
            cur = np.zeros(stride, dtype=np.int32)
            for i in range(stride):
                a = cur[i - channels] if i >= channels else 0
                b = int(prev[i])
                c = int(prev[i - channels]) if i >= channels else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (line[i] + pr) & 0xFF
        else:
            raise ValueError(f"unknown PNG filter {filt}")
        out[y] = cur.astype(np.uint8)
        prev = out[y]
    return out.reshape(height, width, channels) if channels > 1 else out.reshape(height, width)


# --------------------------------------------------------------------- EXR
def write_exr(path: Path, img: np.ndarray, compression_level: int = 2) -> None:
    """Write a ZIP-compressed float32 scanline EXR (RGB, 1 channel if 2-D)."""
    import struct
    import zlib

    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    h, w, ch = a.shape
    if ch > 4:
        raise ValueError("EXR writer supports up to 4 channels")
    names = ["R", "G", "B", "A"][:ch] if ch >= 3 else (["Y"] if ch == 1 else ["R", "A"])
    header = bytearray(b"\x76\x2f\x31\x01")  # magic 20000630, version 2

    def attr(name: str, typ: str, data: bytes):
        header.extend(name.encode() + b"\x00")
        header.extend(typ.encode() + b"\x00")
        header.extend(struct.pack("<I", len(data)))
        header.extend(data)

    attr("channels", "chlist", b"".join(
        n.encode() + b"\x00" + struct.pack("<iB3xii", 1, 0, 1, 1) for n in names
    ) + b"\x00")
    attr("compression", "compression", bytes([3]))  # ZIP (16 lines)
    attr("dataWindow", "box2i", struct.pack("<iiii", 0, 0, w - 1, h - 1))
    attr("displayWindow", "box2i", struct.pack("<iiii", 0, 0, w - 1, h - 1))
    attr("lineOrder", "lineOrder", bytes([0]))
    attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
    attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
    attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
    header.extend(b"\x00")
    blocks = []
    for y0 in range(0, h, 16):
        y1 = min(h, y0 + 16)
        rows = []
        for name_i, n in enumerate(names):
            for y in range(y0, y1):
                rows.append(a[y, :, name_i].astype("<f4").tobytes())
        raw = b"".join(rows)
        # predictor
        b = np.frombuffer(raw, dtype=np.uint8).astype(np.int32)
        b = (b[1:] - b[:-1] + 256 + 128) % 256
        filtered = np.concatenate([[np.frombuffer(raw, dtype=np.uint8)[0]], b]).astype(np.uint8)
        comp = zlib.compress(filtered.tobytes(), 6)
        blocks.append(struct.pack("<ii", y0, len(comp)) + struct.pack("<I", zlib.crc32(comp) & 0xFFFFFFFF) + comp)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(bytes(header))
        f.write(b"\x00" * (8 - (len(header) % 8)) if len(header) % 8 else b"")
        for blk in blocks:
            f.write(blk)


def read_exr(path: Path) -> np.ndarray:
    """Decode float EXRs written by :func:`write_exr` (uncompressed / ZIP)."""
    import struct
    import zlib

    raw = Path(path).read_bytes()
    if struct.unpack("<i", raw[:4])[0] != 20000630:
        raise ValueError("not an EXR file")
    pos = 8
    attrs: Dict[str, tuple] = {}
    while True:
        end = raw.index(b"\x00", pos)
        name = raw[pos:end].decode()
        pos = end + 1
        if name == "":
            break
        e2 = raw.index(b"\x00", pos)
        typ = raw[pos:e2].decode()
        pos = e2 + 1
        size = struct.unpack("<I", raw[pos:pos + 4])[0]
        pos += 4
        attrs[name] = (typ, raw[pos:pos + size])
        pos += size
    dw = struct.unpack("<iiii", attrs["dataWindow"][1])
    w, h = dw[2] - dw[0] + 1, dw[3] - dw[1] + 1
    chdata = attrs["channels"][1]
    names, i = [], 0
    while chdata[i] != 0:
        e = chdata.index(b"\x00", i)
        names.append(chdata[i:e].decode())
        i = e + 1 + 16
    comp = attrs["compression"][1][0]
    ch = len(names)
    out = np.zeros((h, w, ch), dtype=np.float32)
    if comp == 0:  # NO_COMPRESSION
        body = raw[pos:]
        step = w * 4
        for ci in range(ch):
            plane = np.frombuffer(body[ci * step * h:(ci + 1) * step * h], dtype="<f4")
            out[:, :, ci] = plane.reshape(h, w)
        return out[:, :, 0] if ch == 1 else out
    # ZIP / ZIPS blocks (16 scanlines)
    p = pos
    y = 0
    while y < h:
        y0, n = struct.unpack("<ii", raw[p:p + 8])
        p += 8 + 4
        comp_data = raw[p:p + n]
        p += n
        if comp == 3:
            data = zlib.decompress(comp_data)
            vals = np.frombuffer(data, dtype=np.uint8).astype(np.int32)
            # inverse predictor
            acc = np.cumsum((vals.astype(np.int32) - 128) % 256 - 128) % 256
            data = acc.astype(np.uint8).tobytes()
        else:
            data = zlib.decompress(comp_data)
        nrows = min(16, h - y0)
        arr = np.frombuffer(data, dtype="<f4")
        arr = arr.reshape(ch, nrows, w)
        out[y0:y0 + nrows, :, :] = arr.transpose(1, 2, 0)
        y = y0 + nrows
    return out[:, :, 0] if ch == 1 else out
