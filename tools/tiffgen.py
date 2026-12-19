"""Dev-side GeoTIFF / World File / ENVI / PNG writer used by examples, tests and benchmarks.

Not part of the ``rasterpair`` runtime: it may use numpy.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# TIFF field types: code -> (struct char, size)
_T = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 12: ("d", 8), 16: ("Q", 8)}
_DT = {
    "u8": (np.uint8, 1, 8), "u16": (np.uint16, 1, 16), "i16": (np.int16, 2, 16),
    "u32": (np.uint32, 1, 32), "i32": (np.int32, 2, 32), "f32": (np.float32, 3, 32),
    "f64": (np.float64, 3, 64),
}

AREA, POINT = 1, 2


@dataclass
class Geo:
    """GeoTIFF georeferencing, written verbatim (raster-space semantics given by raster_type)."""

    epsg: int | None = 32650
    raster_type: int | None = AREA  # 1 PixelIsArea, 2 PixelIsPoint, None -> key omitted
    origin: tuple[float, float] = (500000.0, 4000000.0)
    pixel: tuple[float, float] = (1.0, 1.0)  # (sx, sy) positive, north-up
    matrix: tuple[float, ...] | None = None  # (a, b, c, d, e, f) -> ModelTransformationTag
    geographic: bool = False
    extra_keys: list[tuple[int, int]] = field(default_factory=list)


def _entry_value(typ: int, values, bo: str) -> bytes:
    ch, _ = _T[typ]
    if typ == 2:
        raw = values if isinstance(values, bytes) else values.encode("ascii")
        return raw + b"\x00"
    return struct.pack(f"{bo}{len(values)}{ch}", *values)


def write_tiff(
    path: str | Path,
    data: np.ndarray,
    *,
    dtype: str = "u8",
    geo: Geo | None = None,
    nodata: float | None = None,
    bigtiff: bool = False,
    byteorder: str = "<",
    compression: int = 1,
    predictor: int = 1,
    tile: int | None = None,
    rows_per_strip: int | None = None,
    ifd_first: bool = False,
) -> Path:
    """Write ``data`` (H, W) or (H, W, B) as a single-IFD (Big)TIFF with GeoTIFF tags."""
    path = Path(path)
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    h, w, b = arr.shape
    npdt, sfmt, bits = _DT[dtype]
    arr = arr.astype(npdt)
    bo = byteorder

    def encode(block: np.ndarray) -> bytes:
        blk = block.astype(npdt)
        if predictor == 2:
            if sfmt == 3:
                raise ValueError("predictor 2 is integer-only")
            d = blk.copy()
            d[:, 1:, :] = blk[:, 1:, :] - blk[:, :-1, :]
            blk = d
        raw = blk.astype(np.dtype(npdt).newbyteorder(bo)).tobytes()
        return zlib.compress(raw, 6) if compression == 8 else raw

    chunks: list[bytes] = []
    if tile:
        ty = (h + tile - 1) // tile
        tx = (w + tile - 1) // tile
        pad = np.zeros((ty * tile, tx * tile, b), dtype=npdt)
        pad[:h, :w] = arr
        for r in range(ty):
            for c in range(tx):
                chunks.append(encode(pad[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile]))
    else:
        rps = rows_per_strip or max(1, min(h, 8192 // max(1, w * b * bits // 8)))
        for r0 in range(0, h, rps):
            chunks.append(encode(arr[r0:r0 + rps]))

    tags: dict[int, tuple[int, object]] = {
        256: (3 if w < 65536 else 4, [w]),
        257: (3 if h < 65536 else 4, [h]),
        258: (3, [bits] * b),
        259: (3, [compression]),
        262: (3, [2 if b == 3 else 1]),
        277: (3, [b]),
        284: (3, [1]),
        339: (3, [sfmt] * b),
    }
    if predictor != 1:
        tags[317] = (3, [predictor])
    if tile:
        tags[322] = (3, [tile])
        tags[323] = (3, [tile])
    else:
        tags[278] = (3 if h < 65536 else 4, [rps])
    if geo is not None:
        if geo.matrix is not None:
            a, bb, c, d, e, f = geo.matrix
            tags[34264] = (12, [a, bb, 0.0, c, d, e, 0.0, f, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        else:
            tags[33550] = (12, [geo.pixel[0], geo.pixel[1], 0.0])
            tags[33922] = (12, [0.0, 0.0, 0.0, geo.origin[0], geo.origin[1], 0.0])
        keys: list[tuple[int, int]] = [(1024, 2 if geo.geographic else 1)]
        if geo.raster_type is not None:
            keys.append((1025, geo.raster_type))
        if geo.epsg is not None:
            keys.append((2048 if geo.geographic else 3072, geo.epsg))
        keys += geo.extra_keys
        keys.sort()
        gk = [1, 1, 0, len(keys)]
        for k, v in keys:
            gk += [k, 0, 1, v]
        tags[34735] = (3, gk)
    if nodata is not None:
        txt = str(int(nodata)) if sfmt != 3 and float(nodata).is_integer() else repr(float(nodata))
        tags[42113] = (2, txt)

    # ---- layout: header | [IFD] | data | out-of-line values | [IFD]
    hdr_len = 16 if bigtiff else 8
    n_entries = len(tags) + 2
    ifd_len = (8 + n_entries * 20 + 8) if bigtiff else (2 + n_entries * 12 + 4)

    body = bytearray()
    base = hdr_len + (ifd_len if ifd_first else 0)
    offsets = []
    for ch in chunks:
        offsets.append(base + len(body))
        body += ch
        if len(body) % 2:
            body += b"\x00"
    counts = [len(c) for c in chunks]
    if bigtiff:
        o_typ, c_typ = 16, 16
    else:
        o_typ, c_typ = 4, 4
    tags[324 if tile else 273] = (o_typ, offsets)
    tags[325 if tile else 279] = (c_typ, counts)

    inline_cap = 8 if bigtiff else 4
    extra = bytearray()
    entries = []
    for tag in sorted(tags):
        typ, vals = tags[tag]
        raw = _entry_value(typ, vals, bo)
        count = len(raw) if typ == 2 else len(vals)
        entries.append((tag, typ, count, raw))
    ool_base = base + len(body)
    final_entries = []
    for tag, typ, count, raw in entries:
        if len(raw) <= inline_cap:
            final_entries.append((tag, typ, count, raw.ljust(inline_cap, b"\x00")))
        else:
            off = ool_base + len(extra)
            extra += raw
            if len(extra) % 2:
                extra += b"\x00"
            final_entries.append((tag, typ, count, struct.pack(bo + ("Q" if bigtiff else "I"), off)))
    ifd_off = hdr_len if ifd_first else ool_base + len(extra)
    ifd = bytearray()
    if bigtiff:
        ifd += struct.pack(bo + "Q", len(final_entries))
        for tag, typ, count, val in final_entries:
            ifd += struct.pack(bo + "HHQ", tag, typ, count) + val
        ifd += struct.pack(bo + "Q", 0)
        header = (b"II" if bo == "<" else b"MM") + struct.pack(bo + "HHHQ", 43, 8, 0, ifd_off)
    else:
        ifd += struct.pack(bo + "H", len(final_entries))
        for tag, typ, count, val in final_entries:
            ifd += struct.pack(bo + "HHI", tag, typ, count) + val
        ifd += struct.pack(bo + "I", 0)
        header = (b"II" if bo == "<" else b"MM") + struct.pack(bo + "HI", 42, ifd_off)
    assert len(ifd) == ifd_len, (len(ifd), ifd_len)
    out = header + (bytes(ifd) if ifd_first else b"") + bytes(body) + bytes(extra)
    if not ifd_first:
        out += bytes(ifd)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    return path


def write_world(path: str | Path, a: float, d: float, b: float, e: float, c: float, f: float) -> Path:
    """World file: A D B E C F, (C, F) = centre of the upper-left pixel."""
    path = Path(path)
    path.write_text("\n".join(repr(float(v)) for v in (a, d, b, e, c, f)) + "\n", encoding="ascii")
    return path


def write_png(path: str | Path, data: np.ndarray) -> Path:
    """Minimal 8-bit grey/RGB PNG writer (filter 0)."""
    arr = np.asarray(data, dtype=np.uint8)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    h, w, b = arr.shape
    color = {1: 0, 3: 2}[b]
    raw = b"".join(b"\x00" + arr[r].tobytes() for r in range(h))

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return path


def write_envi(
    path_img: str | Path,
    data: np.ndarray,
    *,
    dtype: str = "u8",
    ulx: float = 500000.0,
    uly: float = 4000000.0,
    px: float = 1.0,
    py: float = 1.0,
    ref: tuple[float, float] = (1.0, 1.0),
    zone: int = 50,
    north: bool = True,
    nodata: float | None = None,
) -> Path:
    """Write a BSQ ENVI raster plus ``.hdr`` with ``map info`` (UTM / WGS-84)."""
    envi_code = {"u8": 1, "i16": 2, "f32": 4, "u16": 12}[dtype]
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr[None]
    else:
        arr = np.moveaxis(arr, 2, 0)
    bands, h, w = arr.shape
    npdt = _DT[dtype][0]
    path_img = Path(path_img)
    path_img.parent.mkdir(parents=True, exist_ok=True)
    path_img.write_bytes(arr.astype(np.dtype(npdt).newbyteorder("<")).tobytes())
    hdr = [
        "ENVI",
        f"samples = {w}",
        f"lines = {h}",
        f"bands = {bands}",
        "header offset = 0",
        "file type = ENVI Standard",
        f"data type = {envi_code}",
        "interleave = bsq",
        "byte order = 0",
        f"map info = {{UTM, {ref[0]!r}, {ref[1]!r}, {ulx!r}, {uly!r}, {px!r}, {py!r}, {zone:d}, "
        f"{'North' if north else 'South'}, WGS-84, units=Meters}}",
    ]
    if nodata is not None:
        hdr.append(f"data ignore value = {nodata}")
    hp = path_img.with_suffix(".hdr")
    hp.write_text("\n".join(hdr) + "\n", encoding="ascii")
    return hp
