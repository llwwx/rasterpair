"""Streaming georeferencing reader: Classic TIFF / BigTIFF (II, MM), GeoTIFF keys, world files, ENVI, PNG, JPEG.

Only the header, the IFD and the requested tag arrays are read; pixel chunks are read one at a time
when a NoData mask or edge preview is requested. All affines are normalised to corner anchoring
(PixelIsArea): ``X = a*i + b*j + c, Y = d*i + e*j + f`` with (i, j) = (column, row) at pixel corners.
"""

from __future__ import annotations

import math
import re
import struct
import sys
import zlib
from array import array
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path
from typing import NamedTuple

AREA, POINT = "area", "point"
RASTER_EXT = {".tif", ".tiff", ".gtif", ".png", ".jpg", ".jpeg", ".hdr"}
WORLD_EXT = {".tif": ".tfw", ".tiff": ".tfw", ".jpg": ".jgw", ".jpeg": ".jgw", ".png": ".pgw"}
# (bits, SampleFormat) -> array typecode; ENVI data type -> (bits, SampleFormat)
TYPECODE = {
    (8, 1): "B",
    (8, 2): "b",
    (16, 1): "H",
    (16, 2): "h",
    (32, 1): "I",
    (32, 2): "i",
    (32, 3): "f",
    (64, 3): "d",
    (64, 1): "Q",
    (64, 2): "q",
}
ENVI_TYPE = {1: (8, 1), 2: (16, 2), 3: (32, 2), 4: (32, 3), 5: (64, 3), 12: (16, 1), 13: (32, 1)}
TIFF_TYPE = {
    1: "B",
    2: "s",
    3: "H",
    4: "I",
    5: "II",
    6: "b",
    7: "B",
    8: "h",
    9: "i",
    10: "ii",
    11: "f",
    12: "d",
    13: "I",
    16: "Q",
    17: "q",
    18: "Q",
}
META_TAGS = (256, 257, 258, 259, 277, 278, 284, 317, 322, 323, 339, 33550, 33922, 34264, 34735, 34736, 34737, 42113)
assert all(array(c).itemsize * 8 == b for (b, _), c in TYPECODE.items())


class TiffError(ValueError):
    pass


class Affine(NamedTuple):
    a: float
    b: float
    c: float
    d: float
    e: float
    f: float

    def apply(self, i: float, j: float) -> tuple[float, float]:
        return (self.a * i + self.b * j + self.c, self.d * i + self.e * j + self.f)

    def __mul__(self, o: Affine) -> Affine:  # (self * o)(p) == self(o(p))
        a, b, c, d, e, f = self
        return Affine(
            a * o.a + b * o.d,
            a * o.b + b * o.e,
            a * o.c + b * o.f + c,
            d * o.a + e * o.d,
            d * o.b + e * o.e,
            d * o.c + e * o.f + f,
        )

    @property
    def determinant(self) -> float:
        return self.a * self.e - self.b * self.d

    def inverse(self) -> Affine:
        det = self.determinant
        if det == 0 or not math.isfinite(det):
            raise ZeroDivisionError("singular affine transform")
        ia, ib, id_, ie = self.e / det, -self.b / det, -self.d / det, self.a / det
        return Affine(ia, ib, -(ia * self.c + ib * self.f), id_, ie, -(id_ * self.c + ie * self.f))

    def mapping_from(self, other: Affine) -> Affine:
        """Map other's pixels to self's, subtracting origins in map space first.

        Equivalent to self.inverse() * other, without cancellation between
        large projected-coordinate origins (e.g. UTM northings in millions).
        """
        linear_inv = Affine(self.a, self.b, 0, self.d, self.e, 0).inverse()
        return linear_inv * Affine(other.a, other.b, other.c - self.c, other.d, other.e, other.f - self.f)

    @property
    def pixel_size(self) -> tuple[float, float]:
        return (math.hypot(self.a, self.d), math.hypot(self.b, self.e))

    def as_tuple(self) -> tuple[float, ...]:
        return tuple(self)


HALF = Affine(1.0, 0.0, -0.5, 0.0, 1.0, -0.5)  # centre-anchored raster space -> corner-anchored


@dataclass
class GeoRaster:
    path: str
    fmt: str
    width: int
    height: int
    bands: int
    dtype: str
    crs: int | None
    raster_type: str | None
    raw_affine: Affine | None
    affine: Affine | None
    nodata: float | None
    georef_source: str
    notes: list[str] = field(default_factory=list)
    header_bytes: int = 0
    layout: dict = field(default_factory=dict, repr=False)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)


class _File:
    """Bounded random-access reads with a byte counter."""

    def __init__(self, path):
        self.fh = open(path, "rb")
        self.size = self.fh.seek(0, 2)
        self.read_bytes = 0

    def at(self, off: int, n: int, what: str = "read") -> bytes:
        if off < 0 or off + n > self.size:
            raise TiffError(f"{what} outside file")
        self.fh.seek(off)
        self.read_bytes += n
        return self.fh.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.fh.close()


def normalize(raw: Affine | None, raster_type: str | None) -> Affine | None:
    return None if raw is None else (raw * HALF if raster_type == POINT else raw)


def world_file_for(path: Path) -> Path | None:
    ext = path.suffix.lower()
    cands = [path.with_suffix(WORLD_EXT[ext])] if ext in WORLD_EXT else []
    cands += ([path.with_suffix(ext[:2] + ext[-1] + "w")] if len(ext) == 4 else []) + [path.with_suffix(".wld")]
    for c in cands:
        for cc in (c, c.with_suffix(c.suffix.upper())):
            if cc.exists():
                return cc
    return None


def read_world(path: Path) -> Affine:
    """World file lines A D B E C F; (C, F) is the centre of the upper-left pixel (raw, centre-anchored)."""
    v = [float(x) for x in path.read_text(encoding="latin-1").split()]
    if len(v) != 6 or not all(map(math.isfinite, v)):
        raise ValueError("world file must contain exactly 6 finite numbers")
    return Affine(v[0], v[2], v[4], v[1], v[3], v[5])


# ------------------------------------------------------------------------------------------- TIFF
def _tiff_ifd(f: _File) -> tuple[str, bool, dict[int, tuple[int, int, int | bytes]]]:
    head = f.at(0, 8, "header") if f.size >= 8 else b""
    if len(head) < 8:
        raise TiffError("file too short for a TIFF header")
    bo = {b"II": "<", b"MM": ">"}.get(head[:2])
    if bo is None:
        raise TiffError("not a TIFF (bad byte-order mark)")
    version = struct.unpack(bo + "H", head[2:4])[0]
    if version not in (42, 43):
        raise TiffError(f"unknown TIFF version {version}")
    big = version == 43
    if big:
        if f.size < 16:
            raise TiffError("truncated BigTIFF header")
        bytesize, _, ifd = struct.unpack(bo + "HHQ", head[4:8] + f.at(8, 8))
        if bytesize != 8:
            raise TiffError("unsupported BigTIFF offset size")
    else:
        ifd = struct.unpack(bo + "I", head[4:8])[0]
    if ifd <= 0 or ifd >= f.size:
        raise TiffError("IFD offset outside file")
    cfmt, efmt, esize, inline = ("Q", "HHQ", 20, 8) if big else ("H", "HHI", 12, 4)
    csize = struct.calcsize(cfmt)
    n = struct.unpack(bo + cfmt, f.at(ifd, csize, "truncated IFD"))[0]
    if ifd + csize + n * esize > f.size:
        raise TiffError("truncated IFD")
    raw = f.at(ifd + csize, n * esize)
    entries = {}
    for k in range(n):
        e = raw[k * esize : (k + 1) * esize]
        tag, typ, count = struct.unpack(bo + efmt, e[: esize - inline])
        if typ not in TIFF_TYPE:
            continue
        size = struct.calcsize(TIFF_TYPE[typ]) * count
        val = (
            e[esize - inline : esize - inline + size]
            if size <= inline
            else struct.unpack(bo + ("Q" if big else "I"), e[esize - inline :])[0]
        )
        if not isinstance(val, bytes) and val + size > f.size:
            raise TiffError(f"tag {tag} points outside file")
        entries[tag] = (typ, count, val)
    return bo, big, entries


def _tag(f: _File, bo: str, entries: dict, tag: int, default=None) -> list | None:
    if tag not in entries:
        return default
    typ, count, val = entries[tag]
    if not count:
        raise TiffError(f"empty TIFF tag {tag}")
    ch = TIFF_TYPE[typ]
    buf = val if isinstance(val, bytes) else f.at(val, struct.calcsize(ch) * count)
    if typ == 2:
        return [buf[:count].split(b"\x00", 1)[0].decode("latin-1")]
    vals = list(struct.unpack(f"{bo}{count * len(ch)}{ch[0]}", buf))
    if len(ch) == 2:  # RATIONAL / SRATIONAL
        return [vals[k] / vals[k + 1] if vals[k + 1] else 0.0 for k in range(0, len(vals), 2)]
    return vals


def _geokeys(t: dict[int, list]) -> dict[int, object]:
    d = t.get(34735)
    if not d or len(d) < 4:
        return {}
    doubles, ascii_ = t.get(34736) or [], (t.get(34737) or [""])[0]
    if not all(isinstance(x, int) and x >= 0 for x in d) or not isinstance(ascii_, str):
        raise TiffError("invalid GeoKey directory")
    out: dict[int, object] = {}
    for k in range(d[3]):
        base = 4 + 4 * k
        if base + 3 >= len(d):
            break
        key, loc, count, val = d[base : base + 4]
        if loc == 0:
            out[key] = val
        elif loc == 34736:
            out[key] = doubles[val : val + count] if count > 1 else (doubles[val] if val < len(doubles) else None)
        elif loc == 34737:
            out[key] = ascii_[val : val + count].rstrip("|")
        elif loc == 34735:
            out[key] = d[val : val + count]
    return out


def _open_tiff(p: Path) -> GeoRaster:
    with _File(p) as f:
        bo, big, entries = _tiff_ifd(f)
        t = {tag: _tag(f, bo, entries, tag) for tag in META_TAGS if tag in entries}
        header_bytes = f.read_bytes
    if 256 not in t or 257 not in t:
        raise TiffError("missing ImageWidth/ImageLength")

    def first(tag, dflt):
        value = t.get(tag, [dflt])[0]
        if not isinstance(value, int):
            raise TiffError(f"TIFF tag {tag} must be an integer")
        return value

    w, h, spp, bits, sfmt = first(256, 0), first(257, 0), first(277, 1), first(258, 1), first(339, 1)
    if min(w, h, spp, bits) < 1:
        raise TiffError("TIFF dimensions, samples and bits must be positive")
    notes: list[str] = []
    raw = None
    tp, scale, mt = t.get(33922), t.get(33550), t.get(34264)
    if any(not isinstance(x, (int, float)) or not math.isfinite(x) for values in (tp, scale, mt) for x in values or ()):
        raise TiffError("invalid GeoTIFF coordinates")
    if mt and len(mt) >= 16:
        raw = Affine(mt[0], mt[1], mt[3], mt[4], mt[5], mt[7])
    elif tp and scale:
        if len(tp) < 6 or len(scale) < 2:
            raise TiffError("incomplete GeoTIFF tiepoint or pixel scale")
        if len(tp) > 6:
            notes.append("multiple tiepoints (GCPs): first tiepoint used")
        i0, j0, _, x0, y0, _ = tp[:6]
        raw = Affine(scale[0], 0.0, x0 - i0 * scale[0], 0.0, -scale[1], y0 + j0 * scale[1])
    elif tp and len(tp) >= 6:
        notes.append("tiepoints without ModelPixelScale: no affine")
    keys = _geokeys(t)
    rtc = keys.get(1025)
    rt = {1: AREA, 2: POINT}.get(rtc) if isinstance(rtc, (int, float)) else None
    if rt is None:
        rt = AREA if raw is not None else None
        if raw is not None:
            notes.append("GTRasterTypeGeoKey absent: PixelIsArea assumed")
    source = "geotiff" if raw is not None else "none"
    wf = world_file_for(p)
    if wf is not None:
        w_raw = read_world(wf)
        if raw is None:
            raw, rt, source = w_raw, POINT, "worldfile"
        elif any(
            abs(x - y) > 1e-9 * max(1.0, abs(x), abs(y)) for x, y in zip(normalize(raw, rt), normalize(w_raw, POINT))
        ):
            notes.append("world file disagrees with internal GeoTIFF tags (internal tags used)")
    nodata = None
    if 42113 in t:
        try:
            nodata = float(t[42113][0])
        except ValueError:
            pass
    crs = next((v for v in (keys.get(3072), keys.get(2048)) if isinstance(v, int) and 0 < v < 32767), None)
    tiled = 324 in entries
    tile = first(322, 0), first(323, 0)
    rps = first(278, h)
    if (tiled and min(tile) < 1) or (not tiled and rps < 1):
        raise TiffError("invalid tile size or rows per strip")
    layout = {
        "kind": "tiff",
        "bo": bo,
        "entries": entries,
        "spp": spp,
        "bits": bits,
        "sfmt": sfmt,
        "compression": first(259, 1),
        "predictor": first(317, 1),
        "planar": first(284, 1),
        "tiled": tiled,
        "tile": tile,
        "rps": rps,
    }
    return GeoRaster(
        str(p),
        "bigtiff" if big else "tiff",
        w,
        h,
        spp,
        f"{ {1: 'u', 2: 'i', 3: 'f'}.get(sfmt, 'u') }{bits}",
        crs,
        rt,
        raw,
        normalize(raw, rt),
        nodata,
        source,
        notes,
        header_bytes,
        layout,
    )


# ------------------------------------------------------------------------------------------- others
def _png_jpeg(p: Path) -> tuple[int, int, int, int]:
    with _File(p) as f:
        if p.suffix.lower() == ".png":
            head = f.at(0, min(33, f.size))
            if len(head) < 26 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
                raise ValueError("not a PNG")
            w, h, depth, color = struct.unpack(">IIBB", head[16:26])
            return w, h, {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color, 1), depth
        if f.at(0, min(2, f.size)) != b"\xff\xd8":
            raise ValueError("not a JPEG")
        pos = 2
        while pos + 4 <= f.size:
            m = f.at(pos, 4)
            if m[0] != 0xFF:
                pos += 1
                continue
            if m[1] in (0xD8, 0x01) or 0xD0 <= m[1] <= 0xD7:
                pos += 2
                continue
            if m[1] in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                depth, h, w, nc = struct.unpack(">BHHB", f.at(pos + 4, 6))
                return w, h, nc, depth
            pos += 2 + struct.unpack(">H", m[2:])[0]
    raise ValueError("no SOF marker in JPEG")


def envi_affine(mi: list[str]) -> tuple[Affine, int | None]:
    """ENVI ``map info``: 1-based file coordinates, (1, 1) = upper-left corner of the first pixel."""
    proj = mi[0].strip().lower()
    rx, ry, ex, ny, px, py = (float(x) for x in mi[1:7])
    rot = next((float(x.split("=", 1)[1]) for x in mi[7:] if x.strip().lower().startswith("rotation=")), 0.0)
    if not all(map(math.isfinite, (rx, ry, ex, ny, px, py, rot))):
        raise ValueError("non-finite ENVI map info")
    epsg = None
    if proj == "utm" and len(mi) >= 9:
        datum = mi[9].strip().lower().replace(" ", "") if len(mi) > 9 else "wgs-84"
        if datum in ("wgs-84", "wgs84"):
            zone = float(mi[7])
            if not math.isfinite(zone):
                raise ValueError("non-finite ENVI UTM zone")
            epsg = (32600 if mi[8].strip().lower().startswith("n") else 32700) + int(zone)
    elif proj.startswith("geographic"):
        epsg = 4326
    ct, st = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    a, b, d, e = px * ct, py * st, px * st, -py * ct
    i0, j0 = rx - 1.0, ry - 1.0
    return Affine(a, b, ex - (a * i0 + b * j0), d, e, ny - (d * i0 + e * j0)), epsg


def _open_envi(p: Path) -> GeoRaster:
    text = p.read_text(encoding="latin-1")
    if not text.lstrip().upper().startswith("ENVI"):
        raise ValueError("not an ENVI header")
    fld = {
        m.group(1).strip().lower(): m.group(2).strip()
        for m in re.finditer(r"^\s*([A-Za-z][^=\n]*?)\s*=\s*(\{[^}]*\}|[^\n]*)", text, re.M)
    }
    for key in ("samples", "lines", "bands"):
        value = fld.get(key, "1" if key == "bands" else "")
        if not re.fullmatch(r"\+?[0-9]+", value) or not 1 <= int(value) < 2**53:
            raise ValueError(f"ENVI {key} must be a positive safe integer")
    raw, crs = (
        envi_affine([x.strip() for x in fld["map info"].strip("{}").split(",")])
        if fld.get("map info")
        else (None, None)
    )
    bits, sfmt = ENVI_TYPE.get(int(fld.get("data type", "1")), (8, 1))
    data = next(
        (
            c
            for c in (p.with_suffix(""), *(p.with_suffix(x) for x in (".img", ".dat", ".bsq", ".raw")))
            if c != p and c.exists()
        ),
        None,
    )
    nod = fld.get("data ignore value")
    layout = {
        "kind": "envi",
        "bo": ">" if fld.get("byte order", "0").strip() == "1" else "<",
        "bits": bits,
        "sfmt": sfmt,
        "interleave": fld.get("interleave", "bsq").lower(),
        "offset": int(fld.get("header offset", "0")),
        "data": data,
    }
    return GeoRaster(
        str(p),
        "envi",
        int(fld["samples"]),
        int(fld["lines"]),
        int(fld.get("bands", "1")),
        f"{ {1: 'u', 2: 'i', 3: 'f'}[sfmt] }{bits}",
        crs,
        AREA if raw else None,
        raw,
        raw,
        float(nod) if nod else None,
        "envi" if raw else "none",
        header_bytes=len(text),
        layout=layout,
    )


def open_raster(path: str | Path) -> GeoRaster:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".hdr":
        return _open_envi(p)
    if ext in (".png", ".jpg", ".jpeg"):
        w, h, b, depth = _png_jpeg(p)
        if min(w, h, b, depth) < 1:
            raise ValueError("image dimensions, bands and depth must be positive")
        wf = world_file_for(p)
        raw = read_world(wf) if wf is not None else None
        return GeoRaster(
            str(p),
            ext[1:],
            w,
            h,
            b,
            f"u{depth}",
            None,
            POINT if raw else None,
            raw,
            normalize(raw, POINT),
            None,
            "worldfile" if raw else "none",
        )
    return _open_tiff(p)


# ------------------------------------------------------------------------------------------- pixels
def _undo_predictor(row: array, spp: int, bits: int) -> array:
    """Horizontal differencing (Predictor=2) undone per sample channel.

    Running sums are taken in C (itertools.accumulate) into int64 and the low ``bits`` of each sum are
    copied back, which is the required modulo-2**bits wrap for unsigned and two's-complement samples.
    """
    if bits > 32:
        mask, full = (1 << bits) - 1, 1 << bits
        out = array(row.typecode, row)
        for k in range(spp, len(out)):
            v = (out[k] + out[k - spp]) & mask
            out[k] = v - full if row.typecode.islower() and v >= full >> 1 else v
        return out
    size, out = bits // 8, bytearray(len(row) * (bits // 8))
    lo = 0 if sys.byteorder == "little" else 8 - size
    for s in range(spp):
        acc = array("q", accumulate(row[s::spp])).tobytes()
        for k in range(size):
            out[s * size + k :: spp * size] = acc[lo + k :: 8]
    return array(row.typecode, bytes(out))


def _rows(r: GeoRaster, plane: int = 0):
    """Yield native-endian ``array`` rows: all samples (pixel-interleaved) or one plane."""
    L = r.layout
    code = TYPECODE.get((L["bits"], L["sfmt"]))
    if code is None:
        raise TiffError(f"unsupported sample type bits={L['bits']} format={L['sfmt']}")
    size = L["bits"] // 8
    swap = (L["bo"] == ">") != (sys.byteorder == "big")
    w, h = r.width, r.height
    if L["kind"] == "envi":
        nb, il, off = r.bands, L["interleave"], L["offset"]
        with _File(L["data"]) as f:
            for y in range(h):
                if il == "bip":
                    buf = f.at(off + y * w * nb * size, w * nb * size)
                else:
                    k = (plane * h + y) if il == "bsq" else (y * nb + plane)
                    buf = f.at(off + k * w * size, w * size)
                row = array(code, buf)
                if swap:
                    row.byteswap()
                yield row
        return
    spp = L["spp"] if L["planar"] == 1 else 1
    with _File(r.path) as f:
        tag = (324, 325) if L["tiled"] else (273, 279)
        offs, cnts = (_tag(f, L["bo"], L["entries"], t, []) for t in tag)

        def chunk(k):
            if k >= len(offs) or k >= len(cnts):
                raise TiffError("missing strip/tile offsets")
            raw = f.at(int(offs[k]), int(cnts[k]), "pixel chunk")
            if L["compression"] in (8, 32946):
                raw = zlib.decompress(raw)
            elif L["compression"] != 1:
                raise TiffError(f"unsupported compression {L['compression']}")
            return raw

        def finish(buf, width):
            if len(buf) < width * spp * size:
                raise TiffError("truncated pixel chunk")
            row = array(code, buf[: width * spp * size])
            if swap:
                row.byteswap()
            return _undo_predictor(row, spp, L["bits"]) if L["predictor"] == 2 else row

        if L["tiled"]:
            tw, th = L["tile"]
            tx, ty = -(-w // tw), -(-h // th)
            first = plane * tx * ty if L["planar"] == 2 else 0
            stride = tw * spp * size
            for trow in range(ty):
                tiles = [chunk(first + trow * tx + c) for c in range(tx)]
                for rr in range(min(th, h - trow * th)):
                    parts = [finish(t[rr * stride : (rr + 1) * stride], tw) for t in tiles]
                    row = array(code)
                    for part in parts:
                        row.extend(part)
                    yield row[: w * spp]
        else:
            rps = L["rps"]
            ns = -(-h // rps)
            first = plane * ns if L["planar"] == 2 else 0
            stride = w * spp * size
            for s in range(ns):
                data = chunk(first + s)
                for rr in range(min(rps, h - s * rps)):
                    yield finish(data[rr * stride : (rr + 1) * stride], w)


def read_band(r: GeoRaster, band: int = 0) -> list[array] | None:
    """Rows of one band (sample values), streamed chunk by chunk."""
    if r.layout.get("kind") not in ("tiff", "envi") or (r.layout["kind"] == "envi" and r.layout["data"] is None):
        return None
    L = r.layout
    if L["kind"] == "envi" and L["interleave"] == "bip":
        return [row[band :: r.bands] for row in _rows(r)]
    if L["kind"] == "envi" or L["planar"] == 2:
        return list(_rows(r, band))
    return [row[band :: r.bands] for row in _rows(r)]


def _nodata_patterns(code: str, bo_native: str, nodata: float) -> list[bytes] | None:
    """All byte encodings of samples numerically equal to ``nodata`` (None = needs numeric scan)."""
    if math.isnan(nodata):
        return None
    try:
        if code in "fd":
            enc = {struct.pack(bo_native + code, nodata)}
            if struct.unpack(bo_native + code, next(iter(enc)))[0] != nodata:
                return []
            return sorted(enc | ({struct.pack(bo_native + code, -0.0)} if nodata == 0 else set()))
        return [struct.pack(bo_native + code, int(nodata))] if nodata == int(nodata) else []
    except (struct.error, OverflowError):
        return []


def valid_spans(r: GeoRaster) -> list[tuple[int, int] | None]:
    """Per row: (first, last) column whose pixel is not NoData in every band, else None."""
    if (
        r.nodata is None
        or r.layout.get("kind") not in ("tiff", "envi")
        or (r.layout["kind"] == "envi" and r.layout["data"] is None)
    ):
        return [(0, r.width - 1)] * r.height
    L = r.layout
    code = TYPECODE.get((L["bits"], L["sfmt"]))
    if code is None:
        raise TiffError(f"unsupported sample type bits={L['bits']} format={L['sfmt']}")
    pats = _nodata_patterns(code, "=", r.nodata)
    if pats == []:
        return [(0, r.width - 1)] * r.height
    w, size = r.width, L["bits"] // 8
    interleaved = (L["kind"] == "tiff" and L["planar"] == 1) or (L["kind"] == "envi" and L["interleave"] == "bip")
    groups = 1 if interleaved else r.bands
    per_pix = r.bands if interleaved else 1
    if pats is None:  # NaN NoData: numeric scan

        def scan(row):
            ok = [any(v == v for v in row[x * per_pix : (x + 1) * per_pix]) for x in range(w)]
            return (ok.index(True), w - 1 - ok[::-1].index(True)) if True in ok else None
    else:
        alt = b"|".join(re.escape(q) for q in pats)
        lead = re.compile(b"(?:(?:" + alt + b"){%d})*" % per_pix, re.S)
        trail = re.compile(b"(?:(?:" + b"|".join(re.escape(q[::-1]) for q in pats) + b"){%d})*" % per_pix, re.S)
        px = per_pix * size

        def scan(row):
            b = row.tobytes()
            n0 = lead.match(b).end() // px
            if n0 >= w:
                return None
            return (n0, w - 1 - trail.match(b[::-1]).end() // px)

    streams = [_rows(r, g) for g in range(groups)]
    out: list[tuple[int, int] | None] = []
    for rows in zip(*streams):
        spans = [s for s in map(scan, rows) if s is not None]
        out.append((min(s[0] for s in spans), max(s[1] for s in spans)) if spans else None)
    return out
