"""Classic TIFF / BigTIFF reader (both byte orders) with GeoTIFF key extraction.

v1 implementation: the whole file is loaded into memory, IFD parsed from the buffer,
pixels decoded sample-by-sample.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

TYPE_INFO = {
    1: ("B", 1), 2: ("c", 1), 3: ("H", 2), 4: ("I", 4), 5: ("II", 8), 6: ("b", 1),
    7: ("B", 1), 8: ("h", 2), 9: ("i", 4), 10: ("ii", 8), 11: ("f", 4), 12: ("d", 8),
    13: ("I", 4), 16: ("Q", 8), 17: ("q", 8), 18: ("Q", 8),
}

TAG_WIDTH = 256
TAG_HEIGHT = 257
TAG_BITS = 258
TAG_COMPRESSION = 259
TAG_STRIP_OFFSETS = 273
TAG_SPP = 277
TAG_ROWS_PER_STRIP = 278
TAG_STRIP_BYTES = 279
TAG_PLANAR = 284
TAG_PREDICTOR = 317
TAG_TILE_W = 322
TAG_TILE_H = 323
TAG_TILE_OFFSETS = 324
TAG_TILE_BYTES = 325
TAG_SAMPLE_FORMAT = 339
TAG_PIXEL_SCALE = 33550
TAG_TIEPOINT = 33922
TAG_TRANSFORM = 34264
TAG_GEOKEYS = 34735
TAG_GEODOUBLES = 34736
TAG_GEOASCII = 34737
TAG_NODATA = 42113


class TiffError(ValueError):
    pass


@dataclass
class TiffInfo:
    path: str
    byteorder: str
    bigtiff: bool
    width: int
    height: int
    samples_per_pixel: int
    bits_per_sample: int
    sample_format: int
    compression: int
    predictor: int
    planar: int
    tiled: bool
    tile_w: int
    tile_h: int
    rows_per_strip: int
    chunk_offsets: list[int]
    chunk_counts: list[int]
    pixel_scale: list[float] | None = None
    tiepoints: list[float] | None = None
    transform: list[float] | None = None
    geokeys: dict[int, object] = field(default_factory=dict)
    nodata: float | None = None


def _read_file(path: str | Path) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


def _unpack_values(buf: bytes, bo: str, typ: int, count: int, offset: int) -> list:
    ch, size = TYPE_INFO[typ]
    if typ == 2:
        raw = buf[offset:offset + count]
        return [raw.split(b"\x00", 1)[0].decode("latin-1")]
    if typ in (5, 10):
        vals = struct.unpack_from(f"{bo}{count * 2}{ch[0]}", buf, offset)
        return [vals[k] / vals[k + 1] if vals[k + 1] else 0.0 for k in range(0, len(vals), 2)]
    return list(struct.unpack_from(f"{bo}{count}{ch}", buf, offset))


def parse_ifd(buf: bytes) -> tuple[str, bool, dict[int, list]]:
    if len(buf) < 8:
        raise TiffError("file too short for a TIFF header")
    mark = buf[:2]
    if mark == b"II":
        bo = "<"
    elif mark == b"MM":
        bo = ">"
    else:
        raise TiffError("not a TIFF (bad byte-order mark)")
    version = struct.unpack_from(bo + "H", buf, 2)[0]
    if version == 42:
        bigtiff = False
        ifd = struct.unpack_from(bo + "I", buf, 4)[0]
    elif version == 43:
        bigtiff = True
        if len(buf) < 16:
            raise TiffError("truncated BigTIFF header")
        bytesize, _ = struct.unpack_from(bo + "HH", buf, 4)
        if bytesize != 8:
            raise TiffError("unsupported BigTIFF offset size")
        ifd = struct.unpack_from(bo + "Q", buf, 8)[0]
    else:
        raise TiffError(f"unknown TIFF version {version}")
    if ifd <= 0 or ifd >= len(buf):
        raise TiffError("IFD offset outside file")
    tags: dict[int, list] = {}
    if bigtiff:
        n = struct.unpack_from(bo + "Q", buf, ifd)[0]
        pos = ifd + 8
        entry_size = 20
        inline = 8
    else:
        n = struct.unpack_from(bo + "H", buf, ifd)[0]
        pos = ifd + 2
        entry_size = 12
        inline = 4
    if pos + n * entry_size > len(buf):
        raise TiffError("truncated IFD")
    for k in range(n):
        p = pos + k * entry_size
        if bigtiff:
            tag, typ, count = struct.unpack_from(bo + "HHQ", buf, p)
            vpos = p + 12
        else:
            tag, typ, count = struct.unpack_from(bo + "HHI", buf, p)
            vpos = p + 8
        if typ not in TYPE_INFO:
            continue
        size = TYPE_INFO[typ][1] * count
        if size <= inline:
            off = vpos
        else:
            off = struct.unpack_from(bo + ("Q" if bigtiff else "I"), buf, vpos)[0]
        if off + size > len(buf):
            raise TiffError(f"tag {tag} points outside file")
        tags[tag] = _unpack_values(buf, bo, typ, count, off)
    return bo, bigtiff, tags


def parse_geokeys(tags: dict[int, list]) -> dict[int, object]:
    if TAG_GEOKEYS not in tags:
        return {}
    d = tags[TAG_GEOKEYS]
    if len(d) < 4:
        return {}
    n = d[3]
    out: dict[int, object] = {}
    doubles = tags.get(TAG_GEODOUBLES, [])
    ascii_ = tags.get(TAG_GEOASCII, [""])[0] if TAG_GEOASCII in tags else ""
    for k in range(n):
        base = 4 + 4 * k
        if base + 3 >= len(d):
            break
        key, loc, count, val = d[base:base + 4]
        if loc == 0:
            out[key] = val
        elif loc == TAG_GEODOUBLES:
            out[key] = doubles[val:val + count] if count > 1 else (doubles[val] if val < len(doubles) else None)
        elif loc == TAG_GEOASCII:
            out[key] = ascii_[val:val + count].rstrip("|")
        elif loc == TAG_GEOKEYS:
            out[key] = d[val:val + count]
    return out


def read_tiff_info(path: str | Path) -> TiffInfo:
    buf = _read_file(path)
    bo, bigtiff, tags = parse_ifd(buf)
    if TAG_WIDTH not in tags or TAG_HEIGHT not in tags:
        raise TiffError("missing ImageWidth/ImageLength")
    width = int(tags[TAG_WIDTH][0])
    height = int(tags[TAG_HEIGHT][0])
    spp = int(tags.get(TAG_SPP, [1])[0])
    bits = int(tags.get(TAG_BITS, [1])[0])
    sfmt = int(tags.get(TAG_SAMPLE_FORMAT, [1])[0])
    tiled = TAG_TILE_OFFSETS in tags
    nodata = None
    if TAG_NODATA in tags:
        txt = tags[TAG_NODATA][0].strip()
        try:
            nodata = float(txt)
        except ValueError:
            nodata = None
    info = TiffInfo(
        path=str(path),
        byteorder=bo,
        bigtiff=bigtiff,
        width=width,
        height=height,
        samples_per_pixel=spp,
        bits_per_sample=bits,
        sample_format=sfmt,
        compression=int(tags.get(TAG_COMPRESSION, [1])[0]),
        predictor=int(tags.get(TAG_PREDICTOR, [1])[0]),
        planar=int(tags.get(TAG_PLANAR, [1])[0]),
        tiled=tiled,
        tile_w=int(tags.get(TAG_TILE_W, [0])[0]),
        tile_h=int(tags.get(TAG_TILE_H, [0])[0]),
        rows_per_strip=int(tags.get(TAG_ROWS_PER_STRIP, [height])[0]),
        chunk_offsets=[int(x) for x in tags.get(TAG_TILE_OFFSETS if tiled else TAG_STRIP_OFFSETS, [])],
        chunk_counts=[int(x) for x in tags.get(TAG_TILE_BYTES if tiled else TAG_STRIP_BYTES, [])],
        pixel_scale=tags.get(TAG_PIXEL_SCALE),
        tiepoints=tags.get(TAG_TIEPOINT),
        transform=tags.get(TAG_TRANSFORM),
        geokeys=parse_geokeys(tags),
        nodata=nodata,
    )
    return info


def _sample_struct(info: TiffInfo) -> str:
    bits, fmt = info.bits_per_sample, info.sample_format
    table = {
        (8, 1): "B", (8, 2): "b", (16, 1): "H", (16, 2): "h", (32, 1): "I", (32, 2): "i",
        (32, 3): "f", (64, 3): "d", (64, 1): "Q", (64, 2): "q",
    }
    if (bits, fmt) not in table:
        raise TiffError(f"unsupported sample type bits={bits} format={fmt}")
    return table[(bits, fmt)]


def _decompress(info: TiffInfo, raw: bytes) -> bytes:
    if info.compression == 1:
        return raw
    if info.compression in (8, 32946):
        return zlib.decompress(raw)
    raise TiffError(f"unsupported compression {info.compression}")


def read_band(info: TiffInfo, band: int = 0) -> list[list[float]]:
    """Decode one band into a list of rows (v1: per-sample Python decoding)."""
    if info.planar != 1 and info.planar != 2:
        raise TiffError("bad PlanarConfiguration")
    buf = _read_file(info.path)
    ch = _sample_struct(info)
    size = info.bits_per_sample // 8
    spp = info.samples_per_pixel if info.planar == 1 else 1
    w, h = info.width, info.height
    rows: list[list[float]] = [[0.0] * w for _ in range(h)]
    if info.tiled:
        tw, th = info.tile_w, info.tile_h
        tx = (w + tw - 1) // tw
        ty = (h + th - 1) // th
        per_plane = tx * ty
        first = band * per_plane if info.planar == 2 else 0
        for t in range(per_plane):
            data = _decompress(info, buf[info.chunk_offsets[first + t]:info.chunk_offsets[first + t] + info.chunk_counts[first + t]])
            vals = struct.unpack(f"{info.byteorder}{len(data) // size}{ch}", data[: (len(data) // size) * size])
            if info.predictor == 2:
                vals = _undo_predictor(vals, tw, spp, th, ch)
            r0 = (t // tx) * th
            c0 = (t % tx) * tw
            for rr in range(th):
                r = r0 + rr
                if r >= h:
                    break
                for cc in range(tw):
                    c = c0 + cc
                    if c >= w:
                        break
                    rows[r][c] = vals[(rr * tw + cc) * spp + (band if info.planar == 1 else 0)]
    else:
        rps = info.rows_per_strip
        nstrips = (h + rps - 1) // rps
        first = band * nstrips if info.planar == 2 else 0
        for s in range(nstrips):
            off = info.chunk_offsets[first + s]
            data = _decompress(info, buf[off:off + info.chunk_counts[first + s]])
            nrows = min(rps, h - s * rps)
            need = nrows * w * spp
            vals = struct.unpack(f"{info.byteorder}{need}{ch}", data[: need * size])
            if info.predictor == 2:
                vals = _undo_predictor(vals, w, spp, nrows, ch)
            for rr in range(nrows):
                r = s * rps + rr
                for c in range(w):
                    rows[r][c] = vals[(rr * w + c) * spp + (band if info.planar == 1 else 0)]
    return rows


def _undo_predictor(vals, width: int, spp: int, nrows: int, ch: str) -> list:
    out = list(vals)
    bits = struct.calcsize(ch) * 8
    mask = (1 << bits) - 1
    signed = ch.islower()
    for r in range(nrows):
        base = r * width * spp
        for c in range(1, width):
            for s in range(spp):
                k = base + c * spp + s
                v = (out[k] + out[k - spp]) & mask
                if signed and v >= 1 << (bits - 1):
                    v -= 1 << bits
                out[k] = v
    return out
