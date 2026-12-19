"""World files (.tfw/.jgw/.pgw/.wld), PNG/JPEG size probing and ENVI .hdr parsing."""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path

WORLD_EXT = {".tif": ".tfw", ".tiff": ".tfw", ".jpg": ".jgw", ".jpeg": ".jgw", ".png": ".pgw"}


def world_file_for(path: str | Path) -> Path | None:
    p = Path(path)
    cands = []
    ext = p.suffix.lower()
    if ext in WORLD_EXT:
        cands.append(p.with_suffix(WORLD_EXT[ext]))
    if len(ext) == 4:
        cands.append(p.with_suffix(ext[:2] + ext[-1] + "w"))
    cands.append(p.with_suffix(".wld"))
    for c in cands:
        if c.exists():
            return c
        up = c.with_suffix(c.suffix.upper())
        if up.exists():
            return up
    return None


def parse_world_file(text: str) -> tuple[float, float, float, float, float, float]:
    """Return (A, D, B, E, C, F) exactly as stored."""
    vals = [float(x) for x in text.split()]
    if len(vals) != 6:
        raise ValueError("world file must contain exactly 6 numbers")
    return tuple(vals)  # type: ignore[return-value]


def png_size(path: str | Path) -> tuple[int, int, int, int]:
    with open(path, "rb") as fh:
        head = fh.read(33)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError("not a PNG")
    w, h, depth, color = struct.unpack(">IIBB", head[16:26])
    bands = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color, 1)
    return w, h, bands, depth


def jpeg_size(path: str | Path) -> tuple[int, int, int, int]:
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            pos += 1
            continue
        marker = data[pos + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            pos += 2
            continue
        seg = struct.unpack(">H", data[pos + 2:pos + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            depth, h, w, nc = struct.unpack(">BHHB", data[pos + 4:pos + 10])
            return w, h, nc, depth
        pos += 2 + seg
    raise ValueError("no SOF marker in JPEG")


@dataclass
class EnviHeader:
    width: int
    height: int
    bands: int
    data_type: int
    byte_order: int
    interleave: str
    header_offset: int
    map_info: list[str] | None
    nodata: float | None
    data_path: Path | None


_ENVI_TYPES = {1: ("B", 1), 2: ("h", 2), 3: ("i", 4), 4: ("f", 4), 5: ("d", 8), 12: ("H", 2), 13: ("I", 4)}


def parse_envi_header(text: str) -> dict[str, str]:
    if not text.lstrip().upper().startswith("ENVI"):
        raise ValueError("not an ENVI header")
    out: dict[str, str] = {}
    for m in re.finditer(r"^\s*([A-Za-z][^=\n]*?)\s*=\s*(\{[^}]*\}|[^\n]*)", text, re.M):
        out[m.group(1).strip().lower()] = m.group(2).strip()
    return out


def read_envi_header(path: str | Path) -> EnviHeader:
    p = Path(path)
    fields = parse_envi_header(p.read_text(encoding="latin-1"))
    mi = fields.get("map info")
    map_info = [x.strip() for x in mi.strip("{}").split(",")] if mi else None
    nod = fields.get("data ignore value")
    data_path = None
    for cand in (p.with_suffix(""), p.with_suffix(".img"), p.with_suffix(".dat"), p.with_suffix(".bsq"), p.with_suffix(".raw")):
        if cand != p and cand.exists():
            data_path = cand
            break
    return EnviHeader(
        width=int(fields["samples"]),
        height=int(fields["lines"]),
        bands=int(fields.get("bands", "1")),
        data_type=int(fields.get("data type", "1")),
        byte_order=int(fields.get("byte order", "0")),
        interleave=fields.get("interleave", "bsq").lower(),
        header_offset=int(fields.get("header offset", "0")),
        map_info=map_info,
        nodata=float(nod) if nod else None,
        data_path=data_path,
    )


def envi_affine(map_info: list[str]) -> tuple[tuple[float, ...], int | None]:
    """Corner-anchored (a,b,c,d,e,f) and EPSG from an ENVI ``map info`` list.

    ENVI file coordinates are 1-based with (1, 1) at the upper-left corner of the first pixel.
    """
    proj = map_info[0].strip().lower()
    rx, ry, ex, ny, px, py = (float(x) for x in map_info[1:7])
    rot = 0.0
    for item in map_info[7:]:
        if item.strip().lower().startswith("rotation="):
            rot = float(item.split("=", 1)[1])
    epsg = None
    if proj == "utm" and len(map_info) >= 9:
        zone = int(float(map_info[7]))
        hemi = map_info[8].strip().lower()
        datum = map_info[9].strip().lower() if len(map_info) > 9 else "wgs-84"
        if datum.replace(" ", "") in ("wgs-84", "wgs84"):
            epsg = (32600 if hemi.startswith("n") else 32700) + zone
    elif proj.startswith("geographic"):
        epsg = 4326
    t = math.radians(rot)
    cos_t, sin_t = math.cos(t), math.sin(t)
    a = px * cos_t
    b = py * sin_t
    d = px * sin_t
    e = -py * cos_t
    # tie point (rx, ry) is 1-based corner coordinate -> 0-based corner (rx-1, ry-1)
    i0, j0 = rx - 1.0, ry - 1.0
    c = ex - (a * i0 + b * j0)
    f = ny - (d * i0 + e * j0)
    return (a, b, c, d, e, f), epsg
