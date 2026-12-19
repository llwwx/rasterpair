"""Unified raster georeferencing record with corner-anchored (PixelIsArea) normalized affine."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

from . import tiff
from .affine import Affine
from .sidecars import (
    _ENVI_TYPES,
    envi_affine,
    jpeg_size,
    parse_world_file,
    png_size,
    read_envi_header,
    world_file_for,
)

AREA = "area"
POINT = "point"

RASTER_EXT = {".tif", ".tiff", ".gtif", ".png", ".jpg", ".jpeg", ".hdr"}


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
    tiff_info: tiff.TiffInfo | None = None
    envi: object | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)


HALF = Affine.translation(-0.5, -0.5)


def normalize(raw: Affine, raster_type: str | None) -> Affine:
    """Map stored raster-space semantics to corner-anchored pixel space."""
    if raster_type == POINT:
        return raw * HALF
    return raw


def _geotiff_affine(info: tiff.TiffInfo) -> tuple[Affine | None, list[str]]:
    notes: list[str] = []
    if info.transform and len(info.transform) >= 16:
        m = info.transform
        return Affine(m[0], m[1], m[3], m[4], m[5], m[7]), notes
    if info.tiepoints and info.pixel_scale:
        tp = info.tiepoints
        if len(tp) > 6:
            notes.append("multiple tiepoints (GCPs): first tiepoint used")
        i0, j0, _, x0, y0, _ = tp[:6]
        sx, sy = info.pixel_scale[0], info.pixel_scale[1]
        return Affine(sx, 0.0, x0 - i0 * sx, 0.0, -sy, y0 + j0 * sy), notes
    if info.tiepoints and len(info.tiepoints) >= 6:
        notes.append("tiepoints without ModelPixelScale: no affine")
    return None, notes


def _crs_from_keys(keys: dict[int, object]) -> int | None:
    for k in (3072, 2048):
        v = keys.get(k)
        if isinstance(v, int) and 0 < v < 32767:
            return v
    return None


def open_raster(path: str | Path) -> GeoRaster:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".hdr":
        return _open_envi(p)
    if ext in (".png", ".jpg", ".jpeg"):
        w, h, b, depth = png_size(p) if ext == ".png" else jpeg_size(p)
        wf = world_file_for(p)
        raw = None
        if wf is not None:
            A, D, B, E, C, F = parse_world_file(wf.read_text(encoding="latin-1"))
            raw = Affine(A, B, C, D, E, F)
        return GeoRaster(
            path=str(p), fmt=ext.lstrip("."), width=w, height=h, bands=b, dtype=f"u{depth}",
            crs=None, raster_type=POINT if raw else None, raw_affine=raw,
            affine=normalize(raw, POINT) if raw else None, nodata=None,
            georef_source="worldfile" if raw else "none",
        )
    info = tiff.read_tiff_info(p)
    raw, notes = _geotiff_affine(info)
    keys = info.geokeys
    rt_code = keys.get(1025)
    if rt_code == 2:
        rtype = POINT
    elif rt_code == 1:
        rtype = AREA
    else:
        rtype = AREA if raw is not None else None
        if raw is not None:
            notes.append("GTRasterTypeGeoKey absent: PixelIsArea assumed")
    source = "geotiff" if raw is not None else "none"
    wf = world_file_for(p)
    if wf is not None:
        A, D, B, E, C, F = parse_world_file(wf.read_text(encoding="latin-1"))
        w_aff = normalize(Affine(A, B, C, D, E, F), POINT)
        if raw is None:
            raw, rtype, source = Affine(A, B, C, D, E, F), POINT, "worldfile"
        elif not normalize(raw, rtype).is_close(w_aff, 1e-9):
            notes.append("world file disagrees with internal GeoTIFF tags (internal tags used)")
    sf = {1: "u", 2: "i", 3: "f"}.get(info.sample_format, "u")
    return GeoRaster(
        path=str(p), fmt="bigtiff" if info.bigtiff else "tiff", width=info.width, height=info.height,
        bands=info.samples_per_pixel, dtype=f"{sf}{info.bits_per_sample}", crs=_crs_from_keys(keys),
        raster_type=rtype, raw_affine=raw, affine=normalize(raw, rtype) if raw is not None else None,
        nodata=info.nodata, georef_source=source, notes=notes, tiff_info=info,
    )


def _open_envi(p: Path) -> GeoRaster:
    hdr = read_envi_header(p)
    raw = None
    crs = None
    if hdr.map_info:
        t, crs = envi_affine(hdr.map_info)
        raw = Affine(*t)
    ch = _ENVI_TYPES.get(hdr.data_type, ("B", 1))
    kind = {"B": "u", "H": "u", "I": "u", "h": "i", "i": "i", "f": "f", "d": "f"}[ch[0]]
    return GeoRaster(
        path=str(p), fmt="envi", width=hdr.width, height=hdr.height, bands=hdr.bands,
        dtype=f"{kind}{ch[1] * 8}", crs=crs, raster_type=AREA if raw else None, raw_affine=raw,
        affine=raw, nodata=hdr.nodata, georef_source="envi" if raw else "none", envi=hdr,
    )


def _is_nodata(v: float, nodata: float) -> bool:
    if math.isnan(nodata):
        return isinstance(v, float) and math.isnan(v)
    return v == nodata


def valid_spans(r: GeoRaster) -> list[tuple[int, int] | None]:
    """Per row: (first, last) valid column, or None when the whole row is NoData."""
    if r.nodata is None:
        return [(0, r.width - 1)] * r.height
    if r.tiff_info is not None:
        bands = [tiff.read_band(r.tiff_info, b) for b in range(r.bands)]
    elif r.envi is not None and r.envi.data_path is not None:
        bands = [_read_envi_band(r.envi, b) for b in range(r.bands)]
    else:
        return [(0, r.width - 1)] * r.height
    out: list[tuple[int, int] | None] = []
    for y in range(r.height):
        first = last = -1
        for x in range(r.width):
            if not all(_is_nodata(bands[b][y][x], r.nodata) for b in range(r.bands)):
                if first < 0:
                    first = x
                last = x
        out.append((first, last) if first >= 0 else None)
    return out


def _read_envi_band(h, band: int) -> list[list[float]]:
    ch, size = _ENVI_TYPES[h.data_type]
    bo = ">" if h.byte_order == 1 else "<"
    data = Path(h.data_path).read_bytes()
    rows = []
    for y in range(h.height):
        if h.interleave == "bsq":
            off = h.header_offset + ((band * h.height + y) * h.width) * size
            rows.append(list(struct.unpack_from(f"{bo}{h.width}{ch}", data, off)))
        elif h.interleave == "bil":
            off = h.header_offset + ((y * h.bands + band) * h.width) * size
            rows.append(list(struct.unpack_from(f"{bo}{h.width}{ch}", data, off)))
        else:  # bip
            off = h.header_offset + (y * h.width * h.bands) * size
            vals = struct.unpack_from(f"{bo}{h.width * h.bands}{ch}", data, off)
            rows.append(list(vals[band::h.bands]))
    return rows


def read_band(r: GeoRaster, band: int = 0) -> list[list[float]] | None:
    if r.tiff_info is not None:
        return tiff.read_band(r.tiff_info, band)
    if r.envi is not None and r.envi.data_path is not None:
        return _read_envi_band(r.envi, band)
    return None
