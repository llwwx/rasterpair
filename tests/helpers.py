"""Hypothesis strategies and writers shared by the property tests."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import strategies as st

from tools.tiffgen import AREA, POINT, Geo, write_envi, write_tiff, write_world

DTYPES = {"u8": np.uint8, "u16": np.uint16, "i16": np.int16, "f32": np.float32}


def close(a, b, rel=1e-9):
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is b
        return a == b or abs(a - b) <= rel * max(1.0, abs(a), abs(b)) or (a != a and b != b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], rel) for k in a)
    return a == b


@st.composite
def north_up_grid(draw):
    gsd = draw(st.sampled_from([0.3, 0.5, 1.0, 2.0, 10.0, 30.0])) * draw(st.sampled_from([1.0, 1.0, 1.0001, 0.9995]))
    gsd_y = gsd * draw(st.sampled_from([1.0, 1.0, 2.0]))
    x0 = draw(st.integers(100000, 800000)) + draw(st.sampled_from([0.0, 0.25, 0.5, 0.123]))
    y0 = draw(st.integers(1000000, 5000000)) + draw(st.sampled_from([0.0, 0.5, 0.75]))
    return (gsd, 0.0, float(x0), 0.0, -gsd_y, float(y0))


@st.composite
def general_grid(draw):
    a, _, c, _, e, f = draw(north_up_grid())
    th = math.radians(draw(st.floats(-30, 30, allow_nan=False)))
    sh = draw(st.sampled_from([0.0, 0.0, 0.01]))
    flip = draw(st.sampled_from([1.0, 1.0, -1.0]))
    return (a * math.cos(th), -a * math.sin(th) + sh * a, c, a * math.sin(th), e * math.cos(th) * flip, f)


@st.composite
def raster_data(draw, max_side=24, allow_float=True):
    h = draw(st.integers(1, max_side))
    w = draw(st.integers(1, max_side))
    b = draw(st.sampled_from([1, 1, 3]))
    dt = draw(st.sampled_from(["u8", "u16", "i16"] + (["f32"] if allow_float else [])))
    seed = draw(st.integers(0, 2**31 - 1))
    rng = np.random.default_rng(seed)
    if dt == "f32":
        arr = rng.normal(0, 100, (h, w, b)).astype(np.float32)
        arr[rng.random((h, w, b)) < 0.1] = -0.0
    elif dt == "i16":
        arr = rng.integers(-300, 300, (h, w, b)).astype(np.int16)
    else:
        arr = rng.integers(0, 4 if draw(st.booleans()) else 250, (h, w, b)).astype(DTYPES[dt])
    nodata = draw(st.sampled_from([None, 0.0, 0.0, 1.0, -1.0, 255.0, 3.5]))
    representable = nodata is not None and (dt == "f32" or (nodata == int(nodata) and np.iinfo(DTYPES[dt]).min <= nodata <= np.iinfo(DTYPES[dt]).max))
    if representable and draw(st.booleans()):  # oblique-ish collar of NoData
        cut = rng.integers(0, w + 1, size=h)
        for y in range(h):
            arr[y, : cut[y]] = nodata if dt != "f32" else (-0.0 if nodata == 0 and rng.random() < 0.5 else nodata)
    return arr, dt, nodata


@st.composite
def tiff_layout(draw):
    big = draw(st.booleans())
    return {
        "bigtiff": big,
        "byteorder": draw(st.sampled_from(["<", ">"])),
        "compression": draw(st.sampled_from([1, 8])),
        "tile": draw(st.sampled_from([None, None, 16])),
        "rows_per_strip": draw(st.sampled_from([None, 1, 3])),
        "ifd_first": draw(st.booleans()),
    }


def write_encoded(path_stem, arr, dt, nodata, grid, enc, layout, epsg=32650):
    """Write ``arr`` georeferenced on corner-anchored ``grid`` using encoding ``enc``; return path."""
    a, b, c, d, e, f = grid
    kw = dict(layout)
    if kw.get("tile"):
        kw.pop("rows_per_strip", None)
    if enc == "area_tp":
        geo = Geo(epsg=epsg, raster_type=AREA, origin=(c, f), pixel=(a, -e))
    elif enc == "point_tp":
        geo = Geo(epsg=epsg, raster_type=POINT, origin=(c + 0.5 * a, f + 0.5 * e), pixel=(a, -e))
    elif enc == "norastertype":
        geo = Geo(epsg=epsg, raster_type=None, origin=(c, f), pixel=(a, -e))
    elif enc == "matrix":
        geo = Geo(epsg=epsg, raster_type=AREA, matrix=grid)
    elif enc == "matrix_point":
        geo = Geo(epsg=epsg, raster_type=POINT, matrix=(a, b, a * 0.5 + b * 0.5 + c, d, e, d * 0.5 + e * 0.5 + f))
    elif enc == "tfw":
        p = write_tiff(path_stem.with_suffix(".tif"), arr, dtype=dt, nodata=nodata, **kw)
        write_world(p.with_suffix(".tfw"), a, d, b, e, a * 0.5 + b * 0.5 + c, d * 0.5 + e * 0.5 + f)
        return p
    elif enc == "envi":
        return write_envi(path_stem.with_suffix(".img"), arr, dtype=dt, ulx=c, uly=f, px=a, py=-e, nodata=nodata)
    else:
        raise ValueError(enc)
    pred = 2 if dt != "f32" and kw.get("compression") == 8 and arr.shape[0] % 2 == 0 else 1
    return write_tiff(path_stem.with_suffix(".tif"), arr, dtype=dt, geo=geo, nodata=nodata, predictor=pred, **kw)
