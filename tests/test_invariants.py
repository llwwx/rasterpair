"""Property tests for the invariants proved in docs/formal_invariants.md (I1–I8)."""

from __future__ import annotations

import math
import random
import tempfile
from pathlib import Path

import numpy as np
from helpers import close, general_grid, north_up_grid, raster_data, tiff_layout, write_encoded
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

import rasterpair as rp
from rasterpair.audit import corner_drifts, intersect_valid
from rasterpair.raster import HALF, Affine
from tools.tiffgen import AREA, POINT, Geo, write_tiff

SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
NORTH_UP_ENC = ["area_tp", "point_tp", "norastertype", "matrix", "matrix_point", "tfw", "envi"]


# I1 — encoding invariance of the canonical (corner-anchored) affine and of the valid mask
@SETTINGS
@given(data=raster_data(), grid=north_up_grid(), layouts=st.lists(tiff_layout(), min_size=2, max_size=2),
       encs=st.lists(st.sampled_from(NORTH_UP_ENC), min_size=2, max_size=2))
def test_i1_encoding_invariance(data, grid, layouts, encs):
    arr, dt, nodata = data
    if "envi" in encs:
        assume(dt in ("u8", "u16", "i16", "f32"))
    with tempfile.TemporaryDirectory() as d:
        rs = [rp.open_raster(write_encoded(Path(d) / f"r{k}", arr, dt, nodata, grid, e, lay))
              for k, (e, lay) in enumerate(zip(encs, layouts))]
        assert close(list(rs[0].affine), list(rs[1].affine), 1e-12)
        assert close(list(rs[0].affine), list(grid), 1e-12)
        assert rp.valid_spans(rs[0]) == rp.valid_spans(rs[1])
        assert (rs[0].width, rs[0].height, rs[0].bands) == (rs[1].width, rs[1].height, rs[1].bands)


# I2 — PixelIsPoint with the same tiepoint numbers is exactly the PixelIsArea grid shifted by -1/2 pixel
@SETTINGS
@given(grid=north_up_grid(), w=st.integers(1, 4000), h=st.integers(1, 4000))
def test_i2_half_pixel_equivalence(grid, w, h):
    a, _, c, _, e, f = grid
    with tempfile.TemporaryDirectory() as d:
        pa = write_tiff(Path(d) / "a.tif", np.zeros((1, 1), np.uint8), geo=Geo(raster_type=AREA, origin=(c, f), pixel=(a, -e)))
        pp = write_tiff(Path(d) / "p.tif", np.zeros((1, 1), np.uint8), geo=Geo(raster_type=POINT, origin=(c, f), pixel=(a, -e)))
        A, P = rp.open_raster(pa), rp.open_raster(pp)
    assert A.raw_affine == P.raw_affine  # identical numbers on disk
    assert close(list(P.affine), list(A.affine * HALF), 1e-15)
    M = A.affine.mapping_from(P.affine)
    # float64 cancellation bound: composing through map coordinates costs ~eps * |origin| / pixel size
    tol = 16 * 2.2e-16 * max(abs(c), abs(f)) / min(a, -e)
    assert abs(M.c + 0.5) <= tol and abs(M.f + 0.5) <= tol, (M.c, M.f, tol)
    dmax = max(max(abs(x), abs(y)) for x, y in corner_drifts(M, w, h) + corner_drifts(M.inverse(), w, h))
    assert abs(dmax - 0.5) < 1e-6


def _drift(A, B, wa, ha, wb, hb):
    M = A.mapping_from(B)
    return max(max(abs(x), abs(y)) for x, y in corner_drifts(M, wb, hb) + corner_drifts(B.mapping_from(A), wa, ha)), M


# I3 — role swap: Δmax identical, offset maps by the inverse linear part, valid intersection area identical
@SETTINGS
@given(ga=general_grid(), t=st.tuples(*[st.floats(-2, 2, allow_nan=False)] * 2, st.floats(0.98, 1.02), st.floats(-0.01, 0.01)),
       wa=st.integers(1, 64), ha=st.integers(1, 64), seed=st.integers(0, 999))
def test_i3_role_swap_symmetry(ga, t, wa, ha, seed):
    A = Affine(*ga)
    s, r = t[2], t[3]
    B = A * Affine(s * math.cos(r), -s * math.sin(r), t[0], s * math.sin(r), s * math.cos(r), t[1])
    wb, hb = wa + seed % 3, ha
    d1, M = _drift(A, B, wa, ha, wb, hb)
    d2, Mi = _drift(B, A, wb, hb, wa, ha)
    assert abs(d1 - d2) <= 1e-9 * max(1, d1)
    lin_inv = Affine(Mi.a, Mi.b, 0, Mi.d, Mi.e, 0)
    assert close(list(lin_inv.apply(-M.c, -M.f)), [Mi.c, Mi.f], 1e-7)
    rng = random.Random(seed)
    spans_a = [None if rng.random() < 0.1 else tuple(sorted((rng.randrange(wa), rng.randrange(wa)))) for _ in range(ha)]
    spans_b = [None if rng.random() < 0.1 else tuple(sorted((rng.randrange(wb), rng.randrange(wb)))) for _ in range(hb)]
    i1, i2 = intersect_valid(A, spans_a, B, spans_b), intersect_valid(B, spans_b, A, spans_a)
    assert abs(i1 - i2) <= 1e-7 * max(1.0, abs(i1)) * (1 + abs(A.determinant))


def test_projected_coordinate_relative_transform_precision():
    # Previously the relative transform lost ~1.9e-9 pixels under role swap
    # when inverting and summing two ~4.9 million metre map origins.
    A = Affine(0.29981724810572874, -0.010469849010750291, 100000.0,
               0.010469849010750291, 0.29981724810572874, 4876436.0)
    B = A * Affine(0.984375, 0, 1, 0, 0.984375, 1)
    d1, forward = _drift(A, B, 1, 1, 1, 1)
    d2, reverse = _drift(B, A, 1, 1, 1, 1)
    assert abs(d1 - d2) <= 1e-12
    assert close([forward.c, forward.f], [1.0, 1.0], 1e-8)
    ident = forward * reverse
    assert close(list(ident), [1, 0, 0, 0, 1, 0], 1e-12)


# I4 — the drift field is affine, so the maximum over the whole grid is attained at a corner
@SETTINGS
@given(ga=general_grid(), gb=general_grid(), w=st.integers(1, 2000), h=st.integers(1, 2000),
       pts=st.lists(st.tuples(st.floats(0, 1), st.floats(0, 1)), min_size=1, max_size=20))
def test_i4_corner_maximum(ga, gb, w, h, pts):
    M = Affine(*ga).inverse() * Affine(*gb)
    corner = max(max(abs(x), abs(y)) for x, y in corner_drifts(M, w, h))
    for u, v in pts:
        x, y = M.apply(u * w, v * h)
        assert max(abs(x - u * w), abs(y - v * h)) <= corner * (1 + 1e-9) + 1e-6


# I5 — pairing is a function of the file *set*: traversal order never changes the result
@SETTINGS
@given(names=st.lists(st.sampled_from([f"tile_{k:03d}" for k in range(12)]), min_size=1, max_size=20),
       roles=st.lists(st.sampled_from(["_img", "_rgb", "-IMG", ".image", "_label", "_mask", "-GT", ""]), min_size=20, max_size=20),
       splits=st.lists(st.sampled_from(["train", "val", "test", ""]), min_size=20, max_size=20), seed=st.integers(0, 99))
def test_i5_order_invariant_pairing(names, roles, splits, seed):
    root_i, root_l = Path("I"), Path("L")
    ims, lbs = [], []
    for k, n in enumerate(names):
        rel = Path(splits[k]) / f"{n}{roles[k]}.tif" if splits[k] else Path(f"{n}{roles[k]}.tif")
        (ims if k % 2 == 0 else lbs).append((root_i if k % 2 == 0 else root_l) / rel)
    ref = rp.pair_files(sorted(set(ims)), sorted(set(lbs)), root_i, root_l)
    rnd = random.Random(seed)
    ims2, lbs2 = list(set(ims)), list(set(lbs))
    rnd.shuffle(ims2)
    rnd.shuffle(lbs2)
    assert rp.pair_files(ims2, lbs2, root_i, root_l) == ref


# I6 — affine algebra used by every check
@SETTINGS
@given(g=general_grid(), p=st.tuples(st.floats(-1e4, 1e4), st.floats(-1e4, 1e4)))
def test_i6_inverse_round_trip(g, p):
    A = Affine(*g)
    q = (A.inverse() * A).apply(*p)
    assert close(list(q), list(p), 1e-7)


# I7 — valid mask follows numeric equality, not byte equality (−0.0 == 0.0; NaN NoData; unrepresentable NoData)
def test_i7_negative_zero_is_nodata(tmp_path):
    arr = np.array([[[-0.0], [0.0], [5.0], [-0.0]]], dtype=np.float32)
    for bo in "<>":
        r = rp.open_raster(write_tiff(tmp_path / f"z{bo == '<'}.tif", arr, dtype="f32", nodata=0.0, byteorder=bo, geo=Geo()))
        assert rp.valid_spans(r) == [(2, 2)]


def test_i7_nan_nodata(tmp_path):
    arr = np.array([[[np.nan], [1.0], [np.nan]], [[np.nan], [np.nan], [np.nan]]], dtype=np.float32)
    r = rp.open_raster(write_tiff(tmp_path / "n.tif", arr, dtype="f32", nodata=float("nan"), geo=Geo()))
    assert rp.valid_spans(r) == [(1, 1), None]


def test_i7_unrepresentable_nodata_marks_nothing(tmp_path):
    arr = np.zeros((2, 3), np.uint8)
    r = rp.open_raster(write_tiff(tmp_path / "u.tif", arr, nodata=None, geo=Geo()))
    r.nodata = -1.0
    assert rp.valid_spans(r) == [(0, 2), (0, 2)]
    r.nodata = 1e39
    assert rp.valid_spans(r) == [(0, 2), (0, 2)]


# I8 — multi-band: a pixel is NoData only if every band is NoData (pixel-interleaved and planar agree)
@SETTINGS
@given(data=raster_data(allow_float=False))
def test_i8_all_band_semantics(data):
    arr, dt, nodata = data
    assume(nodata is not None and arr.shape[2] == 3)
    with tempfile.TemporaryDirectory() as d:
        r = rp.open_raster(write_tiff(Path(d) / "m.tif", arr, dtype=dt, nodata=nodata, geo=Geo()))
        spans = rp.valid_spans(r)
    ok = ~np.all(arr == np.asarray(nodata).astype(arr.dtype), axis=2) if float(np.asarray(nodata).astype(arr.dtype)) == nodata \
        else np.ones(arr.shape[:2], bool)
    want = [(int(np.argmax(row)), len(row) - 1 - int(np.argmax(row[::-1]))) if row.any() else None for row in ok]
    assert spans == want
