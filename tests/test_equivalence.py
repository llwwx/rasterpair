"""Random equivalence: frozen v1 (benchmarks/legacy_v1) vs the streaming core, plus regression cases."""

from __future__ import annotations

import math
import sys
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path

import legacy_v1 as v1
import numpy as np
import pytest
from helpers import close, general_grid, north_up_grid, raster_data, tiff_layout, write_encoded
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import rasterpair as v2
from rasterpair.audit import corner_drifts
from rasterpair.raster import Affine
from tools.tiffgen import AREA, POINT, Geo, write_tiff, write_world

SETTINGS = settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
FIELDS = ("width", "height", "bands", "dtype", "crs", "raster_type", "nodata", "georef_source", "notes")
ROOT = Path(__file__).resolve().parents[1]


def same_raster(path):
    a, b = v1.open_raster(path), v2.open_raster(path)
    for k in FIELDS:
        assert close(getattr(a, k), getattr(b, k)), k
    for k in ("raw_affine", "affine"):
        x, y = getattr(a, k), getattr(b, k)
        assert close(list(x.as_tuple()) if x else None, list(y) if y else None), k
    assert v1.valid_spans(a) == v2.valid_spans(b)
    return a, b


def _decimal_relative(target, source):
    """Independent 80-digit reference using the exact binary64 inputs."""
    with localcontext() as ctx:
        ctx.prec = 80
        a, b, c, d, e, f = map(Decimal.from_float, target)
        x, y, z, u, v, w = map(Decimal.from_float, source)
        det = a * e - b * d
        return [
            float(q / det)
            for q in (
                e * x - b * u,
                e * y - b * v,
                e * (z - c) - b * (w - f),
                -d * x + a * u,
                -d * y + a * v,
                -d * (z - c) + a * (w - f),
            )
        ]


def _relative_error_bound(target, source, width, height):
    """Conservative binary64 forward bound in target pixels.

    The frozen route forms inverse translation and subtracts it after composing
    another origin. Each translated coordinate uses two divisions, multiple
    products and sums. 32 epsilon times the maximum intermediate magnitude
    also covers the corner multiplication, with map-coordinate size included
    explicitly instead of a blanket metric tolerance.
    """
    inv = target.inverse()
    span = max(
        abs(target.c),
        abs(target.f),
        abs(source.c),
        abs(source.f),
        abs(source.a) * width + abs(source.b) * height,
        abs(source.d) * width + abs(source.e) * height,
        1,
    )
    weight = max(abs(inv.a) + abs(inv.b), abs(inv.d) + abs(inv.e))
    return 32 * sys.float_info.epsilon * max(1, span * weight)


def _max_abs_error(a, b):
    if isinstance(a, (list, tuple)):
        return max((_max_abs_error(x, y) for x, y in zip(a, b)), default=0.0)
    return abs(a - b)


def _verify_geometry_bounds(A, B, ia, ib, ma, mb):
    # Check BOTH transforms independently against Decimal, not the legacy engine.
    for target, source, w, h in ((A, B, ib.width, ib.height), (B, A, ia.width, ia.height)):
        exact = _decimal_relative(target, source)
        stable = target.mapping_from(source)
        old = target.inverse() * source
        assert close(list(stable), exact, 1e-12)
        error = _relative_error_bound(target, source, w, h)
        for i, j in ((0, 0), (w, 0), (0, h), (w, h)):
            ref = Affine(*exact).apply(i, j)
            assert max(abs(x - y) for x, y in zip(old.apply(i, j), ref)) <= error

    pixel_eps = max(_relative_error_bound(A, B, ib.width, ib.height), _relative_error_bound(B, A, ia.width, ia.height))
    for key in ma:
        if close(ma[key], mb[key]):
            continue
        if key in ("offset_px", "corner_drift_px", "drift_max_px"):
            assert _max_abs_error(ma[key], mb[key]) <= pixel_eps, key
        elif key in ("valid_area", "valid_iou", "label_valid_covered"):
            # Translation/rounding displacement of each transformed image row
            # rectangle changes its clipped area by at most its boundary strip.
            # Sum over all rows; det(B) converts the target-pixel area to map units.
            if "valid_area" not in ma:
                raise AssertionError("missing valid area")
            aa, ab, inter1 = ma["valid_area"]
            aa2, ab2, inter2 = mb["valid_area"]
            assert close(aa, aa2) and close(ab, ab2)
            dx, dy = B.mapping_from(A).pixel_size
            perimeter = 2 * ia.height * (ia.width * dx + dy)
            displacement = math.sqrt(2) * pixel_eps
            area_eps = (perimeter * displacement + 4 * ia.height * displacement**2) * abs(B.determinant)
            assert abs(inter1 - inter2) <= area_eps + 1e-9 * max(1, abs(inter1), abs(inter2))
            if key == "valid_iou":
                denom = min(aa + ab - inter1, aa2 + ab2 - inter2)
                assert denom > 0 and abs(ma[key] - mb[key]) <= 2 * area_eps / denom + 1e-9
            if key == "label_valid_covered":
                assert ab > 0 and abs(ma[key] - mb[key]) <= area_eps / ab + 1e-9
        else:
            raise AssertionError((key, ma[key], mb[key]))


def same_report(img, lbl):
    ia, ib = v2.open_raster(img), v2.open_raster(lbl)
    ra = v1.audit_pair(v1.open_raster(img), v1.open_raster(lbl)).to_dict()
    rb = v2.audit_pair(ia, ib).to_dict()
    # Preserve classifications and diagnostic semantics. A change in a
    # floating-point result may cross the three-decimal display rounding tie;
    # verify each message against its own measured metric before comparison.
    ma, mb = ra["metrics"], rb["metrics"]

    def categorical(report):
        fields = {k: v for k, v in report.items() if k not in ("metrics", "findings")}
        findings = []
        for f in report["findings"]:
            msg = f["message"]
            if f["code"] == "VALID":
                assert msg == f"common valid area IoU {report['metrics']['valid_iou']:.3f}"
                msg = "common valid area IoU [rounded metric]"
            elif f["code"] == "DRIFT":
                prefix = f"max corner drift {report['metrics']['drift_max_px']:.3f} px ("
                assert msg.startswith(prefix)
                detail = msg[len(prefix) :].replace("-0.000,", "+0.000,").replace("-0.000)", "+0.000)")
                msg = "max corner drift [rounded metric] px (" + detail
            findings.append({**f, "message": msg})
        return {**fields, "findings": findings}

    assert categorical(ra) == categorical(rb)
    assert ma.keys() == mb.keys()
    if ia.affine is not None and ib.affine is not None:
        _verify_geometry_bounds(ia.affine, ib.affine, ia, ib, ma, mb)
    else:
        assert close(ma, mb), (ma, mb)
    return rb


@SETTINGS
@given(
    data=raster_data(),
    grid=north_up_grid(),
    layout=tiff_layout(),
    enc=st.sampled_from(["area_tp", "point_tp", "norastertype", "matrix", "matrix_point", "tfw", "envi"]),
)
def test_random_rasters_equivalent(data, grid, layout, enc):
    arr, dt, nodata = data
    with tempfile.TemporaryDirectory() as d:
        same_raster(write_encoded(Path(d) / "r", arr, dt, nodata, grid, enc, layout))


@SETTINGS
@given(
    a=raster_data(max_side=16),
    b=raster_data(max_side=16),
    ga=general_grid(),
    shift=st.sampled_from([0.0, 0.03, 0.5, 2.0]),
    la=tiff_layout(),
    lb=tiff_layout(),
    zone=st.sampled_from([32650, 32650, 32651]),
)
def test_random_pairs_equivalent(a, b, ga, shift, la, lb, zone):
    gb = (ga[0], ga[1], ga[2] + shift * ga[0], ga[3], ga[4], ga[5] + shift * ga[3])
    with tempfile.TemporaryDirectory() as d:
        pi = write_encoded(Path(d) / "i", *a, ga, "matrix", la)
        pl = write_encoded(Path(d) / "l", *b, gb, "matrix", lb, epsg=zone)
        same_report(pi, pl)


def test_examples_equivalent():
    for d in sorted((ROOT / "examples").glob("*/*")):
        if d.name == "batch":
            continue
        img = next(p for p in d.iterdir() if "_img." in p.name and p.suffix in (".tif", ".hdr"))
        lbl = next(p for p in d.iterdir() if "_label." in p.name and p.suffix in (".tif", ".png"))
        same_raster(img)
        same_raster(lbl)
        same_report(img, lbl)


# ---------------------------------------------------------------- regressions found while building
def test_reg_rtype_false_positive_removed(tmp_path):
    """v1 pre-ablation flagged every Area/Point mix; a compensated PixelIsPoint label must PASS."""
    arr = np.zeros((8, 8), np.uint8)
    i = write_tiff(tmp_path / "i.tif", arr, geo=Geo(raster_type=AREA, origin=(100.0, 200.0), pixel=(1.0, 1.0)))
    lb = write_tiff(tmp_path / "l.tif", arr, geo=Geo(raster_type=POINT, origin=(100.5, 199.5), pixel=(1.0, 1.0)))
    assert v2.audit_pair(v2.open_raster(i), v2.open_raster(lb)).verdict == "PASS"


def test_reg_half_pixel_bug_detected(tmp_path):
    arr = np.zeros((8, 8), np.uint8)
    i = write_tiff(tmp_path / "i.tif", arr, geo=Geo(raster_type=AREA, origin=(100.0, 200.0)))
    lb = write_tiff(tmp_path / "l.tif", arr, geo=Geo(raster_type=POINT, origin=(100.0, 200.0)))
    rep = v2.audit_pair(v2.open_raster(i), v2.open_raster(lb))
    assert rep.verdict == "FAIL" and any(f.code == "DRIFT" and "anchor area/point" in f.message for f in rep.findings)


def test_reg_signed_predictor_wrap(tmp_path):
    arr = np.array([[[-32768], [32767], [-1], [0], [-32768]]], dtype=np.int16).repeat(2, axis=0)
    p = write_tiff(tmp_path / "s.tif", arr, dtype="i16", compression=8, predictor=2, nodata=-32768, geo=Geo())
    _, b = same_raster(p)
    assert [list(r) for r in v2.read_band(b)] == [[-32768, 32767, -1, 0, -32768]] * 2


def test_reg_tile_edge_padding(tmp_path):
    arr = np.arange(20 * 37, dtype=np.uint16).reshape(20, 37) % 7
    p = write_tiff(tmp_path / "t.tif", arr, dtype="u16", tile=16, compression=8, predictor=2, nodata=0, geo=Geo())
    _, b = same_raster(p)
    assert [list(r) for r in v2.read_band(b)] == arr.tolist()


def test_reg_world_file_conflict_reported(tmp_path):
    p = write_tiff(tmp_path / "w.tif", np.zeros((4, 4), np.uint8), geo=Geo(origin=(0.0, 10.0), pixel=(1.0, 1.0)))
    write_world(p.with_suffix(".tfw"), 1.0, 0.0, 0.0, -1.0, 1.5, 9.5)  # one pixel east of the internal tags
    _, b = same_raster(p)
    assert any("world file disagrees" in n for n in b.notes)


def test_reg_nodata_writer_keeps_fraction(tmp_path):
    p = write_tiff(tmp_path / "f.tif", np.full((2, 2), 3, np.uint8), nodata=3.5, geo=Geo())
    assert v2.open_raster(p).nodata == 3.5 and v2.valid_spans(v2.open_raster(p)) == [(0, 1), (0, 1)]


@pytest.mark.parametrize("bad", [b"", b"XX*\x00", b"II*\x00\xff\xff\xff\x7f", b"II+\x00\x04\x00\x00\x00" + b"\x00" * 8])
def test_reg_corrupt_headers_raise_value_error(tmp_path, bad):
    p = tmp_path / "bad.tif"
    p.write_bytes(bad)
    with pytest.raises(ValueError):
        v2.open_raster(p)


def test_projected_valid_overlap_matches_independent_decimal(tmp_path):
    # Same general map linear part, with an accurately represented relative
    # translation. Independent analytic rectangle intersection in pixel space.
    A = Affine(
        0.28301025023694754, -0.09952486252600562, 100000.0, 0.09952486252600562, -0.28301025023694754, 1000000.0
    )
    B = A * Affine(1, 0, 0.03, 0, 1, 0)
    data = np.ones((1, 1), dtype=np.uint8)
    pi = write_tiff(tmp_path / "i.tif", data, geo=Geo(matrix=tuple(A)))
    pl = write_tiff(tmp_path / "l.tif", data, geo=Geo(matrix=tuple(B)))
    rep = same_report(pi, pl)["metrics"]
    exact = _decimal_relative(A, B)
    iou_px = (1 - abs(exact[2])) * (1 - abs(exact[5]))
    assert abs(rep["valid_iou"] - (iou_px / (2 - iou_px))) <= 1e-12


def test_counterexample_single_sided_drift_is_not_swap_symmetric():
    """Why Δmax uses the corners of *both* grids: label-corners-only drift breaks role-swap symmetry."""
    A = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 0.0)
    B = Affine(1.01, 0.0, 0.0, 0.0, -1.01, 0.0)
    wa, wb = 100, 300
    one = max(max(map(abs, d)) for d in corner_drifts(A.inverse() * B, wb, wb))
    one_swapped = max(max(map(abs, d)) for d in corner_drifts(B.inverse() * A, wa, wa))
    assert abs(one - one_swapped) > 1.0
